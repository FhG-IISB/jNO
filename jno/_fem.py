"""``jno.fem`` — assemble a traced weak form into FEM matrices/operators.

Author the physics as ordinary jNO residual expressions and hand the flat list
to :func:`fem`. Each residual is classified by **role** (does it contain the
test function?) and **region** (carried by the bound coordinates), then
assembled by the native Lagrange assembler. The returned :class:`FEM` exposes
the assembled artefacts — ``A``/``b`` for a linear problem,
``residual``/``jacobian`` for a nonlinear one — plus the ``problem``, ``mesh``
and ``dofs``.

Classification rule
-------------------
* a residual that contains the **test function** is a weak term — integrated
  over its region (volume, or a boundary region for surface/Neumann/Robin
  terms);
* a residual with the **trial only** (no test function) on a **boundary**
  region is an essential (Dirichlet) condition ``u - g`` — its DOFs are pinned;
* a trial-only residual on a volume region is an error (a forgotten test
  function).

For a plain forward solve you can drive your own solver off the assembled artefacts
(``jnp.linalg.solve(fem.A, fem.b)``, ``scipy``). :meth:`FEM.solve` additionally provides a
**differentiable** forward solve as a trace node — the entry point for inverse problems — with
defaults (Jacobi-BiCGStab / Newton on the assembled tangent / backward-Euler) you can override via
``solve_fn``.
"""

from __future__ import annotations

import contextlib
import warnings
from functools import partial
from typing import Any, Callable, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from .trace import (
    BoundConstraint,
    FemLinearSystem,
    FemResidualOperator,
    FunctionCall,
    GaugePin,
    ModelCall,
    NormalDerivative,
    Placeholder,
    RegionMask,
    StateUpdate,
    TestFunction,
    TrialFunction,
    Variable,
    bound_constraints,
    mesh_velocity,
    state_updates,
)
from .utils.sets import unique_values

__all__ = ["fem", "FEM"]


def _any_step_slot(x0, nonlinear, linear, precond, time) -> bool:
    """Is any slot that configures the PER-STEP solve set? (``tau=`` configures the march instead.)"""
    return any(s is not None for s in (x0, nonlinear, linear, precond, time))


def _default_newton(residual_fn, u0, *, jacobian=None):
    """The operator's own default nonlinear driver, called explicitly.

    ``FemResidualOperator.solve(None)`` picks this internally; the bound wrapper has to name it because
    it always hands the operator a ``solve_fn``, so "no slot passed" can no longer mean "use the default".
    With the assembler's tangent it is the assembled-tangent Newton (see ``newton_default``)."""
    from .utils.solver.newton_krylov import newton_default

    return newton_default(residual_fn, u0, jacobian=jacobian)


def _as_dense(x):
    """Densify a sparse/BCOO matrix to a plain JAX array (no-op if already dense)."""
    if getattr(x, "matrix_free", False):
        # jno.fem(matrix_free=True): asked for explicitly (``fem.A``), n matvecs -- small systems only
        return jax.vmap(x.mv)(jnp.eye(x.shape[0], dtype=x.diag().dtype)).T
    return jnp.asarray(x.todense()) if hasattr(x, "todense") else jnp.asarray(x)


def _as_flat(x):
    """Flatten a nodal vector to a 1-D JAX array."""
    return jnp.asarray(x).reshape(-1)


# Component names for per-component (roller/symmetry) Dirichlet specs.
_COMPONENT_NAMES = {0: "x", 1: "y", 2: "z"}


def _relative_residual(A, b, u):
    """``||A u - b|| / ||b||`` -- the one definition, for every path that certifies a linear answer.

    Returns ``None`` when any input is a tracer: the value is only meaningful concretely, and every
    caller is an eager-only guard that must step aside under ``jit``/``vmap``/``grad`` rather than
    force a device->host sync it cannot perform. Accepts a sparse ``A`` (BCOO) and never densifies --
    one matvec, ``O(nnz)``.

    This existed three times over before it lived here, and the copies had already drifted (see the
    note in :func:`_residual_check`). A number that decides whether an answer is returned or refused
    should have exactly one spelling.
    """
    if any(isinstance(v, jax.core.Tracer) for v in (u, b)):
        return None
    matvec = (lambda v: A @ v) if hasattr(A, "__matmul__") else (lambda v: jnp.asarray(A) @ v)
    b = _as_flat(b)
    return float(jnp.linalg.norm(b - matvec(_as_flat(u))) / (jnp.linalg.norm(b) + 1e-30))


def _residual_check(A, b, u, who):
    """Raise (eagerly) if ``A u = b`` is not solved -- a hard fail beats silently returning garbage.

    Under ``jit``/``vmap``/``grad`` this is a **no-op**: the check needs a concrete residual, so it
    would both force a device->host sync and fail to concretise. Without that guard
    ``jax.jit(fem.solve)`` raised ``ConcretizationTypeError`` from the ``float()`` below rather than
    simply skipping the check. Mirrors ``solver_api._maybe_residual_check``, which already does this;
    the two had drifted apart. There the solver's own iteration cap is the guard."""
    rel = _relative_residual(A, b, u)
    if rel is None:
        return u
    if not np.isfinite(rel) or rel > 1e-4:
        raise RuntimeError(
            f"fem.solve default ({who}) did not solve the system (relative residual {rel:.1e}); the "
            "problem may be singular/ill-posed. Pass your own solver: fem.solve(solve_fn=lambda A, b: ...)."
        )
    return u


@partial(jax.jit, static_argnums=(2, 3, 4))
def _bicgstab_jacobi(A, b, tol, maxiter, padded=True):
    """The default steady-linear iteration, compiled. Split out of :func:`_solve_linear_matrix_free`
    so the Krylov loop is one XLA program while the convergence check stays eager -- see there."""
    # `sparse_matvec`, not `lambda v: A @ v`: BCOO's matvec re-derives its row/column index arrays on
    # every call and XLA does not hoist that out of the loop -- 1.5x per iteration at 1M dofs.
    # `bicgstab_counted` is jax.scipy's loop keeping the iteration count it discards (fem.stats, #104).
    from .utils.solver.krylov import bicgstab_counted
    from .utils.solver.linear import jacobi, sparse_matvec

    x, k, broke = bicgstab_counted(sparse_matvec(A, padded=padded), b, tol=tol, atol=0.0, maxiter=maxiter, M=jacobi(A))
    return x, k, broke


def _counted_bicgstab_jacobi(A, b, tol, maxiter, who, side, padded=True):
    """:func:`_bicgstab_jacobi` with its iteration count recorded for ``fem.stats``; returns ``x``."""
    from .utils.solver.solver_api import record_iterations

    x, k, broke = _bicgstab_jacobi(A, b, tol, maxiter, padded)
    record_iterations(k, who, side=side, broke=broke)
    return x


def _summarise_linear_iterations(records):
    """``fem.stats["linear_iterations"]``: the Krylov iteration counts of a solve's linear solves (#104).

    ``None`` when no counted linear solve ran (a direct factorisation, a deferred node not yet evaluated).
    Otherwise ``solves`` (how many), ``iterations`` (each forward solve's count, in the order they finished --
    for a Newton driver, one per Newton step), ``total``, ``max``, and ``transpose`` (the adjoint solves'
    counts, when a gradient ran any). Solves whose count is unavailable are listed under ``uncounted``."""
    if not records:
        return None
    fwd = [r for r in records if r["side"] == "forward" and isinstance(r["iterations"], int)]
    rev = [r for r in records if r["side"] == "transpose" and isinstance(r["iterations"], int)]
    out = {
        "solves": len(records),
        "iterations": [r["iterations"] for r in fwd],
        "total": sum(r["iterations"] for r in fwd),
        "max": max((r["iterations"] for r in fwd), default=None),
        "by": sorted({r["who"] for r in records}),
    }
    if rev:
        out["transpose"] = [r["iterations"] for r in rev]
    other = [r for r in records if not isinstance(r["iterations"], int)]
    if other:
        out["uncounted"] = other
    if any(r.get("breakdown") for r in records):
        out["breakdown"] = True
    return out


def _solve_matrix_free_operator(A, b, *, tol=1e-8, maxiter=20_000):
    """The default solve of ``jno.fem(matrix_free=True)``: Jacobi-preconditioned BiCGStab on the matvec, the
    same iteration as the assembled default (:func:`_bicgstab_jacobi`), compiled once per operator."""
    from .utils.solver.krylov import bicgstab_counted
    from .utils.solver.solver_api import record_iterations

    who = "Jacobi-preconditioned BiCGStab (matrix-free operator)"
    run = getattr(A, "_default_solve", None)
    if run is None:
        d = A.diag()
        inv = jnp.where(d != 0, 1.0 / jnp.where(d != 0, d, 1.0), 1.0)

        def krylov(side):
            def solve(mv, rhs):
                x, k, broke = bicgstab_counted(mv, rhs, tol=tol, atol=0.0, maxiter=maxiter, M=lambda r: inv * r)
                record_iterations(k, who, side=side, broke=broke)
                return x

            return solve

        # In `custom_linear_solve`: the Krylov loop itself is not reverse-differentiable (a `while_loop`), so a
        # gradient through the solve (by a source, a coefficient in the operator) is the transposed solve, the
        # transpose of the unstored apply derived by JAX (the apply is linear in v). Jacobi serves both sides:
        # the transpose has the same diagonal.
        @jax.jit
        def run(rhs):
            return jax.lax.custom_linear_solve(A.mv, rhs, krylov("forward"), transpose_solve=krylov("transpose"))

        A._default_solve = run
    x = run(b)
    return _residual_check(A, b, x, who)


def _solve_linear_matrix_free(A, b, *, tol=1e-8, maxiter=20_000, shard=None):
    """Default steady-linear solve: matrix-free **Jacobi-preconditioned** BiCGStab on the BCOO operator.

    Never forms the dense ``N x N`` matrix — each iteration is a couple of sparse matvecs ``A @ v`` (cost
    ``O(nnz)``), so memory stays ``O(nnz)`` and it runs at sizes where a factorisation would not fit;
    GPU-safe (unlike a sparse direct factorisation, which can exhaust cuSolver). BiCGStab handles
    **general** (non-symmetric) systems and a diagonal **Jacobi** preconditioner (cheap ``1/diag(A)``)
    accelerates diagonally-dominant (elliptic) problems. Raises if it fails to converge instead of
    returning garbage — for the indefinite saddle-point systems where Jacobi does not help, pass a
    direct solver via ``solve_fn`` (e.g. ``jno.utils.solver.linear.sparse_lu_solve`` on CPU, or
    ``jnp.linalg.solve``).

    Runs across **every visible device** automatically when there is more than one: the BCOO's nonzero
    axis partitions, each device scatter-adds its slice, and one ``all-reduce`` combines them. The
    operator shards and the vectors stay replicated, so the iteration itself is unchanged — this is a
    placement decision, not a different algorithm, and the answer moves only by reduction order
    (~1e-14). It is on by default because the alternative on a multi-device box is not a tuned
    single-device run, it is idle silicon. On one device it resolves to exactly the code below.
    """
    from .utils.solver.sharding import jacobi_from_diagonal, resolve_devices, sharded_solve

    devices = resolve_devices(shard)
    if devices and hasattr(A, "indices"):

        def _bicgstab(mv, rhs, M, x0):
            return jax.scipy.sparse.linalg.bicgstab(mv, rhs, x0=x0, tol=tol, atol=0.0, maxiter=maxiter, M=M)[0]

        # NOT firewalled, unlike the single-device path below: `sharded_solve` owns the placement of
        # both the operator and the iteration, and wrapping it in our own `custom_linear_solve` would
        # mean deciding how the TRANSPOSED operator shards -- untested here, and a wrong sharding is
        # worse than an unchecked one. So this branch keeps the eager-only guard, which means a
        # multi-device solve differentiated under a trace still has an unchecked adjoint.
        u = sharded_solve(A, b, _bicgstab, devices, precond_fn=jacobi_from_diagonal)
        return _residual_check(A, b, u, "Jacobi-preconditioned BiCGStab (sharded)")

    # COMPILED iteration, and the guard now compiles WITH it. `jax.scipy.sparse.linalg.bicgstab`
    # was originally called from eager Python, so every one of its hundreds of iterations paid
    # dispatch: measured 102.9 ms against 6.4 ms for the identical computation under `jit` at
    # n=13861 -- a 16x tax on every default solve, and the reason the solve time barely moved
    # between n=4641 and n=51843 (it was dispatch-bound, not compute-bound).
    #
    # That used to force a trade: `_residual_check` needs a CONCRETE residual, so it had to sit
    # outside the jit, which left the transpose solve (inside) unguarded. `residual_gate` removes
    # the trade by checking from inside the trace, so the whole thing -- iteration, firewall and
    # both convergence checks -- is one compiled program. Measured faster than the split shape it
    # replaces (1.90 ms against 2.73 ms at n=1441), because the eager check's own matvec and host
    # sync go away.
    from .utils.solver import matvec_format

    matvec_format.prime(A)  # CSR or COO, measured on THIS operator before it becomes a tracer
    return _firewalled_bicgstab(A, b, float(tol), int(maxiter), matvec_format.has_padding(A))


@partial(jax.jit, static_argnums=(2, 3, 4))
def _firewalled_bicgstab(A, b, tol: float, maxiter: int, padded: bool = True):
    """The default solve inside our OWN ``custom_linear_solve``, so its adjoint is ours to check.

    Called straight, ``jax.scipy.sparse.linalg.bicgstab`` supplies its own implicit-diff rule, and the
    ``A^T`` solve that rule runs is out of reach -- unchecked, and unreachable by the eager
    ``_residual_check`` above, which no-ops under a tracer anyway. That is not a hypothetical path:
    ``jax.grad`` through a plain ``fem.solve()`` on an assembled operator lands here with ``A``
    traced. Taking the firewall ourselves makes both directions explicit calls that
    :func:`jno.utils.solver.solver_api.residual_gate` can gate -- which matters because a Krylov
    method can break down on ``A^T`` while converging on ``A``, and the last iterate then comes back
    as a plausible gradient.

    ``_bicgstab_jacobi`` stays jitted and is called from inside the firewall's traced callbacks, so
    the compiled-iteration win it exists for (16x at n=13861) is untouched. The transposed operator
    keeps the same Jacobi preconditioner: ``diag(A^T) == diag(A)``.
    """
    from .utils.solver.linear import sparse_matvec
    from .utils.solver.solver_api import residual_gate

    who = "fem.solve default (Jacobi-preconditioned BiCGStab)"
    AT = A.T
    mv, mvT = sparse_matvec(A, padded=padded), sparse_matvec(A, transpose=True, padded=padded)  # no re-conversion of A.T
    fwd = lambda _mv, rhs: residual_gate(
        mv, rhs, _counted_bicgstab_jacobi(A, rhs, tol, maxiter, who, "forward", padded), who, side="forward"
    )  # noqa: E501
    rev = lambda _mv, rhs: residual_gate(
        mvT, rhs, _counted_bicgstab_jacobi(AT, rhs, tol, maxiter, who, "transpose"), who, side="transpose"
    )  # noqa: E501
    return jax.lax.custom_linear_solve(mv, b, fwd, transpose_solve=rev)


def lag(expr: Any) -> Any:
    """Mark a weak-form coefficient as **lagged**: frozen within each linearization, updated
    between iterations — the Picard / fixed-point linearization as first-class API.

    The canonical use is a solution-dependent coefficient whose Newton tangent destroys the
    linearized system's structure — e.g. a shear-thinning viscosity ``mu_eff(u)`` in a
    rigid-plastic/non-Newtonian Stokes flow, where full Newton produces a strongly nonsymmetric
    velocity block that defeats AMG/block preconditioners, while the lagged (Picard) system is a
    plain symmetric Stokes solve per step::

        mu_eff = k_f / (3 * jno.np.sqrt(2/3 * rate2 + eps0**2))
        fem = jno.fem([2 * jno.lag(mu_eff) * inner(eps(ui), eps(vi)) - ...])
        fem.solve(nonlinear=jno.solve.picard(damping=0.7), linear=..., precond=...)

    Mechanically ``lag`` is ``stop_gradient`` on the traced expression, so ``jax.linearize`` of
    the residual yields the *lagged* operator: :func:`jno.solve.picard` (and plain Newton) then
    iterate with that linearization automatically. The converged solution is unchanged —
    ``R(u) = 0`` does not depend on gradient markers.

    **Inverse-problem caveat**: implicit differentiation (``custom_root``) also uses the lagged
    Jacobian for its tangent/adjoint solve, so gradients of ``fem.solve()`` w.r.t. parameters
    become the standard "Picard adjoint" approximation — widely used and usually descent-worthy,
    but not exact. Remove ``lag`` (full Newton) when exact parameter gradients matter more than
    per-step solvability.
    """
    # views and raw trace nodes expose ``.stop_gradient`` as a *property* (its value — a trace
    # node — is itself callable, so a callable() test cannot distinguish them from methods)
    if isinstance(getattr(type(expr), "stop_gradient", None), property):
        return expr.stop_gradient
    return jax.lax.stop_gradient(expr)  # plain arrays inside hand-written residuals


def derived(fn: Callable, *, inputs, on, every: str = "residual", params=None):
    """A nodal field **computed from the current state** by a rule that is not a local integrand --
    the general spelling for nonlocal coupling that enters as a *value*.

    A weak term is *local*: an integrand evaluated at one quadrature point. Some physics is not. Where
    a nonlocal residual term (``d.irradiation``) adds ``R(u) += c(u)``, ``derived`` carries a nonlocal
    *value* ``d = f(u)`` on the nodes, usable **anywhere a field is** -- a coefficient, a source, a
    material property. The distinction is not cosmetic: a beam's attenuation ``exp(-tau(u))``
    *multiplies* a source, so it cannot be written as a load; and a quantity needed inside a term has
    nowhere else to come from.

    Beer--Lambert absorption, where the heat deposited at a point depends on everything the beam passed
    through to reach it::

        nodes, w = beam_paths(pts, cells, direction, pts)      # host geometry, built ONCE
        tau = jno.derived(lambda T: optical_depth(alpha(T), nodes, w), inputs=[u], on=u)
        Q   = alpha_of(u) * I0 * jno.np.exp(-tau)              # tau reads as an ordinary field
        fem = jno.fem([k * (ui.x * vi.x + ui.y * vi.y) - Q * vi, u(xb, yb) - 0.0])

    ``fn`` is **pure JAX**, taking each input field's nodal vector -- ``(n_nodes,)`` scalar,
    ``(n_nodes, vec)`` vector -- and returning nodal values on ``on``'s space. Host-side geometry (view
    factors, ray tables, neighbour lists) is computed once *before* the call and closed over; only the
    part that depends on the state goes inside. A non-traceable ``fn`` is caught at ``jno.fem`` build, not
    at solve time.

    **The semantics are lagged (Picard).** The values are produced inside the residual from
    ``stop_gradient(u)``, so the linearization treats them as data and the nonlinear solver *is* the
    fixed-point loop -- no extra solver slot, no outer driver. Two things follow, and both matter:

    * the **converged root is exact**. ``R(u) = 0`` does not depend on gradient markers, so lagging
      changed the path, not the answer (the argument :func:`jno.lag` already makes). Convergence is
      checked on the *true* coupled residual, so a fixed point that does not converge fails loudly
      rather than returning a plausible wrong field;
    * convergence is **linear, not quadratic**, at a rate set by the coupling strength. For a strongly
      coupled nonlocality -- radiation-dominated enclosure, optically thick beam -- it can stall or
      diverge, where a nonlocal residual term (``d.irradiation``) keeps the coupling in its tangent.
      ``fem.solve(nonlinear=jno.solve.picard(damping=...))`` or ``newton(line_search=True)`` is the
      remedy.

    ``every`` sets the cadence. ``"residual"`` (default) re-evaluates ``fn`` at every residual
    evaluation, so a transient step is fully implicit in the coupling; ``"step"`` evaluates it once per
    step of a march from the previous step's state, which is cheaper but is an operator splitting and
    carries its own ``O(dt)`` error -- one no residual check can see, because the step converges, just to
    a slightly different problem.

    ``params=[...]`` declares ``jno.np.parameter`` nodes used only inside ``fn`` (the trace walk that
    finds weak-form parameters cannot see into an opaque function); ``fn`` then takes a trailing
    ``{name: value}`` dict.

    **Inverse-problem caveat**: parameters inside ``fn`` are not lagged, so the direct sensitivity
    through them is exact, but the path through ``u`` uses the lagged Jacobian -- the standard "Picard
    adjoint", descent-worthy and trainable through ``jno.core``, but not exact. A finite-difference
    gradient check will not agree to machine precision.

    **Limits**: ``on`` must be a nodal Lagrange field (values live on nodes, so element-wise,
    quadrature-point and edge/face-DOF quantities are out). Host geometry closed over by ``fn`` is fixed
    for the life of the ``jno.fem`` -- on a **moving mesh it goes stale silently**, and a rebuild means a
    new ``jno.fem``. A derived field cannot read another derived field.
    """
    from .trace import DerivedField

    if not callable(fn):
        raise TypeError(f"jno.derived: `fn` must be a callable of the input fields' nodal values; got {type(fn)!r}.")
    if every not in ("residual", "step"):
        raise ValueError(
            f"jno.derived: every={every!r} is not a cadence. Use 'residual' (re-evaluate every residual "
            "evaluation -- implicit in the coupling) or 'step' (once per march step, cheaper, O(dt) splitting)."
        )

    def _field(obj, what):
        node = getattr(obj, "_expr", obj)
        node = _unknown_symbol_of(node) or node  # a `d.unknown()` field stands for its trial symbol
        if getattr(node, "field_key", None) is None:
            raise TypeError(
                f"jno.derived: {what} must be a trial function of this form (or a bound view of one, "
                f"e.g. `u.bind(x=xi, y=yi)`); got {type(obj).__name__}. A derived field is a function of "
                "the unknowns, so its inputs are fields, not values or expressions."
            )
        if isinstance(node, DerivedField):
            raise ValueError(
                f"jno.derived: {what} is itself a derived field. Chained derived fields are not supported "
                "-- there is no defined evaluation order between them. Fold the two rules into one `fn`."
            )
        return node

    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, (list, tuple)):
        raise TypeError(f"jno.derived: `inputs` must be a list of trial functions; got {type(inputs).__name__}.")
    if not inputs:
        raise ValueError(
            "jno.derived: `inputs` is empty, so `fn` would not depend on the state. A field that does not "
            "read the solution is a KNOWN field -- use `u.bind(...).freeze(values)` instead."
        )
    in_nodes = [_field(o, f"inputs[{i}]") for i, o in enumerate(inputs)]
    on_node = _field(on, "`on`")

    space = str(getattr(on_node, "space", "Lagrange"))
    if space != "Lagrange":
        raise ValueError(
            f"jno.derived: on= is a {space!r} field, but a derived field's values are NODAL. "
            "Point `on=` at a Lagrange field of this form (the derived values live on its nodes)."
        )

    return DerivedField(fn, input_keys=[n.field_key for n in in_nodes], on=on_node, every=every, params=params)


# ---------------------------------------------------------------------------
# expression helpers
# ---------------------------------------------------------------------------
def _is_view(obj: Any) -> bool:
    """A typed semantic view wraps its Placeholder in ``_expr``."""
    return hasattr(obj, "_expr")


def _bare(obj: Any):
    """Underlying Placeholder behind an optional typed view."""
    return obj.expr if _is_view(obj) else obj


def _unknown_symbol_of(node: Any) -> Any:
    """The trial symbol a ``domain.unknown()`` field stands for in a weak form, or ``None``.

    ``domain.unknown()`` is a valued nodal field (``jno.fdm`` solves for its values); the model it wraps
    records the ``TrialFunction`` it was built from. Read from the instance dict on purpose: a plain
    ``jno.np.parameter`` coefficient has no such entry and stays a coefficient."""
    if isinstance(node, ModelCall):
        return getattr(node.model, "__dict__", {}).get("_unknown_symbol")
    return None


def _lower_unknowns(obj: Any, only: Any = None) -> Any:
    """Replace every ``domain.unknown()`` field in a term (or a list of terms) by its trial symbol.

    One object serves FEM and FDM: ``jno.fdm`` consumes the unknown's values, ``jno.fem`` its symbol.
    The substitution happens once, at the door, so every classification site downstream sees an ordinary
    ``TrialFunction`` -- the symbol the field was built from. A view's bound coordinates (the
    region of ``u(xb, yb) - g``) are carried over to the rewritten term.

    ``only(symbol) -> bool`` restricts the lowering to some unknowns: a coupling condition lowers the fields of
    its ``jno.fem`` problems and keeps a ``jno.fdm`` / ``jno.fvm`` problem's unknowns as they are."""
    from .trace import substitute

    def symbol_of(n):
        sym = _unknown_symbol_of(n)
        return sym if sym is None or only is None or only(sym) else None

    if isinstance(obj, (list, tuple)):
        return type(obj)(_lower_unknowns(o, only) for o in obj)
    sym = symbol_of(_bare(obj))
    if sym is not None:
        return sym
    bare = _bare(obj)
    if not isinstance(bare, Placeholder):
        return obj
    from .trace import HistoryRef, Jacobian, StateUpdate, TemporalDerivative

    if isinstance(bare, HistoryRef):
        # `u.i(k)` on an unknown reads the history of its trial symbol: the buffer is keyed by the field's
        # identity, so the read and the `.evolves` update (lowered below) must name the same symbol.
        sym = symbol_of(bare.target)
        return obj if sym is None else HistoryRef(sym, bare.offset)

    if isinstance(bare, StateUpdate):
        # `_walk` does not descend into a state update (it is pulled out of the weak-form classification),
        # so its state field and formula are lowered here, each like a term of its own.
        target, formula = _lower_unknowns(bare.target, only), _lower_unknowns(bare.expr, only)
        if target is bare.target and formula is bare.expr:
            return obj
        return StateUpdate(target, formula, region=bare.region)

    nodes = list(_walk(bare))
    mapping = {n: symbol_of(n) for n in nodes if symbol_of(n) is not None}
    for n in nodes:
        if isinstance(n, HistoryRef) and symbol_of(n.target) is not None:
            mapping[n] = HistoryRef(symbol_of(n.target), n.offset)

    def has_unknown(node):  # `_walk` stops at a TemporalDerivative, so look into its target too (`.tt` nests two)
        return any(
            symbol_of(m) is not None or (isinstance(m, TemporalDerivative) and has_unknown(m.target)) for m in _walk(node)
        )

    for n in nodes:
        # A nodal field's `.t` is the strong-form TemporalDerivative (a cross-step difference for jno.fdm);
        # the weak-form time derivative of a trial is a Jacobian in the time coordinate, which is what the
        # d.unknown() view builds and what the transient classifier looks for. Checked before the early
        # return below: a term whose only unknown sits under `.t` / `.tt` has nothing else to lower.
        if isinstance(n, TemporalDerivative) and has_unknown(n.target):
            mapping[n] = Jacobian(_lower_unknowns(n.target, only), [n.time_var])
    if not mapping:
        return obj
    out = substitute(bare, mapping)
    if _is_view(obj):
        cv = getattr(obj, "_coord_vars", None)
        if cv and "_coord_vars" not in getattr(out, "__dict__", {}):
            out._coord_vars = dict(cv)
        sets = getattr(obj, "_coord_sets", None)  # every region the view's arithmetic combined (a mixed term)
        if sets and "_coord_sets" not in getattr(out, "__dict__", {}):
            out._coord_sets = list(sets)
        tie = getattr(obj, "_periodic_tie", None)  # `u(A) - u(B)`: the view is where the two regions survive
        if tie is not None:
            out._periodic_tie = tie
    return out


def _walk(node: Any):
    """Yield every node in a Placeholder tree (deduplicated by id)."""
    from .utils.solver.solver_helper import iter_placeholder_children

    seen: set[int] = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        yield n
        for child in iter_placeholder_children(n):
            stack.append(child)


def _attach_watch(constraints) -> list:
    """``[(domain, prop, version, live)]``: the attached properties these terms read through ``d.<prop>``,
    with the version each had when the terms were assembled. ``live`` is False for a property whose
    value is an expression the terms captured (``d.<prop>`` marks it with ``_attached_snapshot``)."""
    from .trace import AttachedLiteral

    found: dict = {}
    for c in constraints if isinstance(constraints, (list, tuple)) else [constraints]:
        for n in _walk(getattr(c, "_expr", c)):
            snap = getattr(n, "_attached_snapshot", None)
            if isinstance(n, AttachedLiteral):
                key = (id(n._domain), n.prop)
                found[key] = (n._domain, found.get(key, (None, True))[1])
            if snap is not None:
                found[(id(snap[0]), snap[1])] = (snap[0], False)
    return [
        (dom, prop, (dom.__dict__.get("_attach_versions") or {}).get(prop, 0), live)
        for (_i, prop), (dom, live) in found.items()
    ]


def _spatial_coord_vars(constraint: Any) -> List[Variable]:
    """Spatial coordinate Variables relevant to a constraint.

    Includes both the tree coordinates and the bound-view ``_coord_vars`` (which
    survive arithmetic), so a plain-value term like ``u(xl, yl) - 0`` still
    exposes its region.
    """
    out: dict[int, Variable] = {}

    def _add_coords(cv):
        # `_coord_vars` ({name: Variable}) is carried by bound views and, after a
        # `jno.np` reduction, by the resulting FunctionCall — so a bound boundary
        # term keeps its region even through `inner(...)` / arithmetic wrapping.
        if cv:
            for v in cv.values():
                if isinstance(v, Variable) and getattr(v, "axis", None) != "temporal":
                    out[id(v)] = v

    # `_coord_sets` keeps every binding a view's arithmetic combined (a boundary operand's coordinates
    # that the sum's own `_coord_vars` cannot hold), so a mixed-region residual is seen as mixed.
    for _cs in getattr(constraint, "_coord_sets", None) or ():
        _add_coords(_cs)
    _add_coords(getattr(constraint, "_coord_vars", None))
    for n in _walk(_bare(constraint)):
        _add_coords(getattr(n, "_coord_vars", None))
        if isinstance(n, Variable) and getattr(n, "axis", None) != "temporal":
            out[id(n)] = n
    return list(out.values())


def _contains(constraint: Any, cls) -> bool:
    from .utils.solver.solver_helper import contains_node_type

    return contains_node_type(_bare(constraint), cls)


def _split_point_terms(constraints):
    """Take the POINT loads out of a term list: ``(point_terms, rest)``.

    A test function called with point coordinates, ``v(px, py, pz)`` (see ``trace.PointEval``), is a
    point load. Each term is split additively; a piece holding a point evaluation must be
    ``coefficient * v(points)`` with a point-free coefficient (numbers, arrays, ``jno.np.parameter``s
    and arithmetic of those), and becomes ``(coefficient, PointEval)``. The other pieces of the same
    term are kept, as one term, for the usual classification. Anything else raises by name: a point
    evaluation is never dropped or integrated as if it were a region."""
    from .trace import BinaryOp, Literal, PointEval, TestFunction, _is_point_coord

    def pieces(e, sign=1.0):
        if isinstance(e, BinaryOp) and e.op in ("+", "-"):
            return pieces(e.left, sign) + pieces(e.right, sign if e.op == "+" else -sign)
        return [(sign, e)]

    def factors(e):
        if isinstance(e, BinaryOp) and e.op == "*":
            return factors(e.left) + factors(e.right)
        if isinstance(e, BinaryOp) and e.op == "/":
            return factors(e.left) + [("inv", e.right)]
        return [e]

    point_terms, rest = [], []
    for c in constraints:
        if not _contains(c, PointEval):
            rest.append(c)
            continue
        keep = None
        for sign, piece in pieces(_bare(c)):
            if not _contains(piece, PointEval):
                term = piece if sign > 0 else Literal(-1.0) * piece
                keep = term if keep is None else keep + term
                continue
            fs = factors(piece)
            pe = [f for f in fs if isinstance(f, PointEval)]
            others = [f for f in fs if not isinstance(f, PointEval)]
            trial = [f for f in pe if not isinstance(f.of, TestFunction)]
            if trial:
                raise NotImplementedError(
                    f"jno.fem: {trial[0]!r} -- a TRIAL field at points inside a weak form (a point constraint or "
                    "coupling) is not supported yet. Point LOADS are: `c * v(px, py, pz)` with the test function."
                )
            if len(pe) != 1 or any(isinstance(f, tuple) and isinstance(f[1], PointEval) for f in others):
                raise ValueError(
                    f"jno.fem: a point term must be `coefficient * v(px, py, pz)` with ONE point evaluation of the "
                    f"test function as a factor; got {piece!r}."
                )
            if not isinstance(pe[0].of, TestFunction):
                raise NotImplementedError(
                    f"jno.fem: {pe[0]!r} -- a TRIAL field at points inside a weak form (a point constraint or "
                    "coupling) is not supported yet. Point LOADS are: `c * v(px, py, pz)` with the test function."
                )
            coef = Literal(sign)
            for f in others:
                inv = isinstance(f, tuple)
                g = f[1] if inv else f
                if not _is_point_coord(g):
                    raise ValueError(
                        f"jno.fem: the coefficient of a point load may only hold numbers, arrays and "
                        f"`jno.np.parameter`s (and arithmetic of those); {g!r} is not one. A coefficient that "
                        "depends on the solution or on position is not a point load."
                    )
                coef = coef / g if inv else coef * g
            point_terms.append((coef, pe[0]))
        if keep is not None:
            rest.append(keep)
    return point_terms, rest


def _point_value(e, args):
    """The value of a point-free expression (numbers, arrays, parameters, arithmetic) given ``args``."""
    import jax as _jax

    from .trace import BinaryOp, Constant, Literal, ModelCall

    if isinstance(e, (int, float, np.ndarray, np.number)) or isinstance(e, _jax.Array):
        return jnp.asarray(e)
    if isinstance(e, (Literal, Constant)):
        return jnp.asarray(e.value)
    if isinstance(e, ModelCall):
        name = getattr(e.model, "_parameter_name", None)
        if args and name in args:
            return jnp.asarray(args[name])
        if getattr(e.model, "_frozen", False) and getattr(e.model, "_weight_tree", None) is not None:
            return jnp.asarray(e.model._weight_tree)  # a .freeze()d (known) value
        raise ValueError(
            f"jno.fem: the point term uses parameter {name!r}, which has no value here: pass it to `fem.solve({name}=...)`."
        )
    if isinstance(e, BinaryOp):
        a, b = _point_value(e.left, args), _point_value(e.right, args)
        ops = {"+": jnp.add, "-": jnp.subtract, "*": jnp.multiply, "/": jnp.divide, "**": jnp.power}
        if e.op not in ops:
            raise ValueError(f"jno.fem: operator {e.op!r} in a point term is not supported.")
        return ops[e.op](a, b)
    raise ValueError(f"jno.fem: {e!r} is not a number, array or parameter.")


def _reject_source_terms(fem_obj: Any, where: str) -> None:
    """Fail loud if the weak form carries a **load** — a term with a test function but no trial.

    ``K x = λ M x`` is homogeneous: there is nowhere for a source to go. The assembled operator is
    ``(A, b)`` and an eigensolve reads only ``A``, so a load would otherwise be **silently dropped**
    and the caller would get the *undriven* spectrum back with no warning — measured: adding
    ``-3.0 * v`` on a boundary returned eigenvalues bit-identical to the source-free problem.

    Detection mirrors the assembler's own classification (:func:`_bare` + :func:`_contains`, the pair
    used at the top of :func:`fem`): split each volume/surface constraint additively and look for a
    piece with no ``TrialFunction``. Bilinear surface terms (Robin / impedance ``α u v``) contain the
    trial and are correctly left alone — they belong in ``K`` and genuinely shift the spectrum.
    """
    from .trace import TrialFunction
    from .utils.solver.weak_form import _split_additive_terms

    dom = getattr(fem_obj, "domain", None)
    if getattr(fem_obj, "_point_loads", 0):
        raise ValueError(
            f"{where}: the weak form carries point loads (`c * v(px, py, pz)`). An eigenproblem K x = λ M x "
            "is homogeneous -- a load is not part of the pencil and would be silently ignored. Drop them."
        )
    for c, cl in zip(getattr(fem_obj, "_constraints", None) or [], fem_obj.classification or []):
        if not (isinstance(cl, str) and (cl.startswith("volume") or cl.startswith("surface"))):
            continue
        for _sign, sub in _split_additive_terms(dom, _bare(c)):
            if not _contains(sub, TrialFunction):
                raise ValueError(
                    f"{where}: the weak form carries a source term on '{cl}' (a term with the test "
                    f"function but no trial function). An eigenproblem K x = λ M x is homogeneous — the "
                    f"load vector is not part of the pencil, so it would be silently ignored and you "
                    f"would get the spectrum of the *undriven* problem. Drop the source term."
                )


def _eigs_periodic(fem_obj: Any):
    """The periodic reduction **in the space this fem's operator actually lives in**.

    A complex form -- and a Bloch tie makes one, since ``u(A) - c*u(B)`` with ``c != 1`` (e.g. the Bloch
    factor ``exp(-1j*k*a)``, of modulus 1) is a complex relation -- is solved on the fused real-equivalent ``2n`` block over ``[Re; Im]``, whose
    reduction is the realified ``B(P)`` on ``_periodic_2n``, not the ``n``-space complex ``P``.
    Reaching for ``_periodic`` there would apply an ``(n, n_red)`` map to a ``2n`` vector."""
    if getattr(fem_obj, "_complex_n", None) is not None:
        return getattr(fem_obj, "_periodic_2n", None)
    return getattr(fem_obj, "_periodic", None)


def _fuse_mass_like(K_complex_n: int, mass_fem: Any, M: Any) -> Any:
    """Put ``M`` in the same real-equivalent ``[[M_r, -M_i], [M_i, M_r]]`` layout ``K`` uses.

    ``K x = lambda M x`` only makes sense when both sides are in the same space. ``K`` comes from a
    complex (e.g. Bloch-tied) form and is ``2n x 2n``; the mass form is assembled as its own
    ``jno.fem(list(mass))``, which carries neither the tie nor the complex literal, so it stays
    ``n x n`` and the pencil shapes disagree -- the concrete failure being
    ``dot_general requires contracting dimensions to have the same shape, got (n,) and (2n,)``.
    A mass form that is complex in its own right is already fused by the same route and passes
    through untouched."""
    if getattr(mass_fem, "_complex_n", None) is not None:
        return M
    Mr = _to_bcoo(M)
    return _complex_block_bcoo(Mr, _bcoo_empty(K_complex_n, K_complex_n, Mr.data.dtype), K_complex_n)


def _expand_complex_guess(X0: Any, n_half: int) -> Any:
    """A complex ``n``-space eigenvector guess, back into the real-equivalent ``2n`` layout.

    The inverse of :func:`_thin_real_equivalent_pairs`, and needed for the same reason: ``eigs``
    hands back complex modes on the ``n``-space, so feeding them straight back as ``X0`` (the
    natural thing to do in a band sweep, where the previous k-point's modes are an excellent guess)
    would present an ``n``-row guess to a ``2n`` solve. Each complex mode contributes BOTH of its
    real-equivalent partners, ``[Re; Im]`` and ``[-Im; Re]`` -- which is exactly the pair the
    ``2k``-mode solve is looking for."""
    W = jnp.asarray(X0)
    W = W[:, None] if W.ndim == 1 else W
    re, im = jnp.real(W), jnp.imag(W)
    return jnp.concatenate([jnp.concatenate([re, im], axis=0), jnp.concatenate([-im, re], axis=0)], axis=1)


def _thin_real_equivalent_pairs(lam: Any, X: Any, n_half: int):
    """Read a real-equivalent ``2n`` spectrum back as the complex one it represents.

    ``[[A_r, -A_i], [A_i, A_r]]`` carries every complex eigenpair **twice** -- ``x = [Re; Im]`` and
    its ``i``-multiple ``[-Im; Re]`` share an eigenvalue -- so the solve asks for ``2k`` and keeps
    every second mode of the sorted spectrum. A genuinely degenerate complex mode appears four
    times and is correctly thinned to two. The vectors come back complex on the ``n``-space, which
    is what a band structure wants."""
    lam = jnp.asarray(lam)
    order = jnp.argsort(jnp.real(lam))
    keep = order[::2]
    Xa = jnp.asarray(X)
    Xc = _complex_recombine(n_half)(Xa.T).T if Xa.ndim == 2 else _complex_recombine(n_half)(Xa)
    return lam[keep], (Xc[:, keep] if Xc.ndim == 2 else Xc)


def _eigs_constraint_maps(fem_obj: Any, n_full: int):
    """``(restrict, prolong, n_red)`` for the **space-reducing** constraints of an eigenproblem.

    ``fem.solve()`` applies Dirichlet by *row replacement* and periodic ties by a *per-call*
    reduction (:meth:`FemLinearSystem.solve`'s ``periodic=``). Neither survives into
    ``fem.operator[0]``, which is why reading that matrix directly gets an eigenproblem wrong:

    * **Dirichlet** row-replacement leaves identity rows against a full mass row, which injects
      spurious pairs — measured on a 198-DOF Dirichlet square (48 constrained), the lowest spurious
      eigenvalue was 267.4 while the true spectrum starts at 19.9. Small ``k`` misses them by luck;
      a larger ``k`` or ``which="largest"`` does not.
    * **Periodic** ties are dropped entirely — a periodic-in-x unit square returned the *non-periodic*
      Neumann spectrum ``0, π², π², 2π²`` where the truth is ``0, π², 4π², 4π²``.

    Both are the same operation: a prolongation ``P`` (n_full × n_red). Returned as matvec maps rather
    than matrices so the reduced pencil ``PᵀKP`` is never assembled and the LOBPCG path stays
    matrix-free. ``(None, None, n_full)`` when the form is unconstrained.
    """
    per = _eigs_periodic(fem_obj)
    pairs = getattr(getattr(fem_obj, "domain", None), "_fem_native_dirichlet_pairs", None) or []
    if pairs and any(abs(float(val)) > 1e-12 for _d, val in pairs):
        raise ValueError(
            "jno.fem eigs: an INHOMOGENEOUS Dirichlet value has no meaning in K x = λ M x — the "
            "constrained DOFs are eliminated, not driven. Use a homogeneous pin (u(region) - 0.0)."
        )
    dofs = sorted({int(d) for d, _v in pairs})
    if per is not None and dofs:
        raise NotImplementedError(
            "jno.fem eigs: combining periodic ties with a Dirichlet pin is not supported yet — the "
            "Dirichlet DOFs are numbered in the FULL space and would have to be re-indexed into the "
            "periodic main space to compose the two reductions. Use one or the other for now."
        )

    if per is not None:
        from .utils.solver.fem_utils import prolong_periodic, reduce_vector_periodic

        restrict = lambda w: jnp.asarray(reduce_vector_periodic(per, w))  # noqa: E731  Pᵀ w
        prolong = lambda v: jnp.asarray(prolong_periodic(per, v))  # noqa: E731         P v
        n_red = int(jnp.shape(restrict(jnp.zeros(n_full)))[0])
        return restrict, prolong, n_red, "periodic"
    if dofs:
        free = jnp.asarray(sorted(set(range(n_full)) - set(dofs)), dtype=jnp.int32)
        restrict = lambda w: w[free]  # noqa: E731                                      gather (= Pᵀ)
        prolong = lambda v: jnp.zeros(n_full, v.dtype).at[free].set(v)  # noqa: E731    scatter (= P)
        return restrict, prolong, int(free.shape[0]), "dirichlet"
    return None, None, n_full, None


def _contains_network_call(constraint: Any) -> bool:
    """True if a constraint embeds a *network* ModelCall (``jno.nn.wrap(net)(...)``).

    Excludes zero-arg runtime parameters (``jno.np.parameter(...)``, scalar or FEM field). A network
    in a weak form plays one of two roles, disambiguated at the constraint-*set* level (see the
    ``is_vpinn`` routing in :func:`fem`): it *replaces* the trial (``u = net(x, y)`` — the VPINN
    signal; no ``TrialFunction`` appears in any weak constraint) or it is a *coefficient*
    multiplying a genuine trial (``net(x, y) * u.dx * v.dx`` — an assembled, runtime-parametric FE
    system whose kernel re-evaluates the network at the quadrature points)."""
    from .utils.solver.parametric_helpers import _is_runtime_scalar_parameter

    return any(
        isinstance(n, ModelCall) and not _is_runtime_scalar_parameter(n) and _unknown_symbol_of(n) is None
        for n in _walk(_bare(constraint))
    )


def _discover_domain(constraints: List[Any]):
    for c in constraints:
        for v in _spatial_coord_vars(c):
            d = getattr(v, "_domain", None)
            if d is not None:
                return d
    raise ValueError(
        "jno.fem: could not discover a domain from the constraints. "
        "Author the weak form with coordinates from domain.variable(...)."
    )


def _lower_gauge_pin(pin: GaugePin, ties: Any = ()) -> Any:
    """Lower a ``p.pin()`` marker to a single-node Dirichlet residual ``field(node) - value``.

    Picks a deterministic vertex and reuses ``domain.point_region`` + ``domain.variable``, so the
    synthesized residual is identical to a hand-written ``p(xpn, ypn) - value`` -- the value side is
    the literal constant, so the transient route treats it as a plain (time-independent) Dirichlet at
    every step. The pin's coordinate Variables are cached per (domain, field, vertex) so a second
    ``jno.fem(...)`` on the same domain neither re-registers the region nor re-samples (the cached vars
    are Dirichlet-only and never retagged, so reuse is safe).

    **Which vertex.** With no ties, the one nearest the mesh min-corner. With periodic / tied faces
    (``ties``, the ``(main, secondary, ...)`` specs), the vertex nearest the min-corner that lies on NO
    tied face. The min-corner of a periodic box is exactly the node the ties eliminate, and a gauge only
    needs some DOF of the field's constant null space: a node off every tied face is never eliminated,
    never merged with an image, and never has another row summed into it, so the pin is the same plain
    one-node Dirichlet it is without ties, on every route (steady or transient, single-field or coupled,
    conforming or mortar ties). Only a mesh with no vertex off the tied faces (one cell across) falls back
    to the min-corner; the reduction then carries the value to all of its periodic images.
    """
    import numpy as _np

    field = pin.field
    domain = getattr(field, "_domain", None)
    if domain is None:
        raise ValueError("jno.fem: p.pin() needs a field from domain.unknown(...); the pinned symbol carries no domain.")
    dim = int(domain.dimension)
    pts = _np.asarray(domain.mesh.points)[:, :dim]
    corner = pts.min(axis=0)  # deterministic gauge node: the mesh min-corner vertex...
    d2 = ((pts - corner) ** 2).sum(axis=1)
    corner_nid = int(d2.argmin())
    region = getattr(field, "field_region", None)
    if region is not None:
        # ...of the field's REGION (`d.unknown(..., region=R)`): every vertex outside it is already held at 0,
        # and a pin there leaves the constant free -- a singular system that SuperLU still factorises into a
        # finite, wrong answer.
        from .utils.solver.fem_utils import _cell_region_mask

        cells = _np.asarray(domain.mesh.cells_dict["triangle" if dim == 2 else "tetra"])
        m = _np.asarray(_cell_region_mask(domain, region)).reshape(-1)
        if m.shape[0] != cells.shape[0] or not m.any():
            raise ValueError(f"jno.fem: p.pin() on a field of region={region!r} found no cell of that region.")
        outside = _np.ones(len(pts), dtype=bool)
        outside[unique_values(cells[m > 0])] = False
        d2 = _np.where(outside, _np.inf, d2)
    nid = int(d2.argmin())
    if ties:
        # ...or, with ties, the vertex nearest it that no tie touches (either side of any tie: the
        # eliminated side loses its row, the retained side has the eliminated rows summed into it).
        on_tie = _np.zeros(len(pts), dtype=bool)
        every = _np.arange(len(pts))
        for tag in {t for (m, s, *_r) in ties for t in (m, s)}:
            ids = _face_nodes(domain, pts, every, tag)
            if ids is not None:
                on_tie[_np.asarray(ids, dtype=int).reshape(-1)] = True
        if not on_tie.all():
            nid = int(_np.where(on_tie, _np.inf, d2).argmin())
    # Single leading underscore (not "__...__"): the pin node is a genuine single-vertex boundary
    # region that `_region_and_support` must SEE, so its tag must not match the reserved
    # double-underscore filter that hides internal/temporal tags from region detection.
    #
    # Keyed on the field NAME, not `field_key`: the key is a process-global counter, so the tag came
    # out `_gauge_pin_3` on one build and `_gauge_pin_7` on the next -- the one string that kept two
    # otherwise-identical problems from sharing their compiled assembly kernels (the rebuild cache
    # keys on content). The name is deterministic, and just as unique where uniqueness matters:
    # trial names are distinct within a problem, and the per-domain cache WANTS two problems pinning
    # the same-named field on the same domain to share the pin region.
    #
    # A vertex other than the min-corner is named in the tag too: the same field pinned with and without
    # ties on one domain must not share a region that sits at the wrong node for one of them.
    tag = f"_gauge_pin_{getattr(field, 'name', None) or field.field_key}"
    if nid != corner_nid:
        tag = f"{tag}_v{nid}"
    cache = domain.__dict__.setdefault("_gauge_pin_coords", {})
    if tag not in cache:
        domain.point_region(tag, pts[nid])
        cache[tag] = domain.variable(tag, split=True)
    spatial = cache[tag][:dim]
    return field(*spatial) - pin.value


def _saddle_block_positions(fem_obj: "FEM", domain: Any, volume_terms: List[Any]) -> List[tuple]:
    """``(index, name)`` of the field blocks with no diagonal entry -- the structural mark of a saddle system.

    The NAME is what a diagnostic says out loud ("p has no diagonal block"); the INDEX is what a
    preconditioner needs, because it has to address the block in ``fem.blocks`` order.

    A field whose own test function never meets its own trial function contributes no ``(i, i)``
    block, so the assembled operator has a zero diagonal there. That is exactly the Taylor-Hood
    pressure, the Lagrange multiplier of a constraint, and the algebraic field of a mixed DAE -- and
    it is the case a diagonal (Jacobi) preconditioner cannot touch, because there is nothing on the
    diagonal to scale.

    Read from the TERMS, not from an assembled matrix: the structure is the same in every mode, so a
    nonlinear or transient problem is diagnosed as readily as a linear one, at build time and with no
    tangent to assemble.
    """
    from .utils.solver.fem_utils import _infer_fields, _test_field_keys
    from .utils.solver.weak_form import _split_additive_terms

    keys = list(getattr(fem_obj, "_block_field_keys", None) or getattr(fem_obj, "_trial_field_keys", None) or ())
    if len(keys) < 2:
        return []  # a single-field problem has no block structure to be a saddle in
    occupied = set()
    for bare in volume_terms:
        try:
            subs = _split_additive_terms(domain, bare)
        except Exception:  # noqa: BLE001 - a term shape the splitter declines is simply not evidence
            continue
        for _sign, sub in subs:
            test_keys = _test_field_keys(sub)
            if len(test_keys) != 1:
                continue
            tk = next(iter(test_keys))
            try:
                fields, _ = _infer_fields(sub)
            except Exception:  # noqa: BLE001
                continue
            for f in fields:
                occupied.add((tk, f.get("field_key")))
    # field_key -> the name the user gave the symbol, so the warning can say "p" rather than "block 1"
    names = {}
    for c in getattr(fem_obj, "_constraints", ()) or ():
        for n in _walk(_bare(c)):
            if isinstance(n, TrialFunction):
                names.setdefault(getattr(n, "field_key", None), getattr(n, "name", None))
    # A constant tied to a field (`u(region) - U`) or pinned (`U - g`) has a diagonal after all: the tie sums
    # the tied DOFs' rows into its row, the pin is a unit row.
    occupied |= {(k, k) for k in getattr(fem_obj, "_constant_closed_keys", ())}
    out = []
    for i, k in enumerate(keys):
        if (k, k) in occupied:
            continue
        out.append((i, names.get(k) or f"block {i}"))
    return out


def _build_mean_gauge_ops(fem_obj: "FEM", fields: List[Any]) -> tuple:
    """``[(mask, load, sum(load)), ...]`` for the fields gauged by ``p.pin(mean=True)``.

    ``load`` is ``L_i = int phi_i dx`` for the gauged field, padded with zeros into the global DOF
    layout; it is assembled through the public entry on the same domain and element order, which is
    what makes its node ordering match the solution block. Built once, at ``jno.fem`` time -- never
    inside a solve, where an auxiliary assembly would clobber the domain's native-assembly
    attributes mid-flight.
    """
    offsets = getattr(fem_obj, "offsets", None)
    if offsets is None:
        names = ", ".join(str(getattr(f, "name", "?")) for f in fields)
        raise NotImplementedError(
            f"jno.fem: pin(mean=True) on {names} needs the per-field block layout, and this problem "
            "was assembled without one (fem.offsets is None). Use pin() with a node value here, or "
            "report the form -- the zero-mean gauge is wired on every path that reports blocks."
        )
    offsets = [int(o) for o in np.asarray(offsets).reshape(-1)]
    n_dofs = int(offsets[-1])
    domain = fem_obj.domain
    dim = int(getattr(domain, "dimension", 2))
    axes = ("x", "y", "z")[:dim]
    ops = []
    for field in fields:
        blk = fem_obj.block_index(field)
        start, stop = offsets[blk], offsets[blk + 1]
        order = int(getattr(field, "order", 1) or 1)
        key = getattr(field, "field_key", blk)
        a, b = domain.variational_symbols(order=order, names=(f"_gauge{key}_a", f"_gauge{key}_b"))
        co = domain.variable("interior", split=True)
        bind = {ax: co[i] for i, ax in enumerate(axes)}
        ai, bi = a.bind(**bind), b.bind(**bind)
        load_local = np.asarray(fem([ai * bi - 1.0 * bi]).b).reshape(-1)
        if load_local.size != stop - start:
            raise RuntimeError(
                f"jno.fem: pin(mean=True) on {getattr(field, 'name', '?')!r} assembled a {load_local.size}-entry "
                f"volume load for a {stop - start}-dof block; the gauge would weight the wrong nodes."
            )
        total = float(load_local.sum())
        if not np.isfinite(total) or abs(total) <= 0.0:
            raise RuntimeError(
                f"jno.fem: pin(mean=True) on {getattr(field, 'name', '?')!r} measured a domain volume of "
                f"{total!r}; the zero-mean gauge divides by it."
            )
        load = np.zeros(n_dofs)
        load[start:stop] = load_local
        mask = np.zeros(n_dofs)
        mask[start:stop] = 1.0
        ops.append((jnp.asarray(mask), jnp.asarray(load), total))
    return tuple(ops)


def _infer_vec(constraints: List[Any]) -> int:
    """Infer the vector size from the trial's ``value_shape`` across the constraints.

    Scalar → 1, ``value_shape=(2,)`` → 2, etc. (reuses ``_infer_trial_metadata``).
    """
    from .utils.solver.fem_utils import _infer_trial_metadata

    for c in constraints:
        meta = _infer_trial_metadata(_bare(c))
        if meta.get("has_trial"):
            return max(1, int(meta.get("vec", 1)))
    return 1


# (dimension, polynomial order) -> simplex element type; 1D uses the native LINE2 path.
_ELEMENT_FOR = {(2, 1): "TRI3", (2, 2): "TRI6", (3, 1): "TET4", (3, 2): "TET10"}
_P2_ELEMENTS = {"TRI6", "TET10", "QUAD8"}


def _infer_order(constraints: List[Any]) -> int:
    """Max element polynomial order across the trial fields (P1=1, P2=2)."""
    orders = [int(getattr(n, "order", 1)) for c in constraints for n in _walk(_bare(c)) if isinstance(n, TrialFunction)]
    return max(orders) if orders else 1


def _trial_spaces(constraints: List[Any]) -> set:
    """Distinct element families declared across the trial fields (default ``"Lagrange"``)."""
    return {
        str(getattr(n, "space", "Lagrange")) for c in constraints for n in _walk(_bare(c)) if isinstance(n, TrialFunction)
    }


# Families the NATIVE (nodal Lagrange) assembler serves. ``"cover"`` is interpolation-cover
# enrichment: ordinary P1 hats plus extra DOFs at the same nodes, so it is nodal and belongs here,
# not on the non-nodal push-forward path that RT/N1E/Argyris/Morley/Hermite take. Naming the set
# once keeps the routing sites below from drifting apart.
_NATIVE_SPACES = {"Lagrange", "cover"}


def _native_lagrange_ok(domain: Any, constraints: List[Any], weak_bares: List[Any], periodic_ties: List[Any]) -> bool:
    """Whether the native Lagrange assembler should handle this problem.

    Native covers scalar/vector Lagrange P1/P2 on 2D triangle and 3D tetrahedral meshes — single-
    and multi-field, linear/nonlinear, steady & transient, Dirichlet + Neumann/Robin (2D edge / 3D
    tet-face quadrature) + per-region/frozen-coefficient terms, and runtime-parametric *scalar*
    coefficients (steady inverse). This gate rules out what the native Lagrange path does not yet
    cover, which the specialized branches in :func:`fem` handle (or reject as unsupported):

    * FEM *field* (nodal ``k(x)``) parameters — native threads scalar parameters only.

    Note: a runtime-*scalar* parameter AND a single-field nodal FIELD parameter k(x) are allowed here
    (this gate only runs on single-field problems -- multifield returns earlier). The transient call
    sites add their own runtime-parameter exclusion (native transient-parametric is not wired yet).
    Periodic ties are allowed here. A steady tie is reduced in ``_finalize`` (``_build_periodic_reduction``
    fed the native assembly cells); a single-field TRANSIENT tie, scalar or vector, builds its reduction in
    its own branch of :func:`fem`, and a coupled one goes through ``_finalize`` block by block.
    """
    if getattr(domain, "dimension", None) not in (2, 3):
        return False
    if _trial_spaces(constraints) - _NATIVE_SPACES:
        return False
    # complex=True fields: a term coupling the re/im test functions is rejected by the native
    # one-test-field-per-term classifier -> route to the complex branch. Terms lowered by
    # lower_complex_terms are already split per test function and stay native.
    if _couples_complex_tests(constraints):
        return False
    return True


def _couples_complex_tests(constraints: List[Any]) -> bool:
    """Whether a term holds two different test functions of complex=True fields."""
    for c in constraints:
        keys = {
            getattr(n, "field_key", id(n))
            for n in _walk(_bare(c))
            if isinstance(n, TestFunction) and getattr(n, "_complex_field_member", False)
        }
        if len(keys) > 1:
            return True
    return False


def _element_for(dimension: int, order: int) -> str:
    """Simplex element-type label for a ``(dimension, order)`` pair (2D/3D simplex, any order >= 1).

    Legacy names ``TRI3``/``TRI6``/``TET4``/``TET10`` for orders 1-2; a generic
    ``INT-P{k}`` / ``TRI-P{k}`` / ``TET-P{k}`` for every other case. The native Lagrange assembler keys off the integer ``order`` (the basis and the
    promoted P{k} node mesh both come from the same basix element), not this string -- the label is only
    consumed by the VPINN context builder."""
    key = (int(dimension), int(order))
    if key in _ELEMENT_FOR:
        return _ELEMENT_FOR[key]
    if int(dimension) in (1, 2, 3) and int(order) >= 1:
        return f"{ {1: 'INT', 2: 'TRI'}.get(int(dimension), 'TET') }-P{int(order)}"
    raise ValueError(
        f"jno.fem: no built-in element for dimension {dimension}, order {order} "
        "(supported: 1D/2D/3D simplex at order >= 1)."
    )


def _order_of_element(element_type: str) -> int:
    if element_type in _P2_ELEMENTS:
        return 2
    if "-P" in element_type:
        return int(element_type.split("-P")[1])
    return 1


def _field_keys(constraints: List[Any]) -> List[Any]:
    """Ordered distinct trial ``field_key``s across constraints (first appearance).

    Each ``d.unknown()`` call is one coupled field (its trial + test share a key).
    More than one key ⇒ a coupled / mixed multi-field problem."""
    keys: List[Any] = []
    seen: set = set()
    for c in constraints:
        for n in _walk(_bare(c)):
            if isinstance(n, TrialFunction):
                k = getattr(n, "field_key", n.op_id)
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
    return keys


@jax.tree_util.register_pytree_node_class
class Solution:
    """What ``fem.solve()`` returns: the flat vector of every DOF that also reads its fields by name::

        u = fem.solve()
        u.T, u.A, u.I          # nodal T, complex nodal A (from its two real halves), a constant unknown's value
        u["T"], u.fields       # the same by key; the field names
        u[0], u @ u, 2 * u, jnp.linalg.norm(u), np.asarray(u), fem.solve(x0=u)   # still the flat vector

    A scalar field gives ``(n,)``, a vector field ``(n, k)``, a constant unknown its value; a trajectory
    (transient) keeps its leading time axis on every field. A field's name wins over the array attribute of
    the same name: ``u.T`` is the field ``T``, not the transpose (``u.flat.T`` is). The fields are slices of
    the vector, so they are differentiable. It is a pytree of the one vector, so it passes through ``jit``,
    ``grad`` and ``vmap``.

    Args:
        flat: The solved DOF vector, ``(n_dofs,)``, or ``(n_steps, n_dofs)`` for a trajectory.
        layout: Where each field sits in ``flat``: a tuple of ``(name, parts, shape)``, with ``parts`` the
            ``(start, stop)`` slice of the last axis (two slices for a complex field, its real and imaginary
            halves) and ``shape`` the per-node shape (``()`` for a constant unknown, otherwise ``(-1, ...)``).
            ``FEM`` builds it from the problem; it is the static part of the pytree.
    """

    __slots__ = ("flat", "_layout", "__weakref__")
    __array_priority__ = 1000  # numpy defers mixed arithmetic to us

    def __init__(self, flat, layout):
        object.__setattr__(self, "flat", flat)
        object.__setattr__(self, "_layout", layout)

    # -- pytree
    def tree_flatten(self):
        """Pytree flattening: the DOF vector is the one child, the field layout the static auxiliary data."""
        return (self.flat,), self._layout

    @classmethod
    def tree_unflatten(cls, layout, children):
        """Rebuild a ``Solution`` from the field ``layout`` (auxiliary data) and ``children == (flat,)``."""
        return cls(children[0], layout)

    # -- fields
    @property
    def fields(self):
        """The field names, in the solution's order."""
        return tuple(name for name, *_ in self._layout)

    def _field(self, name):
        for nm, parts, shape in self._layout:
            if nm == name:
                u = self.flat
                lead = tuple(u.shape[:-1])
                blocks = [u[..., a:b] for a, b in parts]
                blk = blocks[0] if len(blocks) == 1 else blocks[0] + 1j * blocks[1]
                return blk.reshape(lead + shape) if shape == () else blk.reshape(lead + (-1,) + shape[1:])
        raise AttributeError(
            f"the solution has no field {name!r}; its fields are {', '.join(map(repr, sorted(self.fields)))}."
        )

    def __getattr__(self, name):
        if name.startswith("__") or name in ("flat", "_layout"):
            raise AttributeError(name)
        if any(nm == name for nm, *_ in self._layout):
            return self._field(name)
        try:
            return getattr(self.flat, name)
        except AttributeError:
            raise AttributeError(
                f"the solution has no field or array attribute {name!r}; its fields are "
                f"{', '.join(map(repr, sorted(self.fields)))}."
            ) from None

    def __setattr__(self, name, value):
        raise AttributeError("a Solution is read-only")

    def __dir__(self):
        return sorted(set(object.__dir__(self)) | {n for n in self.fields if n.isidentifier()})

    def __getitem__(self, key):
        return self._field(key) if isinstance(key, str) else self.flat[key]

    # -- the array
    def __jax_array__(self):
        return jnp.asarray(self.flat)

    def __array__(self, dtype=None, copy=None):
        a = np.asarray(self.flat)
        return a if dtype is None else a.astype(dtype)

    def __len__(self):
        return len(self.flat)

    def __iter__(self):
        return iter(self.flat)

    def __float__(self):
        return float(self.flat)

    def __repr__(self):
        return f"Solution(fields={list(self.fields)}, flat={self.flat!r})"


def _solution_op(name):
    def op(self, *other):
        return getattr(self.flat, name)(*[o.flat if isinstance(o, Solution) else o for o in other])

    op.__name__ = name
    return op


for _name in ("add", "sub", "mul", "truediv", "floordiv", "mod", "pow", "matmul"):
    for _n in (f"__{_name}__", f"__r{_name}__"):
        setattr(Solution, _n, _solution_op(_n))
for _n in ("__neg__", "__pos__", "__abs__", "__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__"):
    setattr(Solution, _n, _solution_op(_n))
Solution.__hash__ = None


def _field_names(constraints: List[Any]) -> Dict[Any, str]:
    """``{field_key: symbol name}`` — so a diagnostic can say ``'v'`` rather than a block index."""
    out: Dict[Any, str] = {}
    for c in _lower_unknowns(list(constraints)):  # a `d.unknown()` field is named as its trial symbol
        for n in _walk(_bare(c)):
            if isinstance(n, TrialFunction):
                out.setdefault(getattr(n, "field_key", n.op_id), str(getattr(n, "name", "?")))
    return out


def _term_row_reach(classified: List[Any]) -> List[Tuple[Any, str, Any]]:
    """``[(field_key, support, region)]`` — whose ROWS each weak term populates, and over what.

    A term's row block is set by its **test** function, not its trial: ``-p * div(phi)`` populates the
    displacement rows and the pressure *columns*. A ``(trial, test)`` pair from one ``d.unknown()``
    call shares a ``field_key`` (``domain_class.py``), so these index the same blocks as
    :attr:`FEM.offsets`.

    Read from ``classified``, which is built **before** ``_retag_coords_for_quadrature`` mutates the
    shared coordinate Variables in place — asking a constraint for its region afterwards returns the
    quadrature tag rather than the region the user wrote it on.

    ``region`` is ``None`` for a volume term over the whole domain, which reaches every DOF of its field.
    """
    reach: List[Tuple[Any, str, Any]] = []
    for c, has_test, _has_trial, support, region in classified:
        if not has_test:
            continue  # a Dirichlet pin or an initial condition PRESCRIBES rows rather than populating them
        whole = support == "volume" and region == "volume"
        for nd in _walk(_bare(c)):
            if isinstance(nd, TestFunction):
                reach.append((getattr(nd, "field_key", nd.op_id), support, None if whole else region))
    return sorted(set(reach), key=lambda t: (str(t[0]), t[1], str(t[2])))


def _starved_dofs(fem_obj: Any, domain: Any, reach: List[Any], field_keys: List[Any]) -> List[Tuple[int, List[Any], int]]:
    """``[(block index, regions, n_dead)]`` for fields carrying DOFs that no term reaches.

    When every term touching a field is restricted to a sub-region, that field's DOFs on the rest of
    the mesh sit in no equation at all and the system is structurally singular. Today that surfaces as
    a generic "may be singular/ill-posed" from the matrix-free solver, or as garbage from a direct one.

    Reach is measured with the assembler's OWN region resolution, :func:`fem_utils._cell_region_mask`
    (a cell is in a region iff its centroid is), intersected with each field's own connectivity — so
    this cannot disagree with what was actually assembled. ``domain.tag_node_mask`` is deliberately NOT
    used for volume regions: measured on a two-block domain it returns a mutually **exclusive** and
    incomplete partition (40 + 32 of 78 nodes, 0 shared at the interface, 6 interior nodes in neither),
    which would report well-posed DOFs as starved.

    **Structural only.** This finds a DOF that appears in no term. It does not find general rank
    deficiency — a missing pressure gauge, an unrestrained rigid-body mode — and must not be described
    as if it did. Conservative by construction: any region it cannot resolve skips that field silently
    rather than guessing.
    """
    if not reach or not field_keys:
        return []
    by_key: Dict[Any, set] = {}
    for k, support, r in reach:
        by_key.setdefault(k, set()).add((support, r))
    # Only a region-restricted form can starve a DOF this way. If every field is reached by at least one
    # whole-domain term there is nothing structural to find -- which is every ordinary single-region
    # problem, so the scan cannot regress them.
    if all(any(r is None for _sp, r in by_key.get(k, {("volume", None)})) for k in field_keys):
        return []
    pts, offs = fem_obj.field_points, fem_obj.offsets
    cells_all = getattr(domain, "_fem_native_assembly_cells_all", None)
    if pts is None or offs is None or cells_all is None:
        return []  # a route that does not publish per-field DOF coordinates; nothing to check against

    from .utils.solver.fem_utils import _cell_region_mask

    _dp, _tv = _prescribed_dofs(domain)
    pinned = {int(d) for d, _g in _dp} | {int(d) for d in _tv}
    _const_blocks = list(getattr(fem_obj, "_block_constant", None) or [])
    out: List[Tuple[int, List[Any], int]] = []
    for i, key in enumerate(field_keys):
        spec = by_key.get(key)
        if spec is None or any(r is None for _sp, r in spec) or i >= len(cells_all) or i >= len(pts):
            continue
        if i < len(_const_blocks) and _const_blocks[i]:
            continue  # a constant's one DOF is reached by any term on any region -- its rows are integrals
        pts_i, cells_i = np.asarray(pts[i]), np.asarray(cells_all[i])
        reached = np.zeros(len(pts_i), dtype=bool)
        try:
            for support, r in spec:
                if support == "volume":
                    m = np.asarray(_cell_region_mask(domain, r)).reshape(-1)
                    if m.shape[0] != cells_i.shape[0]:
                        raise LookupError(r)
                    reached[unique_values(cells_i[m > 0])] = True
                else:
                    # a surface term reaches its facet's nodes; `tag_node_mask` IS reliable for a
                    # boundary tag (it is what `FEM.region_dofs` resolves with)
                    bm = domain.tag_node_mask(r, pts_i)
                    if bm is None:
                        raise LookupError(r)
                    reached |= np.asarray(bm, dtype=bool)
        except LookupError:
            continue  # unresolvable region: stay quiet rather than report a DOF as dead on a guess
        vec = int(fem_obj._field_vec(i))
        base = int(offs[i])
        dead = [base + int(nd) * vec + c for nd in np.flatnonzero(~reached) for c in range(vec)]
        dead = [dd for dd in dead if dd not in pinned]
        if dead:
            out.append((i, sorted((r for _sp, r in spec), key=str), len(dead)))
    return out


def _field_key_of(constraint: Any) -> Any:
    """The trial ``field_key`` of an essential (Dirichlet) constraint."""
    for n in _walk(_bare(constraint)):
        if isinstance(n, TrialFunction):
            return getattr(n, "field_key", n.op_id)
    return None


def _normalize_quad_tag(tag: Any, boundary_regions: Any) -> Any:
    """Undo a quadrature retag this module produced, so region detection is robust to a
    coordinate Variable that was already retagged by an earlier (or interleaved) ``jno.fem``
    call (``_retag_coords_for_quadrature`` mutates ``Variable.tag`` in place; reusing a stored
    coord var across two ``fem()`` calls otherwise leaves its tag as ``"gauss_<region>"`` and
    silently misclassifies the term as volume). The retag is total + reserved
    (``boundary -> "gauss_{region}"``), so stripping ``gauss_`` recovers the region exactly.

    Defensive: only strip ``gauss_<r>`` when ``<r>`` is an actual boundary region, so a
    user region with an unusual name is never silently rewritten -- we only ever undo a tag
    we ourselves produced. ``"fem_gauss"`` (volume) is left as-is and falls through to volume.
    """
    if isinstance(tag, str) and tag.startswith("gauss_"):
        region = tag[len("gauss_") :]
        if region in (boundary_regions or {}):
            return region
    return tag


def _region_and_support(constraint: Any, domain: Any, *, integrand: bool = False) -> Tuple[str, str]:
    """Return ``(support, region_id)`` for a constraint.

    ``support`` is ``"volume"`` or ``"boundary"``; ``region_id`` is ``"volume"``
    for volume terms and the boundary tag otherwise. Region comes from the tags
    of the constraint's coordinate Variables; a constraint must resolve to a
    single region.
    """
    _bregions = getattr(domain, "_boundary_regions", {})

    def _region_of(tag: str) -> str:
        # an outward-normal Variable `n_<region>` (from domain.variable(region, normals=True)) belongs
        # to its region, not a separate one -- so `g*(v·n)` on a boundary is a single-region term.
        if tag.startswith("n_") and tag[2:] in _bregions:
            tag = tag[2:]
        # a contact Variable `gap_<secondary>` / `slide_<secondary>` (from u.gap / u.slide) likewise belongs
        # to the secondary face, not a region of its own -- so `p(g) * (n·v)` on that face stays a
        # single-region term.
        if tag.startswith("gap_") and tag[4:] in _bregions:
            tag = tag[4:]
        if tag.startswith("slide_") and tag[6:] in _bregions:
            tag = tag[6:]
        return _normalize_quad_tag(tag, _bregions)

    def _is_across(tag) -> bool:
        # `u.across(main)` reads ANOTHER face, but it belongs to the face the term is integrated on; a face
        # operator's symbol `S(trace)` (`faceop_*`) belongs to the face its trace is bound to
        return isinstance(tag, str) and tag.startswith(("across_", "faceop_"))

    def _effective_tag(v) -> str:
        # A coord reused from an earlier jno.fem() call has its `.tag` already rebound to the quadrature
        # pool ("fem_gauss" / "gauss_<tag>"); recover its original region from `_jno_region_tag` so a
        # sub-region term is still detected on reuse (see `_retag_coords_for_quadrature`).
        t = v.tag
        if isinstance(t, str) and (t == "fem_gauss" or t.startswith("gauss_")):
            return getattr(v, "_jno_region_tag", t)
        return t

    tags = {
        _region_of(_effective_tag(v))
        for v in _spatial_coord_vars(constraint)
        if isinstance(_effective_tag(v), str)
        and not _effective_tag(v).startswith("__")
        and not _is_across(_effective_tag(v))
    }
    # The t=t0 slice is its own support; an IC residual lives here. A *velocity* IC `u.t(initial)-v0`
    # carries its region only on the temporal variable (the `.t` derivative drops the spatial bind),
    # tagged `__time_initial__` -- detect that so a second-order velocity IC classifies as 'initial'.
    initial_temporal = any(
        isinstance(n, Variable) and getattr(n, "axis", None) == "temporal" and getattr(n, "tag", None) == "__time_initial__"
        for n in _walk(_bare(constraint))
    )
    if "initial" in tags or initial_temporal:
        return "initial", "initial"
    # Interior sub-region (sub-domain) volume term: the coords carry a registered interior region --
    # a geometry part (`_source_regions`) or a `domain.tag` predicate that is NOT a boundary region.
    # The term integrates over that region's cells only (per-cell centroid mask, applied at assembly).
    # The default whole-domain interior tags normalize to "volume", so they never match here.
    src_regions = getattr(domain, "_source_regions", {}) or {}
    tag_preds = getattr(domain, "_tag_predicates", {}) or {}
    shape_regions = getattr(domain, "_shape_regions", {}) or {}

    _VOL_CELLS = {"tetra", "tetra10", "hexahedron", "wedge", "pyramid", "triangle", "triangle6", "quad"}

    def _volume_cell_regions():
        """Names in the mesh's ``cell_sets`` that select TOP-DIMENSIONAL cells (a gmsh physical
        volume in 3-D / surface in 2-D), i.e. the ones a *volume* term could plausibly mean."""
        _m = getattr(domain, "mesh", None)
        _cs = getattr(_m, "cell_sets", None) or {}
        if not _cs:
            return set()
        _dim = int(getattr(domain, "dimension", 3))
        _want = {"tetra", "tetra10", "hexahedron", "wedge", "pyramid"} if _dim == 3 else {"triangle", "triangle6", "quad"}
        _blocks = list(getattr(_m, "cells", None) or [])
        _out = set()
        for _nm, _entries in _cs.items():
            for _bi, _arr in enumerate(_entries or []):
                if _arr is None or len(_arr) == 0 or _bi >= len(_blocks):
                    continue
                if _blocks[_bi].type in _want:
                    _out.add(_nm)
                    break
        return _out

    def _subregion_id(t: str):
        # `from_regions` registers a geometry part's interior under the tag ``interior_<name>`` (see
        # PolygonDomain._register_interior_tag) while the part itself is keyed *bare* in
        # ``_source_regions``. Map the tag back to the bare region so the per-cell ``RegionMask``
        # (resolved via ``_cell_region_mask`` -> ``_source_regions[name]``) restricts integration to it.
        # Without this, a term on ``interior_<name>`` falls through to whole-domain "volume" and the
        # per-region material / source is silently integrated over the entire mesh.
        if t in src_regions:
            return t
        if t.startswith("interior_") and t[len("interior_") :] in src_regions:
            return t[len("interior_") :]
        if t in tag_preds and t not in _bregions:
            return t
        if t in shape_regions:
            return t
        return None

    # An interior sub-region tag takes precedence over a coincidental boundary-region collision:
    # `from_regions` may also register a fully-enclosed part's `interior_<name>` tag in
    # `_boundary_regions` (its mesh boundary is a closed internal interface). For a VOLUME term (test
    # function present) that part must integrate over its *cells*, not be misread as a (face-less)
    # boundary term -> b == 0. But a TRIAL-ONLY Dirichlet `u(interior_<name>) - g` legitimately pins
    # that region's *node set* (a volumetric hard constraint), so there the boundary/node-set
    # classification is exactly what we want -- keep it.
    # A FUNCTIONAL is the third kind of entry: test-free like a Dirichlet constraint, but volumetric
    # like a weak term. The node-set reading below is right for `u(interior_<name>) - g` and wrong for
    # `∫ F dΩ`, and the test function cannot tell them apart -- so `integrand=True` says which it is.
    has_test = _contains(constraint, TestFunction) or integrand
    if has_test:
        # The whole-domain interior ("interior") is never a boundary -- even if a coarse mesh left every
        # interior node lying on the boundary and so registered "interior" in `_boundary_regions`. A
        # VOLUME weak-form term must integrate over cells, not be misread as a (face-less) boundary term
        # (this mirrors the sub-region `_subregion_id` guard: both are interior regions that happen to
        # collide with a boundary-region node set). Without this, a coarse-mesh weak form with any surface
        # term classifies the volume term as boundary -> empty `volume_terms` -> "no trial fields".
        boundary_tags = {t for t in tags if t in _bregions and _subregion_id(t) is None and t != "interior"}
    else:
        boundary_tags = {t for t in tags if t in _bregions}
    interiorish = tags - boundary_tags

    if len(boundary_tags) > 1 or (boundary_tags and interiorish):
        raise ValueError(
            f"jno.fem: a residual spans multiple regions {sorted(tags)}; each residual must live on a single region. "
            "Write the volume term and each boundary term as separate entries of the list, "
            "e.g. jno.fem([volume_term, boundary_term, u(x, y) - g])."
        )
    if boundary_tags:
        # A gmsh physical VOLUME also registers a node set, so it can land in `_boundary_regions` and
        # be read as a (face-less) surface term -- which assembles to exactly nothing. Measured: a
        # term on `core` produced b = 0 with no warning. Catch it here as well as in the volume
        # branch below; the two misreadings differ but both are silent.
        _volnames = _volume_cell_regions()
        _bad = sorted(t for t in boundary_tags if t in _volnames and t != "boundary")
        if _bad:
            raise ValueError(
                _REGION_VOLUME_MSG.format(names=_bad, how="read as a surface term, assembling to exactly zero")
            )
        return "boundary", next(iter(boundary_tags))

    subregions = {r for r in (_subregion_id(t) for t in interiorish) if r is not None}
    if len(subregions) > 1:
        raise ValueError(
            f"jno.fem: a volume residual spans multiple sub-regions {sorted(subregions)}; "
            "each residual must live on a single region."
        )
    if subregions:
        return "volume", next(iter(subregions))

    # A named cell region read from a mesh file (a gmsh physical VOLUME) resolves as a coordinate
    # view -- `d.variable("core")` returns exactly that region's points -- but it has no
    # `_subregion_id`, because that only knows shapely parts and tag predicates. It would therefore
    # fall through to whole-domain "volume" below and integrate over the ENTIRE mesh: silently, and
    # wrong by whatever fraction of the mesh the region is not (measured on a 4-material mesh:
    # a term on `air` integrated to the full 69,694 mm^3 instead of the air's 66,445, and one on
    # `core` produced 0). Refuse rather than return a plausible wrong number.
    _named = sorted(t for t in interiorish if t != "interior" and t in _volume_cell_regions())
    if _named:
        raise ValueError(_REGION_VOLUME_MSG.format(names=_named, how="integrated over the WHOLE mesh"))
    return "volume", "volume"


_REGION_VOLUME_MSG = (
    "jno.fem: volume term on mesh cell region(s) {names}. Restricting a VOLUME term to a named cell "
    "region is not implemented -- the term is instead {how}, with no warning.\n"
    "  Put the per-region material or source in the COEFFICIENT rather than the quadrature domain.\n"
    "  A named region of the mesh file is a valid key, so this reads straight off the physical volumes:\n"
    '      k = d._by_region({{"steel": 16.0, "air": 0.026}})     # one value per cell, exact membership\n'
    '      d.attach("steel", k=16.0)                          # or attach it and use d.k\n'
    "  A shapely sub-region or a d.tag(...) predicate also restricts correctly.\n"
    "  (d.variable(<region>) DOES restrict a SURFACE term; only the volume path is missing.)"
)


def _retag_coords_for_quadrature(constraint: Any, support: str, region_id: str) -> None:
    """Point a weak term's coordinate Variables at the FEM quadrature pool.

    The assembly kernels bind a coordinate Variable to the live quadrature points
    only when its tag is ``"fem_gauss"`` (volume) or ``"gauss_<tag>"`` (surface);
    Jacobians use the coordinate's ``dim`` (axis), so derivatives are unaffected.
    """
    target = "fem_gauss" if support == "volume" else f"gauss_{region_id}"
    for v in _spatial_coord_vars(constraint):
        # outward-normal Variables (`n_<region>`) and the element geometry symbols (`cell_size`,
        # `cell_metric`) are not
        # quadrature coordinates -- leave their tag so they stay resolvable from the domain context.
        if (
            isinstance(v.tag, str)
            and v.tag not in ("fem_gauss", "cell_size", "cell_metric")
            and not v.tag.startswith(("gauss_", "n_", "gap_", "slide_", "across_", "faceop_"))
        ):
            # Remember the region before rebinding to the quadrature pool. The retag must persist for
            # lazy operators (nonlinear/transient re-read `.tag` at call time), but the SAME coord object
            # is often reused in a later jno.fem() call, where region detection must still recover the
            # original region -- `_region_and_support` reads `_jno_region_tag` when `.tag` is a quad tag.
            if not hasattr(v, "_jno_region_tag"):
                v._jno_region_tag = v.tag
            v.tag = target


def _coordinate_rates(node: Any) -> List[Any]:
    """Every ``coord.d(t)`` in a tree: a Jacobian of a spatial coordinate Variable with respect to time."""
    from .trace import Jacobian

    return [
        n
        for n in _walk(node)
        if isinstance(n, Jacobian)
        and isinstance(n.target, Variable)
        and getattr(n.target, "axis", None) == "spatial"
        and any(getattr(v, "axis", None) == "temporal" for v in n.variables)
    ]


def _rewrite_mesh_velocity(constraints: List[Any], geometry: List[Any], domain: Any) -> Tuple[List[Any], Any]:
    """Give ``coord.d(t)`` inside a weak form its meaning: the MESH velocity ``w``.

    On a moving mesh a nodal value rides with its vertex, so its time derivative is the ALE derivative
    ``∂u/∂t|_X = ∂u/∂t|_x + w·∇u``. A transport equation written on the moving mesh therefore carries the
    mesh velocity -- ``u_t + (c - w)·∇u = ...`` -- and ``w`` is written as what it is, the rate of a
    coordinate: ``xi.d(ti)``, ``yi.d(ti)``. Every such rate in a test-carrying term becomes a component of
    ONE internal :class:`jno.trace.MeshVelocityField`, whose per-step vertex values ``(X_{n+1} - X_n)/dt``
    the moving-mesh driver delivers: the discrete motion of every vertex, harmonically extended ones included.

    Runs before any detector reads the weak forms (transient detection counts ``d/dt`` of anything; the
    retag rewrites coordinate tags), so everything downstream sees ``w`` as known data. Refused by name: a
    rate with no geometry term (``w`` would be identically zero), the rate of a symbol derived from the
    mesh, a mixed or repeated derivative, and the rate of the mesh velocity itself."""
    import copy

    from .trace import Jacobian, MeshVelocityField, substitute

    W = None
    out: List[Any] = []
    for c in constraints:
        bare = _bare(c)
        rates = _coordinate_rates(bare) if isinstance(bare, Placeholder) else []
        if not rates or not _contains(c, TestFunction):
            out.append(c)
            continue
        if not geometry:
            raise ValueError(
                "jno.fem: a weak form differentiates a coordinate in time (`xi.d(ti)`), which is the MESH "
                "velocity -- but no term moves the mesh, so it would be identically zero. Add a geometry term "
                "(`xb.d(tb) - v`) that states the motion, or drop the mesh-velocity term."
            )
        _region_and_support(c, domain)  # on the ORIGINAL term, so a rate from another region still raises
        ids = {id(j) for j in rates}
        for j in rates:
            tg = getattr(j.target, "tag", None)
            if isinstance(tg, str) and (tg in ("cell_size", "cell_metric") or tg.startswith(("n_", "gap_", "slide_"))):
                raise ValueError(
                    f"jno.fem: a weak form differentiates {tg!r} in time, but that is not a mesh coordinate -- "
                    "it is derived FROM the mesh. The mesh velocity is the rate of a coordinate: `xi.d(ti)`."
                )
            if len(j.variables) != 1:
                raise ValueError(
                    "jno.fem: a weak form takes a mixed or repeated derivative of a coordinate. The mesh "
                    "velocity is the first time derivative of a coordinate, `xi.d(ti)`, and nothing else."
                )
        for n in _walk(bare):
            if (
                isinstance(n, Jacobian)
                and id(n) not in ids
                and any(getattr(v, "axis", None) == "temporal" for v in n.variables)
                and any(id(m) in ids for m in _walk(n.target))
            ):
                raise ValueError(
                    "jno.fem: a weak form takes the time derivative of the mesh velocity (`xi.d(ti).d(ti)`, the "
                    "mesh acceleration). Only the mesh velocity itself, `xi.d(ti)`, is available."
                )
        if W is None:
            W = MeshVelocityField(int(domain.dimension))
        view = W._field_view()
        new_bare = substitute(bare, {j: _bare(view[int(j.target.dim[0])]) for j in rates})
        if _coordinate_rates(new_bare):
            raise NotImplementedError(
                "jno.fem: a mesh-velocity term `xi.d(ti)` sits inside a construct the rewrite cannot reach "
                "(a normal derivative of a view, say). Write it as a plain factor of the weak form."
            )
        if _is_view(c):
            c = copy.copy(c)  # keeps the view's `_coord_vars`, which carry a bound term's region
            c._expr = new_bare
        else:
            c = new_bare
        out.append(c)
    return out, W


def _constant_of(node: Any) -> Optional[float]:
    """Best-effort scalar extraction from a constant/Literal node."""
    for attr in ("value", "val", "data", "constant"):
        if hasattr(node, attr):
            try:
                return float(getattr(node, attr))
            except (TypeError, ValueError):
                return None
    try:
        return float(node)
    except (TypeError, ValueError):
        return None


def _scalar_const(node: Any) -> Optional[complex]:
    """Complex-aware scalar extraction from a constant/Literal node (returns None if not a scalar)."""
    for attr in ("value", "val", "data", "constant"):
        if hasattr(node, attr):
            v = getattr(node, attr)
            try:
                if np.ndim(v) != 0:
                    return None
                return complex(v)
            except (TypeError, ValueError):
                return None
    try:
        return complex(node)
    except (TypeError, ValueError):
        return None


def _tie_phase(bare: Any) -> Optional[complex]:
    """The Bloch phase of a tie ``u(A) - phase*u(B)``: ``1`` for plain periodic, a complex scalar for a
    quasi-periodic (Bloch) tie, or ``None`` when the relation is not a valid tie (anti-periodic, etc.).

    The secondary side (left) must be a bare trial; the main side (right) is a bare trial (phase 1) or a
    constant-scalar times a bare trial (the Bloch factor ``e^{i k·L}``)."""
    if getattr(bare, "op", None) != "-":
        return None
    left, right = bare.left, bare.right
    if getattr(left, "op", None) in {"+", "-", "*", "/"}:  # secondary side must be a bare trial
        return None
    rop = getattr(right, "op", None)
    if rop is None:
        return 1.0 + 0.0j  # plain periodic  u(A) - u(B)
    if rop == "*":  # Bloch  c*u(B) (either factor order), c a constant scalar
        for a, b in ((right.left, right.right), (right.right, right.left)):
            c = _scalar_const(a)
            if c is not None and getattr(b, "op", None) is None:
                return c
    return None


def _default_direct(fem_obj):
    """The ``linear=`` of a runtime-parametric form solved with nothing asked of it, or ``None`` to keep JAX's
    ``spsolve`` (``FemLinearSystem.solve``'s default): what ``jno.solve.lu()`` resolves to, when that is not spsolve."""
    from .solve import _preferred_direct_backend, lu

    if fem_obj._mode != "linear" or not isinstance(fem_obj._op, FemLinearSystem):
        return None
    periodic = fem_obj._periodic_2n if fem_obj._complex_n is not None else fem_obj._periodic
    if getattr(fem_obj, "_geometry", None) or periodic is not None:
        return None
    return lu(backend="cudss") if _preferred_direct_backend() == "cudss" else None


def _preferred_direct_solve(A, b):
    """``A x = b`` through the backend ``jno.solve.lu()`` resolves to where this solve runs (cuDSS on a float64 GPU
    that has it, else JAX's ``spsolve``). The sparse-direct default of the steady branches that need one because a
    Krylov iteration does not converge on them (periodic reduction, 1-D, complex, Hermite/Argyris/Morley), so there is
    one definition of "the default direct solver" rather than a hard-wired ``spsolve`` per branch."""
    from .solve import lu
    from .utils.solver.solver_api import at_solve_spec

    return at_solve_spec(lu())(A, b)


def _default_saddle_step_solve(fem_obj):
    """``jno.solve.lu()`` for a linear transient whose step operator is a SADDLE (an index-2 row: zero mass and
    a zero diagonal, the incompressibility row), else ``None`` (the Krylov step default). Jacobi has nothing to
    scale on those rows and the Schur complement shrinks with dt, so the Krylov default broke down: measured
    on unsteady Stokes (P2/P1), fine at dt = 1e-3 and NaN at dt = 1e-4 and below. A moving mesh and a periodic
    reduction keep their own drivers."""
    if fem_obj._mode != "transient" or not fem_obj.is_linear or getattr(fem_obj, "_geometry", None):
        return None
    periodic = fem_obj._periodic_2n if fem_obj._complex_n is not None else fem_obj._periodic
    if periodic is not None:
        return None
    from .utils.solver.solver_api import _is_saddle_block

    if not _is_saddle_block(fem_obj._op):
        return None
    from .solve import lu

    return lu()


def _route_line(fem_obj, *, linear=None, precond=None, nonlinear=None, time=None) -> str:
    """One line naming the route a ``solve()`` actually took.

    Which solver ran is currently unknowable from the outside, and it is not a detail: the same
    elasto-plastic march measured 1194 s on the matrix-free Newton (then the default) and 14.6 s with a
    sparse-direct tangent. A user who cannot see which one ran cannot see that difference either.
    """
    _DIRECT = {"lu", "lu-host", "lu-cudss", "lu-pardiso", "dense", "pardiso", "cudss", "sparse_lu", "direct"}

    def _nm(spec, default):
        return default if spec is None else (getattr(spec, "name", None) or type(spec).__name__.lower())

    def _lin(default="bicgstab (matrix-free)"):
        """The inner linear solver, and its preconditioner only if it HAS one. A direct factorisation
        does not, and printing `precond jacobi` beside `lu` states something untrue."""
        name = _nm(linear, default)
        if str(name).split("(")[0].strip() in _DIRECT:
            return str(name)
        return f"{name} + {_nm(precond, 'jacobi')}"

    mode = fem_obj._mode
    # The default Newton runs on the assembled tangent whenever the assembler provides one (newton_default).
    # ``jno.fem(matrix_free=True)``: the tangent is never assembled, the default Newton is Newton-Krylov.
    _op_ = getattr(fem_obj, "_op", None)
    _assembled = getattr(_op_, "jacobian", None) is not None and not getattr(_op_, "matrix_free", False)
    _newton = "newton (assembled tangent)" if _assembled else "newton-krylov (JFNK)"
    if mode == "transient":
        # The default is whatever theta the block was assembled with: a `u.tt` block carries 1/2 (it must not
        # be damped), a first-order one 1.
        _md = getattr(_op_, "metadata", None) or {}
        _th = float(_md.get("theta", 1.0)) if isinstance(_md, dict) else 1.0
        step = _nm(
            time,
            "theta(1/2) trapezoidal"
            if _th == 0.5
            else f"theta({_th:g}) backward-Euler"
            if _th == 1.0
            else f"theta({_th:g})",
        )
        inner = _nm(nonlinear, _newton) if not fem_obj.is_linear else _lin()
        return f"solve: transient · {step} · per step {inner}"
    if mode == "nonlinear":
        # What the Newton slot does with the tangent decides the inner solve: direct=True factorises it (or, with
        # none assembled, a dense one it materialises), direct=None iterates on it, direct=False ignores it.
        _direct = getattr(nonlinear, "direct", None) if nonlinear is not None else None
        if _direct is True:
            default_inner = "lu (assembled tangent)" if _assembled else "dense (materialised Jacobian)"
        elif _assembled and _direct is None:
            default_inner = "bicgstab (assembled)"
        else:
            default_inner = "bicgstab (matrix-free)"
        return f"solve: nonlinear · {_nm(nonlinear, _newton)} · inner {_lin(default_inner)}"
    if isinstance(getattr(fem_obj, "_op", None), FemLinearSystem) and precond is None:
        # a runtime-parametric form solves on a sparse-direct factorisation unless told otherwise
        return f"solve: {mode} · {_lin('lu (JAX spsolve)')}"
    return f"solve: {mode} · {_lin()}"


def _field_num_components(constraint: Any) -> int:
    """Number of components of the trial field a constraint names (``1`` for a scalar)."""
    trials = [n for n in _walk(_bare(constraint)) if isinstance(n, TrialFunction)]
    vs = tuple(getattr(trials[0], "value_shape", ()) or ()) if trials else ()
    return int(np.prod(vs)) if vs else 1


def _is_constant_trial(node: Any) -> bool:
    """A constant unknown's trial symbol (``domain.unknown(..., constant=True)``)."""
    return isinstance(node, TrialFunction) and bool(node.__dict__.get("_is_constant", False))


def _constant_side(node: Any) -> Optional[Tuple[Any, Optional[int]]]:
    """``(constant trial, component or None)`` if ``node`` is a bare constant ``U`` or one entry ``U[k]``."""
    node = _bare(node)
    if _is_constant_trial(node):
        return node, None
    if getattr(node, "_name", None) == "getitem" and len(getattr(node, "args", None) or []) == 1:
        tgt = _bare(node.args[0])
        if _is_constant_trial(tgt):
            from .utils.solver.fem_utils import _flat_component_index

            ints = [k for k in node.getitem_key if isinstance(k, int)]
            return tgt, _flat_component_index(tgt, ints)
    return None


def _constant_tie_spec(constraint: Any, domain: Any) -> Optional[Tuple[Any, str, Optional[int], Any, Optional[int]]]:
    """Recognise a tie of a field to a constant, ``u(region) - U`` or ``u(region)[i] - U`` (also ``U[k]``).

    Returns ``(field_key, region, comp, constant_trial, constant_comp)``, or ``None`` for anything else.
    The tie makes every DOF of ``u`` (component ``i``) on the region the SAME unknown as ``U``: it is
    eliminated exactly, ``u = P ũ`` with the tied rows summed into U's row -- no penalty, and the reaction
    the tie carries is the virtual work of the constrained DOFs, as it is for a periodic tie."""
    bare = _bare(constraint)
    if getattr(bare, "op", None) != "-" or _contains(bare, TestFunction):
        return None
    left, right = bare.left, bare.right
    for field_side, const_side in ((left, right), (right, left)):
        cs = _constant_side(const_side)
        if cs is None:
            continue
        trials = [n for n in _walk(_bare(field_side)) if isinstance(n, TrialFunction)]
        if not trials or any(_is_constant_trial(t) for t in trials):
            return None
        comp = _component_index_of(_bare(field_side))
        if not (isinstance(_bare(field_side), TrialFunction) or comp is not None):
            raise ValueError(
                "jno.fem: a tie to a constant must be `u(region) - U` or `u(region)[i] - U` -- affine in the "
                f"field, with the constant alone on the other side. Got: {field_side!r}."
            )
        U, ucomp = cs
        field = trials[0]
        n_field = _field_num_components(constraint) if comp is None else 1
        n_const = U.num_components if ucomp is None else 1
        if comp is None and ucomp is None and tuple(field.value_shape) != tuple(U.value_shape):
            raise ValueError(
                f"jno.fem: `u(region) - U` ties every component, so u and U need the same value shape; got "
                f"{tuple(field.value_shape)} and {tuple(U.value_shape)}. Tie one component, `u(region)[i] - U`."
            )
        if n_field != n_const and not (comp is None and ucomp is None):
            raise ValueError(
                f"jno.fem: the tie `u(region){'' if comp is None else f'[{comp}]'} - U{'' if ucomp is None else f'[{ucomp}]'}` "
                f"pairs {n_field} field component(s) with {n_const} constant value(s)."
            )
        support, region = _region_and_support(constraint, domain)  # U carries no coordinates
        if support not in ("boundary", "volume") or region == "volume":
            raise ValueError(
                "jno.fem: a tie to a constant names a region of the field -- bind the field to a boundary or a "
                f"named sub-region, `u(xb, yb) - U`; got support {support!r}, region {region!r}."
            )
        return getattr(field, "field_key", field.op_id), region, comp, U, ucomp
    return None


def _constant_pin_spec(constraint: Any) -> Optional[Tuple[Any, Optional[int], Any]]:
    """``U - value`` (or ``U[k] - value``): an essential value for a constant unknown. ``(trial, comp, value)``."""
    bare = _bare(constraint)
    if _contains(bare, TestFunction):
        return None
    trials = [n for n in _walk(bare) if isinstance(n, TrialFunction)]
    if trials and all(_is_constant_trial(t) for t in trials) and getattr(bare, "op", "-") not in ("-", None):
        raise ValueError(
            "jno.fem: an essential value of a constant unknown is written `U - g` (or `U[k] - g`); got "
            f"{bare!r}. A test-free term in constants alone has no other meaning."
        )
    if getattr(bare, "op", None) != "-":
        return None
    for const_side, value in ((bare.left, bare.right), (bare.right, bare.left)):
        cs = _constant_side(const_side)
        if cs is None:
            continue
        if _contains(value, TrialFunction):
            return None
        if any(isinstance(n, Variable) for n in _walk(_bare(value))):
            raise ValueError(
                "jno.fem: the value of a constant unknown, `U - g`, must not depend on position -- U is one "
                "number over the whole domain."
            )
        return cs[0], cs[1], value
    return None


def _check_constant_field_scope(domain: Any, constraints: List[Any], is_vpinn: bool) -> None:
    """A constant unknown is wired on the native 2-D/3-D Lagrange assembler only -- the same scope as a
    symmetric field, and for the same reason: that assembler is the one that knows its one-node layout."""
    if not any(_is_constant_trial(n) for c in constraints for n in _walk(_bare(c))):
        return
    where = None
    if getattr(domain, "dimension", None) not in (2, 3):
        where = f"a {getattr(domain, 'dimension', '?')}-D domain"
    elif is_vpinn:
        where = "a VPINN (network trial)"
    elif _trial_spaces(constraints) - {"Lagrange"}:
        where = "a form mixing in a non-nodal element family"
    elif _couples_complex_tests(constraints):
        where = "a complex form"
    if where is not None:
        raise NotImplementedError(
            f"jno.fem: a constant unknown (constant=True) is supported on the native 2-D/3-D Lagrange assembler "
            f"only, not on {where}."
        )


def _build_constant_tie_reduction(
    fem_obj: Any, ties: List[Any], prescribed: List[int], slip: Optional[dict] = None
) -> dict:
    """The prolongation ``u = P ũ`` that makes each tied DOF the constant's DOF.

    One global selection over the whole (multi-field) vector -- a tie crosses field blocks, which the
    per-field periodic layout cannot express -- in the single-block periodic format, so the whole
    reduce / solve / prolong / restrict path is reused. A tied DOF that is also prescribed by a Dirichlet
    condition keeps its own row (the prescribed value wins), exactly as on a periodic face.

    With ``slip`` (a slip reduction from :func:`_build_slip_reduction`) the result is the composition
    ``P_slip · P_tie``; see :func:`_compose_slip_and_constant_ties`."""
    import jax.experimental.sparse as jsparse

    n = int(fem_obj.dofs)
    keys = list(getattr(fem_obj, "_block_field_keys", None) or [])
    offs = list(fem_obj.offsets)
    pres = {int(d) for d in prescribed}
    main_of: Dict[int, int] = {}
    for fk, region, comp, U, ucomp in ties:
        if fk not in keys or U.field_key not in keys:
            raise ValueError("jno.fem internal: a tie names a field that is not part of the assembled system.")
        fi, ui = keys.index(fk), keys.index(U.field_key)
        comps = [comp] if comp is not None else list(range(fem_obj._field_vec(fi)))
        for j, c in enumerate(comps):
            uc = ucomp if ucomp is not None else (0 if comp is not None else j)
            main = int(offs[ui]) + int(uc)
            for d in np.asarray(fem_obj.region_dofs(region, field=fi, component=c)).reshape(-1):
                d = int(d)
                if d in pres:
                    continue
                if d in main_of and main_of[d] != main:
                    raise ValueError(
                        f"jno.fem: DOF {d} is tied to two different constants (regions overlap). A value cannot "
                        "equal two independent unknowns; tie it once."
                    )
                main_of[d] = main
    if not main_of:
        raise ValueError(
            "jno.fem: a tie `u(region) - U` matched no free DOF -- the region is empty on this field's nodes, "
            "or every node on it is already prescribed by a Dirichlet condition."
        )
    if slip is not None:
        return _compose_slip_and_constant_ties(slip, main_of, n)
    sec = np.zeros(n, dtype=bool)
    sec[list(main_of)] = True
    kept = np.flatnonzero(~sec)
    col = -np.ones(n, dtype=np.int64)
    col[kept] = np.arange(kept.size)
    rows = np.arange(n)
    cols = col.copy()
    for d, m in main_of.items():
        cols[d] = col[m]
    P = jsparse.BCOO((jnp.ones(n), jnp.asarray(np.stack([rows, cols], axis=1), dtype=jnp.int32)), shape=(n, int(kept.size)))
    return {"P": P, "kept_nodes": kept, "vec": 1, "is_selection": True, "coupling": "constant_tie"}


def _compose_slip_and_constant_ties(slip: dict, main_of: Dict[int, int], n: int) -> dict:
    """``u = P_slip P_tie ũ``: the slip elimination first, then the tie on the slip-reduced vector.

    The tie is a selection on DOFs the slip leaves alone, so it is restated in the slip-reduced numbering
    and the two prolongations multiply. That needs every tied DOF and every constant to pass through the
    slip untouched: its row of ``P_slip`` is one unit entry, alone in its column. A node on both the slip
    surface and a tied region would have its normal component eliminated twice -- by the slip, in terms of
    its tangential components, and by the tie, to the constant -- so the composition is refused there
    rather than silently picking one.

    The composed ``P`` is weighted (the slip rows), so it takes the general, non-selection reduction path,
    exactly as a slip alone does."""
    import jax.experimental.sparse as jsparse
    import scipy.sparse as sp

    if "slip_runtime" in slip:
        raise NotImplementedError(
            "jno.fem: a tie to a constant together with a slip surface that moves with runtime (trainable) "
            "coordinates is not supported -- the moving slip prolongation is rebuilt per solve, and the tie "
            "would have to be recomposed with it. Keep the slip surface's vertices out of the trainable region."
        )
    if "blocks" in slip:
        Ps_b = slip["P_blockdiag"]
        off_f = np.asarray(slip["off_full"], dtype=np.int64)
        kept_s = np.concatenate([off_f[i] + np.asarray(b["kept"], dtype=np.int64) for i, b in enumerate(slip["blocks"])])
    else:
        Ps_b = slip["P"]
        kept_s = np.asarray(slip["kept_nodes"], dtype=np.int64)
    idx = np.asarray(Ps_b.indices)
    Ps = sp.coo_matrix((np.asarray(Ps_b.data, dtype=float), (idx[:, 0], idx[:, 1])), shape=Ps_b.shape).tocsr()
    Ps.sum_duplicates()
    Ps.eliminate_zeros()  # a structural zero (an axis-aligned wall's off-axis weight) is not a coupling
    n_s = int(Ps.shape[1])
    row_nnz = np.diff(Ps.indptr)
    col_nnz = np.bincount(Ps.indices, minlength=n_s)

    def _col(d: int, what: str) -> int:
        s, e = Ps.indptr[d], Ps.indptr[d + 1]
        j = int(Ps.indices[s]) if e - s == 1 else -1
        if j < 0 or Ps.data[s] != 1.0 or col_nnz[j] != 1:
            raise NotImplementedError(
                f"jno.fem: {what} (DOF {d}) sits on a slip surface `n·u = 0`. A node that is both slipping and "
                "tied to a constant would be eliminated twice, and composing the two constraints on one node is "
                "not implemented. Keep the tied region off the slip surface (or drop the slip on those nodes)."
            )
        return j

    if int(Ps.shape[0]) != n or row_nnz.size != n:
        raise ValueError("jno.fem internal: the slip prolongation does not span the assembled system.")
    main_s = {_col(d, "a DOF tied to a constant"): _col(m, "a constant unknown") for d, m in main_of.items()}
    sec = np.zeros(n_s, dtype=bool)
    sec[list(main_s)] = True
    kept_t = np.flatnonzero(~sec)
    col = -np.ones(n_s, dtype=np.int64)
    col[kept_t] = np.arange(kept_t.size)
    cols = col.copy()
    for d, m in main_s.items():
        cols[d] = col[m]
    Pt = sp.csr_matrix((np.ones(n_s), (np.arange(n_s), cols)), shape=(n_s, int(kept_t.size)))
    Pc = (Ps @ Pt).tocoo()
    P = jsparse.BCOO(
        (jnp.asarray(Pc.data, dtype=jnp.float64), jnp.asarray(np.stack([Pc.row, Pc.col], axis=1), dtype=jnp.int32)),
        shape=(n, int(kept_t.size)),
    )
    return {
        "P": P,
        "P_node": P,
        "kept_nodes": kept_s[kept_t],
        "n_full": n,
        "n_red": int(kept_t.size),
        "vec": 1,
        "is_selection": False,
        "is_bloch": False,
        "coupling": "constant_tie",
        "with_slip": True,
    }


def _check_symmetric_field_scope(domain: Any, constraints: List[Any], periodic_ties: List[Any], is_vpinn: bool) -> None:
    """A ``symmetric=True`` matrix field is wired on the native 2-D/3-D Lagrange assembler only.

    Its storage (``n(n+1)/2`` values per node) is read by that assembler, its Dirichlet path and its block
    layout. The other routes size a field from ``value_shape`` alone and would lay out ``n*n`` values, so they
    are refused here rather than left to fail with a shape error -- or, worse, to succeed on a wrong layout."""
    syms = [
        n
        for c in constraints
        for n in _walk(_bare(c))
        if isinstance(n, (TrialFunction, TestFunction)) and n.__dict__.get("symmetric", False)
    ]
    if not syms:
        return
    where = None
    if getattr(domain, "dimension", None) not in (2, 3):
        where = f"a {getattr(domain, 'dimension', '?')}-D domain"
    elif is_vpinn:
        where = "a VPINN (network trial)"
    elif periodic_ties:
        where = "a form with periodic ties"
    elif _trial_spaces(constraints) - {"Lagrange"}:
        where = "a form mixing in a non-nodal element family"
    elif _couples_complex_tests(constraints):
        where = "a complex form"
    if where is not None:
        raise NotImplementedError(
            f"jno.fem: a symmetric=True matrix field is supported on the native 2-D/3-D Lagrange assembler only, "
            f"not on {where}. Declare the field without symmetric=True (full n x n storage) there."
        )


def _component_key(comp: int, constraint: Any) -> Any:
    """The key a per-component Dirichlet value is stored under: ``"x"/"y"/"z"`` for a vector of up to three
    components (the historical spelling every consumer reads), the flat integer index otherwise -- a matrix
    entry or a vector's fourth component has no axis name, and naming entry ``(0, 1)`` of a matrix "y" would
    mislabel it. Every consumer accepts both (``_normalize_dirichlet_value``)."""
    trials = [n for n in _walk(_bare(constraint)) if isinstance(n, TrialFunction)]
    vs = tuple(getattr(trials[0], "value_shape", ()) or ()) if trials else ()
    return _COMPONENT_NAMES[comp] if len(vs) <= 1 and comp in _COMPONENT_NAMES else int(comp)


def _component_index_of(node: Any) -> Optional[int]:
    """If ``node`` is a single component of the trial (``u[..., i]``), return ``i``.

    Reads the index recorded on the ``getitem`` node (``Placeholder.__getitem__``),
    so a per-component (roller) BC ``u(region)[i] - g`` is recoverable. Returns
    ``None`` for the bare trial (all components).
    """
    if getattr(node, "_name", None) == "getitem" and hasattr(node, "getitem_key"):
        args = getattr(node, "args", None) or []
        if len(args) == 1 and _contains(args[0], TrialFunction):
            ints = [k for k in node.getitem_key if isinstance(k, int)]
            trials = [n for n in _walk(args[0]) if isinstance(n, TrialFunction)]
            vs = tuple(getattr(trials[0], "value_shape", ()) or ()) if trials else ()
            if len(vs) >= 2:
                # A matrix field: one index per axis, flattened row-major -- `S(region)[i, j]` is component
                # `i * m + j` of the node-major layout. A row `S(region)[i]` is not one component.
                if len(ints) != len(vs) or any(isinstance(k, slice) for k in node.getitem_key):
                    raise ValueError(
                        f"jno.fem: a Dirichlet condition on one entry of a field with value_shape={vs} names "
                        f"every index, e.g. `S(region)[0, 1] - g`; got the key {node.getitem_key!r}. Pin the "
                        "whole tensor with `S(region) - G`, or one entry at a time."
                    )
                from .utils.solver.fem_utils import _flat_component_index

                return _flat_component_index(trials[0], ints)
            if len(ints) == 1:
                return ints[0]
    return None


def _essential_spec(bare: Any) -> Tuple[Optional[int], Any]:
    """``(component_index_or_None, value_node)`` for an essential residual.

    Handles ``u(region) - g`` (component ``None`` = all components) and
    ``u(region)[i] - g`` (component ``i``). The unknown side must be the bare
    trial or a single component of it — a nonlinear/scaled form (e.g. ``u**2 - 1``)
    raises rather than being silently read as ``u - 1``.
    """
    op = getattr(bare, "op", None)
    if op == "-" and hasattr(bare, "left") and hasattr(bare, "right"):
        left, right = bare.left, bare.right
        left_has_trial = _contains(left, TrialFunction)
        right_has_trial = _contains(right, TrialFunction)
        if left_has_trial and not right_has_trial:
            trial_side, value_node = left, right
        elif right_has_trial and not left_has_trial:
            trial_side, value_node = right, left
        else:
            trial_side = value_node = None
        if value_node is not None:
            comp = _component_index_of(trial_side)
            if not (isinstance(trial_side, TrialFunction) or comp is not None):
                raise ValueError(
                    "jno.fem: an essential boundary/initial condition must be affine in the unknown — "
                    f"write `u(region) - value` or `u(region)[i] - value`, not a nonlinear/scaled trial "
                    f"expression. Got: {trial_side!r}."
                )
            return comp, value_node
    if isinstance(bare, TrialFunction):
        from .trace import Literal

        return None, Literal(0.0)  # `u(region)` alone is `u(region) - 0.0`: a node, as every other value is
    raise ValueError(
        "jno.fem: could not read an essential condition from the residual. "
        "Write it as `u(region) - value` (e.g. `u(xl, yl) - 0.0`) or `u(xl, yl)[i] - value`."
    )


#: set by the evaluation sites that hand ``_eval_value_node_at`` the MOVED node positions of a moving
#: mesh (coordinate parameters); everywhere else a position-dependent value on a moving mesh is refused
_FOLLOWS_MOVING_MESH = __import__("contextvars").ContextVar("jno_follows_moving_mesh", default=False)


def _follows_moving_mesh():
    """Context: the points handed to ``_eval_value_node_at`` inside are where the mesh is NOW."""
    import contextlib

    @contextlib.contextmanager
    def cm():
        tok = _FOLLOWS_MOVING_MESH.set(True)
        try:
            yield
        finally:
            _FOLLOWS_MOVING_MESH.reset(tok)

    return cm()


def _refuse_stale_position(variables, where="a condition's value"):
    """A position-dependent value on a mesh that coordinate parameters move, evaluated at the reference
    node positions by a path that does not follow the motion, would answer for the old shape -- raise."""
    if _FOLLOWS_MOVING_MESH.get():
        return
    for v in variables:
        if getattr(v, "axis", "spatial") != "spatial":
            continue
        dom = getattr(v, "_domain", None)
        if dom is not None and getattr(dom, "__dict__", {}).get("_trainable_coords"):
            raise NotImplementedError(
                f"jno.fem: {where} depends on position (it reads {getattr(v, 'tag', '?')!r}) on a mesh that "
                "coordinate parameters move (`x.trainable()` or a parametric shape), and this path "
                "evaluates it at the REFERENCE node positions -- it would not follow the design. Supported: "
                "an essential (Dirichlet) value and an initial condition on a P1 field. Write this one "
                "without the coordinates, or build the shape with numbers."
            )


def _eval_value_node_at(
    value_node: Any, points: Any, params: Any = None, t: Any = None, pointwise: bool = False, normals: Any = None
) -> Any:
    """Evaluate a coordinate value expression at ``points`` (1-D result).

    Reuses the existing :class:`~jno.trace_evaluator.TraceEvaluator` (the engine
    behind ``.eval``) — the coordinates are concrete (the mesh is built), so this
    is a single forward pass. No bespoke expression walker is introduced.

    ``params`` (a ``{name: value}`` map of runtime parameters) substitutes the referenced trainable
    parameters into the evaluation, so the result stays **differentiable** in them — the coefficient of a
    parametric natural / surface boundary term (an inverse-design impedance / incident source). When it is
    ``None`` (the default) the parameters keep their stored values (a plain forward pass).

    ``t`` is the time a **temporal** Variable reads (an initial condition passes the start time). A time
    Variable has its own tag, so without ``t`` it would be handed the spatial points and read the x column;
    a value that mentions time with no ``t`` given therefore raises instead.

    ``pointwise=True`` evaluates the expression one point at a time (vmapped), so the result is
    ``(n_points, *value_shape)`` flattened. A batch evaluation hands every coordinate in as an ``(n, 1)``
    column, which broadcasts correctly against a scalar or a vector but not against a matrix: ``g(z) * M``
    with ``M`` 3 x 3 fails for most ``n`` -- and for ``n = 3`` silently returns one 3 x 3 that then reads as
    a constant. A matrix-valued condition therefore needs this.

    ``normals`` ``(n_points, gdim)`` is the outward unit normal at ``points``, read by a boundary-normal
    Variable ``n_<region>`` (``domain.variable(region, normals=True)``) inside the value -- a source
    ``cross(E_inc, n)`` on a face. Without it such a value raises: the normal is not a function of the
    point, and handing it the coordinates (what every other tag reads) gives a silently wrong vector.
    """
    from .trace_evaluator import TraceEvaluator

    variables = [v for v in _walk(value_node) if isinstance(v, Variable)]
    normal_tags = {v.tag for v in variables if _is_normal_variable(v)}
    if normal_tags and normals is None:
        raise ValueError(
            f"jno.fem: a value or source reads the boundary normal ({sorted(normal_tags)}) where only the point "
            "coordinates are known, so it cannot be evaluated. Write the value without the normal (for a flat "
            "face, the constant normal vector), or as a boundary term the face assembly evaluates."
        )
    _refuse_stale_position(variables)
    temporal = {v.tag for v in variables if getattr(v, "axis", None) == "temporal"}
    if temporal and t is None:
        raise ValueError(
            "jno.fem: a condition's value references the time coordinate, but it is evaluated here without a "
            f"time (time tags {sorted(temporal)}). A time-dependent value is supported in a transient Dirichlet "
            "condition and in an initial condition (read at the start time); anywhere else write it without "
            "the time variable."
        )
    tags = {v.tag for v in variables} - temporal - normal_tags
    pts = jnp.atleast_2d(jnp.asarray(points))
    nrm = None if normals is None else jnp.reshape(jnp.asarray(normals), (pts.shape[0], -1))
    # Register every ModelCall (parameter / network) so the evaluator resolves it. With ``params`` (the
    # runtime ``args``), substitute a trainable parameter's value OR a trainable network's live module from
    # it, so the coefficient stays differentiable in the design variable; else use the stored module
    # (a plain forward pass / a frozen net).
    table: dict = {}
    _mcs = [nd for nd in _walk(value_node) if type(nd).__name__ == "ModelCall"]
    if _mcs:
        import equinox as eqx

        from .utils.solver.parametric_helpers import _neural_coefficient_name

        for nd in _mcs:
            m = nd.model
            mod = m.module
            if params:
                if getattr(m, "_is_parameter", False):
                    pn = getattr(m, "_parameter_name", None)
                    if pn is not None and pn in params:  # trainable parameter: substitute its .value
                        mod = eqx.tree_at(lambda mm: mm.value, mod, jnp.asarray(params[pn]))
                elif (nn := _neural_coefficient_name(nd)) in params:  # trainable network: its live module
                    mod = params[nn]
            table[m.layer_id] = mod
    if pointwise:

        def _at(p, nv):
            ctx = {tag: p[None, :] for tag in tags}
            for tag in temporal:
                ctx[tag] = jnp.full((1, 1), t, dtype=pts.dtype)
            for tag in normal_tags:
                ctx[tag] = nv[None, :]
            return jnp.asarray(TraceEvaluator(table).evaluate(value_node, context=ctx))

        vals = jax.vmap(_at)(pts, pts if nrm is None else nrm)
        return jnp.reshape(vals, (-1,))
    context = {tag: pts for tag in tags}
    for tag in normal_tags:
        context[tag] = nrm
    for tag in temporal:
        context[tag] = jnp.full((pts.shape[0], 1), t, dtype=pts.dtype)
    vals = jnp.asarray(TraceEvaluator(table).evaluate(value_node, context=context))
    n = pts.shape[0]
    if n > 1 and vals.ndim >= 2 and vals.shape[0] != n and n in vals.shape[1:]:
        # Flattened, a value with its points on a later axis interleaves wrongly: `jno.np.stack((g0, g1))` is
        # (2, n, 1), read node-major as (n, 2) it pairs g0 of one point with g0 of the next. Refuse it.
        raise ValueError(
            f"jno.fem: a condition value of shape {tuple(vals.shape)} at {n} points has its points on a later axis, "
            "with the components first (as jno.np.stack(...) puts them). Write the vector value as a tuple of "
            "components, `u(xb, yb) - (g0, g1)`, which puts the points first."
        )
    return jnp.reshape(vals, (-1,))


def _is_normal_variable(v: Any) -> bool:
    """Is ``v`` a boundary-normal Variable ``n_<region>`` (``domain.variable(region, normals=True)``)?"""
    tag = getattr(v, "tag", None)
    if not (isinstance(tag, str) and tag.startswith("n_")):
        return False
    dom = getattr(v, "_domain", None)
    names = set(getattr(dom, "_boundary_regions", {}) or {}) | set(getattr(dom, "context", {}) or {})
    return dom is None or tag[2:] in names


def _coord_value_fn(value_node: Any) -> Callable:
    """A ``value(point)`` callable for a coordinate Dirichlet value — the same
    per-point hook ``domain.dirichlet("left", lambda p: p[1])`` uses."""

    def value_fn(p):
        p_arr = jnp.asarray(p)
        out = _eval_value_node_at(value_node, jnp.atleast_2d(p_arr))
        return out[0] if p_arr.ndim == 1 else out

    return value_fn


def _value_from_node(node: Any) -> Any:
    """Constant or ``value(point)`` callable from an essential value node."""
    const = _constant_of(node)
    return const if const is not None else _coord_value_fn(node)


def _node_has_complex_literal(node: Any) -> bool:
    """True if a single trace node carries a complex-valued constant (a user-written ``1j``)."""
    for attr in ("value", "val", "data", "constant"):
        v = getattr(node, attr, None)
        if v is None:
            continue
        try:
            if jnp.iscomplexobj(jnp.asarray(v)):
                return True
        except Exception:  # not array-like; ignore
            continue
    return False


def _bares_have_complex_coeff(bares: Any) -> bool:
    """True if any raw weak-form bare contains a complex literal. The complex constant survives
    lowering unchanged, so walking the raw bares is equivalent to :func:`_is_complex_form` but works
    *before* the lowered ``ir`` is built (used to route the non-nodal path)."""
    return any(_node_has_complex_literal(n) for b in bares for n in _walk(b))


def _is_complex_form(domain: Any, ir: Any) -> bool:
    """True if any lowered term's expression contains a complex constant — the signal to route a
    (steady, linear) weak form through the real-equivalent complex solver instead of the plain real
    assembly. We walk the tree for a complex-valued literal (a user-written ``1j``) rather than
    evaluating, because the lowered coeff embeds the (non-evaluable) trial/test channel."""
    del domain
    return any(_node_has_complex_literal(node) for term in ir.terms for node in _walk(term.coeff))


#: One-pass complex non-nodal assembly (see the gate in `assemble`). Module-level so a composition
#: the gate mis-judges can be steered back to the historic Re/Im two-leg split without an upgrade.
_COMPLEX_SINGLE_ASSEMBLY = True


def _complex_block_bcoo(A_r: Any, A_i: Any, n: int) -> Any:
    """Assemble the real-equivalent block ``[[A_r, -A_i], [A_i, A_r]]`` (shape ``2n x 2n``) as one
    BCOO from the two sparse legs, by placing each sub-block's triplets at its ``n`` offset -- no
    densification. The four sub-blocks occupy disjoint index ranges, so the result has no duplicate
    coordinates. ``A_r`` appears at (0,0) and (n,n); ``A_i`` at (n,0) and, negated, at (0,n).

    The block's canonical (row-major sorted) order is decided host-side and the device work is one
    O(nnz) gather -- emitted with ``indices_sorted``/``unique_indices`` set. A raw concatenation
    instead makes every downstream CSR conversion re-sort the full ``2n`` pattern on device, and for
    the complex TRANSIENT block that cost recurs every step of the march. When both legs are already
    canonical (the planned assemblers' output) the order needs NO sort at all: within any fused row
    every left-half column precedes every right-half column, so the permutation follows from
    per-row entry COUNTS -- ``np.unique`` over the concatenated pattern (the first cut of this) cost
    more transient workspace at the fuse than the emission saved, and pinned a plan-cache entry
    sized by the mesh for a plan that is cheap to recompute. Legs that are concrete but not flagged
    canonical take :func:`compress_plan`; traced leg indices (a jit-captured re-form) keep the plain
    concatenation -- correctness never depends on either plan."""
    from jax.experimental import sparse as jsp

    ir, dr = A_r.indices, A_r.data
    ii, di = A_i.indices, A_i.data
    canonical = all(getattr(L, "unique_indices", False) and getattr(L, "indices_sorted", False) for L in (A_r, A_i))
    try:
        hir, hii = np.asarray(ir), np.asarray(ii)  # raises on a tracer -> the concatenation below
    except Exception:  # noqa: BLE001 -- traced indices: no host plan available
        hir = None
    if hir is not None and canonical:
        # Counting merge, all int32 on the host (the transients here showed up at the fuse
        # checkpoint of a 275k-tet build until they were trimmed): per source piece, `pos` maps its
        # slots to their row-major positions in the fused block -- the top half interleaves
        # (A_r row k | A_i row k at cols+n) per row, the bottom half (A_i row k | A_r row k).
        nr, ni = hir.shape[0], hii.shape[0]
        rows_r, rows_i = hir[:, 0], hii[:, 0]
        cr = np.bincount(rows_r, minlength=n).astype(np.int32)
        ci = np.bincount(rows_i, minlength=n).astype(np.int32)
        rs_r = np.concatenate([[0], np.cumsum(cr, dtype=np.int32)[:-1]])  # row starts within each leg
        rs_i = np.concatenate([[0], np.cumsum(ci, dtype=np.int32)[:-1]])
        half = np.concatenate([[0], np.cumsum(cr + ci, dtype=np.int32)[:-1]])  # fused row starts
        rank_r = np.arange(nr, dtype=np.int32) - rs_r[rows_r]  # in-row rank, preserved from the leg
        rank_i = np.arange(ni, dtype=np.int32) - rs_i[rows_i]
        pos_rt = half[rows_r] + rank_r  # A_r  at (0, 0)
        pos_it = half[rows_i] + cr[rows_i] + rank_i  # -A_i at (0, n)
        pos_ib = nr + ni + half[rows_i] + rank_i  # A_i  at (n, 0)
        pos_rb = nr + ni + half[rows_r] + ci[rows_r] + rank_r  # A_r  at (n, n)
        idx = np.empty((2 * (nr + ni), 2), dtype=np.int32)
        idx[pos_rt] = hir
        idx[pos_it] = hii + np.asarray([0, n], dtype=np.int32)
        idx[pos_ib] = hii + np.asarray([n, 0], dtype=np.int32)
        idx[pos_rb] = hir + np.asarray([n, n], dtype=np.int32)
        try:  # concrete data: place values host-side too -- no concatenated copy, no device gather
            hdr, hdi = np.asarray(dr), np.asarray(di)
            dat = np.empty((2 * (nr + ni),), dtype=np.result_type(hdr, hdi))
            dat[pos_rt] = hdr
            dat[pos_it] = -hdi
            dat[pos_ib] = hdi
            dat[pos_rb] = hdr
            data = jnp.asarray(dat)
        except Exception:  # noqa: BLE001 -- traced data (parametric re-form): one device gather
            perm = np.empty((2 * (nr + ni),), dtype=np.int32)
            perm[np.concatenate([pos_rt, pos_it, pos_ib, pos_rb])] = np.arange(2 * (nr + ni), dtype=np.int32)
            data = jnp.concatenate([dr, -di, di, dr])[jnp.asarray(perm)]
        return jsp.BCOO(
            (data, jnp.asarray(idx)),
            shape=(2 * n, 2 * n),
            indices_sorted=True,
            unique_indices=True,
        )
    if hir is not None:
        from .utils.solver.fem_utils import compress_plan

        cat = np.concatenate(
            [hir, hii + np.asarray([0, n]), hii + np.asarray([n, 0]), hir + np.asarray([n, n])], axis=0
        ).astype(np.int32)
        try:
            plan = compress_plan(cat)
        except Exception:  # noqa: BLE001 -- no host plan available
            plan = None
        if plan is not None:
            uidx, inverse, nse = plan
            data = jax.ops.segment_sum(jnp.concatenate([dr, -di, di, dr]), inverse, num_segments=nse)
            return jsp.BCOO((data, uidx), shape=(2 * n, 2 * n), indices_sorted=True, unique_indices=True)
    off = jnp.asarray([n, n], dtype=ir.dtype)
    col = jnp.asarray([0, n], dtype=ir.dtype)
    row = jnp.asarray([n, 0], dtype=ir.dtype)
    indices = jnp.concatenate([ir, ii + col, ii + row, ir + off], axis=0)  # (0,0),(0,n),(n,0),(n,n)
    return jsp.BCOO((jnp.concatenate([dr, -di, di, dr]), indices), shape=(2 * n, 2 * n))


def _to_bcoo(A: Any) -> Any:
    """Coerce ``A`` to a BCOO (identity if already sparse) — the native assembler returns BCOO, so this is
    a defensive no-op that also lets a dense operator flow into the sparse block composers below."""
    from jax.experimental import sparse as jsp

    return A if hasattr(A, "indices") else jsp.BCOO.fromdense(jnp.asarray(A))


def _bcoo_empty(m: int, n: int, dtype: Any) -> Any:
    """An all-zero ``(m, n)`` BCOO (no stored entries) — vacuously canonical, and flagged so, which
    lets :func:`_complex_block_bcoo` take its no-sort merge when one leg is this."""
    from jax.experimental import sparse as jsp

    return jsp.BCOO(
        (jnp.zeros((0,), dtype), jnp.zeros((0, 2), jnp.int32)),
        shape=(m, n),
        indices_sorted=True,
        unique_indices=True,
    )


def _bcoo_block(subblocks: Any, shape: Any, dtype: Any) -> Any:
    """Assemble a block matrix of ``shape`` from ``(sub, row_off, col_off, scale)`` entries — each ``sub`` a
    BCOO placed (and scaled) at its ``(row_off, col_off)`` offset. Composes in ``O(Σ nnz)`` without ever
    forming a dense intermediate (BCOO sums any coincident coordinates on matvec / todense); a ``None`` sub
    is the zero block. This is the sparse analogue of ``jnp.block`` for the augmented / saddle systems."""
    from jax.experimental import sparse as jsp

    idx, dat = [], []
    for sub, roff, coff, scale in subblocks:
        if sub is None:
            continue
        idx.append(sub.indices + jnp.asarray([roff, coff], dtype=sub.indices.dtype))
        dat.append(scale * sub.data if scale != 1.0 else sub.data)
    if not idx:
        return jsp.BCOO((jnp.zeros((0,), dtype), jnp.zeros((0, 2), jnp.int32)), shape=shape)
    return jsp.BCOO((jnp.concatenate(dat), jnp.concatenate(idx)), shape=shape)


def _complex_operator(A_r: Any, A_i: Any) -> Any:
    """Fuse the real/imag legs into one complex operator ``A_r + i·A_i`` — as a **complex BCOO** when
    the legs are sparse (so an iterative complex solve never densifies), else a dense complex array.
    This is the operator a slot-composed complex solver (``linear=gmres, precond=ams``) runs on.

    The union pattern is decided host-side (:func:`compress_plan`) and applied as an O(nnz)
    ``segment_sum``: ``sum_duplicates`` is an in-trace device argsort over the CONCATENATED legs,
    whose workspace is the same spike the planned assembly path exists to avoid — paid here at the
    exact moment a complex-native preconditioner build has both legs and the union live. Traced
    indices fall back to the sorting path; correctness never depends on the plan."""
    if hasattr(A_r, "indices") and hasattr(A_i, "indices"):
        from jax.experimental import sparse as jsp

        indices = jnp.concatenate([A_r.indices, A_i.indices], axis=0)
        data = jnp.concatenate([A_r.data + 0j, 1j * A_i.data])  # +0j promotes to the complex dtype
        try:
            from .utils.solver.fem_utils import compress_plan

            plan = compress_plan(indices)
        except Exception:  # noqa: BLE001 -- traced indices: no host plan available
            plan = None
        if plan is not None:
            idx, inverse, nse = plan
            data = jax.ops.segment_sum(data, inverse, num_segments=nse)
            return jsp.BCOO((data, idx), shape=A_r.shape, indices_sorted=True, unique_indices=True)
        # traced indices (a parametric solve under jit): `sum_duplicates` would need a static nse, and the
        # duplicates are harmless -- a BCOO matvec and every direct backend's COO -> CSR sum them
        return jsp.BCOO((data, indices), shape=A_r.shape)
    Ar = A_r.todense() if hasattr(A_r, "todense") else A_r
    Ai = A_i.todense() if hasattr(A_i, "todense") else A_i
    return jnp.asarray(Ar) + 1j * jnp.asarray(Ai)


def _solve_complex_block(
    ops: Any,
    periodic: Optional[dict] = None,
    complex_solve: Optional[Callable] = None,
) -> Any:
    """Solve a complex linear FEM system on its COMPLEX operator ``A_c = A_r + i·A_i`` — the
    **complex-native** path.

    Every ordinary complex solve runs on the fused real-equivalent ``2n`` block (see
    :func:`_fuse_complex_steady`); the one consumer that genuinely wants ``A_c`` itself is a
    complex-native preconditioner (``precond=`` with ``complex_native=True``, i.e. AMS), whose
    multigrid coarsens the complex-symmetric operator but diverges on the skew-dominated ``2n``
    block. ``ops = (op_r, op_i)`` are the retained Re/Im legs (each a raw ``(A, b)`` or a parametric
    :class:`FemLinearSystem`); a parametric leg makes this return a differentiable
    :class:`FunctionCall` node that re-forms and re-solves per call.

    A periodic tie reduces the legs BEFORE the complex operator is formed, with the Hermitian
    ``P^H · P`` — identical to ``Pᵀ · P`` for a real ``P``, and the reduction the quasi-periodic
    space requires for a Bloch (complex) ``P``. The reduced complex solution is prolonged back with
    the same ``P``: directly when ``P`` is complex, per real/imag half when ``P`` is real (a direct
    prolong would cast to ``P``'s real dtype and silently drop the imaginary part)."""
    from .trace import FemLinearSystem, FunctionCall
    from .utils.solver.fem_utils import prolong_periodic, reduce_matrix_periodic, reduce_vector_periodic

    if complex_solve is None:
        raise ValueError(
            "jno.fem internal: _solve_complex_block is the complex-native (AMS) path and requires "
            "complex_solve; every other complex solve runs on the fused real-equivalent block."
        )

    def _ab(op, args):
        A, b = op.evaluate(args) if isinstance(op, FemLinearSystem) else op
        b = jnp.asarray(b).reshape(-1)
        if periodic is not None:
            A = reduce_matrix_periodic(periodic, A, conj=True)  # P^H A P (= P^T A P for a real P)
            b = reduce_vector_periodic(periodic, b, conj=True)
        return A, b  # keep A sparse (BCOO) -- do NOT densify

    def _block_solve(args):
        (A_r, b_r), (A_i, b_i) = _ab(ops[0], args), _ab(ops[1], args)
        # For a Bloch tie the Hermitian-reduced legs are each already complex; A_r + i·A_i is still the
        # reduced complex operator (P^H A_r P + i·P^H A_i P), so the same fuse serves both cases.
        A_c = _complex_operator(A_r, A_i)
        b_c = b_r + 1j * b_i
        if periodic is not None:
            # the reduction summed a prescribed tie target's row into its partners: put it back, as every
            # reduced-space solve does (the values are real: Re g, as on the fused path's first leg)
            from .utils.solver.fem_utils import impose_reduced_dirichlet

            A_c, b_c = impose_reduced_dirichlet(periodic, A_c, b_c)
        u = complex_solve(A_c, b_c)
        if periodic is None:
            return u
        if periodic.get("is_bloch"):
            return prolong_periodic(periodic, u)  # complex P prolongs the complex solution directly
        return prolong_periodic(periodic, jnp.real(u)) + 1j * prolong_periodic(periodic, jnp.imag(u))

    # Forward (non-parametric): solve eagerly. Inverse: one or both legs are a parametric FemLinearSystem
    # -> return a trace node over the union of their runtime parameters so ∂u/∂θ flows through crux.
    rpe: dict = {}
    for op in ops:
        if isinstance(op, FemLinearSystem):
            rpe.update(op.runtime_parameter_exprs)
    if not rpe:
        return _block_solve(None)
    names = list(rpe)
    return FunctionCall(
        lambda *vals: _block_solve(dict(zip(names, vals))), [rpe[n] for n in names], name="fem_complex_solve"
    )


def _is_temporal_value_node(node: Any) -> bool:
    """True if an essential value carries a temporal Variable (time-varying ``g(x,t)``)."""
    return any(isinstance(v, Variable) and getattr(v, "axis", None) == "temporal" for v in _walk(node))


def _eval_value_node_at_time(value_node: Any, points: Any, t: Any, params: Any = None) -> Any:
    """Evaluate a time-dependent coordinate value ``g(x, t)`` at ``points`` and time ``t``.

    The **temporal** Variable carries its own tag (``'__time__'``, separate from the spatial coordinate
    tag), so its context entry is a ``(n, 1)`` array filled with ``t`` while each spatial tag maps to the
    points. (Mapping every tag to the points makes the time variable read a spatial column.)

    ``params`` (the runtime ``args``) substitutes the value's trainable parameters -- ``u(wall) -
    a*sin(t)`` with ``a = jno.np.parameter(...)`` -- so the held value, and every step built on it, stays
    differentiable in them. ``None`` keeps their stored values. This is :func:`_eval_value_node_at` with a
    time; one evaluator, so the two cannot drift."""
    return _eval_value_node_at(value_node, points, params=params, t=t)


def _dirichlet_spec(bare: Any) -> Tuple[Optional[int], Any, Any]:
    """``(component_index_or_None, value, value_node)`` for an essential Dirichlet residual.

    ``component`` is ``None`` for an all-component clamp (``u(region) - g``) or an integer
    for a per-component / roller BC. ``value`` is a constant or ``value(point)`` callable;
    ``value_node`` is the raw expression (kept so the transient route can detect/evaluate a
    time-varying ``g(x,t)``)."""
    comp, value_node = _essential_spec(bare)
    if _is_bare_neural_value_node(value_node):
        # A trainable BC profile ``u(region) - net(x)``: keep the net node raw and leave ``value`` as a
        # sentinel -- the native parametric path evaluates ``net(boundary_coords)`` from the runtime args
        # each solve (``_value_from_node`` would build a stored-weights closure, non-differentiable).
        return comp, None, value_node
    return comp, _value_from_node(value_node), value_node


def _is_bare_neural_value_node(value_node: Any) -> bool:
    """True if a Dirichlet value node is a *bare* neural coefficient ``net(x)`` (a trainable BC profile).

    Only a bare network call is supported as a trainable Dirichlet value; a compound expression such as
    ``1 + net(x)`` is rejected up front (it would need a general args-aware value evaluator)."""
    from .utils.solver.parametric_helpers import _is_neural_coefficient

    return _is_neural_coefficient(_bare(value_node)) if value_node is not None else False


def _normal_flux_spec(constraint: Any, domain: Any) -> Optional[Tuple[Any, str, Any]]:
    """Recognise an essential **normal-flux** BC ``u·n - g`` (H(div) RT) -> ``(field_key, region,
    value_node)``; ``None`` otherwise.

    The trial side is affine in ``u`` and references a boundary outward-normal Variable (tag
    ``n_<region>``, from ``domain.variable(region, normals=True)``); there is no test function (it is
    essential, not a weak Neumann term). The physical normal is recomputed per boundary edge at
    assembly, so only the region and the prescribed value ``g`` (``value_node``) are carried. Separated
    out before classification (like periodic ties) so it never reaches the Cartesian Dirichlet parser."""
    bare = _bare(constraint)
    if getattr(bare, "op", None) != "-" or _contains(bare, TestFunction):
        return None
    left, right = getattr(bare, "left", None), getattr(bare, "right", None)
    if left is None or right is None:
        return None
    left_trial, right_trial = _contains(left, TrialFunction), _contains(right, TrialFunction)
    if left_trial == right_trial:  # need exactly one side with the trial (the u·n expression)
        return None
    trial_side, value_node = (left, right) if left_trial else (right, left)
    normals = [
        n
        for n in _walk(trial_side)
        if isinstance(n, Variable) and isinstance(getattr(n, "tag", None), str) and n.tag.startswith("n_")
    ]
    if not normals:
        return None
    return _field_key_of(constraint), normals[0].tag[2:], value_node


def _tangential_bc_spec(constraint: Any, domain: Any) -> Optional[Tuple[Any, str, Any]]:
    """Recognise a homogeneous **PEC** tangential BC ``n × u = 0`` (H(curl) N1E, 3-D) -> ``(field_key,
    region, 0.0)``; ``None`` otherwise.

    The constraint is the cross product of the N1E trial with the region's boundary normal
    (``u.vector.cross(nvec)``, ``nvec`` built from ``domain.variable(region, normals=True)`` — tag
    ``n_<region>``), with no test function. Only the **homogeneous** perfect-electric-conductor case
    (tangential trace zero) is wired; an inhomogeneous ``n × u = g`` (nonzero rhs) is not (returns ``None``,
    so it falls through rather than silently zeroing). Peeled before classification like the RT normal-flux
    BC; routed into ``flux_bcs`` where the N1E-3D branch pins every boundary-face edge DOF in the region."""
    bare = _bare(constraint)
    if getattr(bare, "op", None) == "-":  # `cross(...) - rhs`: PEC only, so require rhs == 0
        left, right = getattr(bare, "left", None), getattr(bare, "right", None)
        if _constant_of(right) == 0.0:
            bare = _bare(left)
        elif _constant_of(left) == 0.0:
            bare = _bare(right)
        else:
            return None  # inhomogeneous n×u=g not wired
    if not (isinstance(bare, FunctionCall) and getattr(bare, "_name", None) == "cross"):
        return None
    if _contains(bare, TestFunction) or not _contains(bare, TrialFunction):
        return None
    normals = [
        n
        for n in _walk(bare)
        if isinstance(n, Variable) and isinstance(getattr(n, "tag", None), str) and n.tag.startswith("n_")
    ]
    if not normals:
        return None
    return _field_key_of(constraint), normals[0].tag[2:], 0.0


def _rotation_bc_spec(constraint: Any, domain: Any) -> Optional[Tuple[Any, str, Any]]:
    """Recognise an essential **rotation** BC ``u.dn(region) - h`` (``∂u/∂n = h`` on a C¹/Morley plate field)
    -> ``(field_key, region, value_node)``; ``None`` otherwise.

    The trial side is a :class:`~jno.trace.NormalDerivative` marker and there is no test function (it is
    essential, not a natural moment term). Peeled before classification (like the RT normal-flux BC): the
    physical outward normal is recomputed per boundary edge at assembly, so only the region and the
    prescribed value ``h`` are carried."""
    bare = _bare(constraint)
    if getattr(bare, "op", None) != "-" or _contains(bare, TestFunction):
        return None
    left, right = getattr(bare, "left", None), getattr(bare, "right", None)
    if left is None or right is None:
        return None
    left_nd, right_nd = isinstance(left, NormalDerivative), isinstance(right, NormalDerivative)
    if left_nd == right_nd:  # exactly one side is the ∂u/∂n marker
        return None
    value_node = right if left_nd else left
    if _contains(value_node, TrialFunction):  # the prescribed value must not contain the unknown
        return None
    support, region = _region_and_support(constraint, domain)
    if support != "boundary":
        return None
    return _field_key_of(constraint), region, value_node


# ---------------------------------------------------------------------------
# the FEM container
# ---------------------------------------------------------------------------
class FEM:
    """Assembled FEM artefacts produced by :func:`fem` (no solve yet).

    Attributes:
        domain, mesh, problem: the owning jNO domain, its meshio mesh, and the assembled problem object.
        dofs: total number of degrees of freedom.
        classification: human-readable summary of how each residual was bucketed.

    Args:
        domain: the domain the problem lives on.
        op: the assembled operator (linear system, residual operator or time block).
        classification: how each residual was bucketed.
        mode: the route fixed at build: ``"linear"``, ``"nonlinear"``, ``"transient"`` or ``"complex"``.
        offsets: start offset of each field block in the DOF vector (multi-field problems).
    """

    def __init__(self, domain: Any, op: Any, classification: List[str], *, mode: str, offsets: Any = None):
        # mode: "linear" | "nonlinear" | "transient"
        self.domain = domain
        self._op = op
        self._mode = mode
        self.classification = classification
        # A problem heated by a jno.peec network's `em.loss` is coupled to it: the network learns which
        # problem its loss heats, so `em.solve()` and `self.solve()` converge the pair, once, together.
        from .utils.solver.electrothermal import peec_source_of

        _em = peec_source_of(self)
        if _em is not None:
            _em._heat = self
        if hasattr(domain, "_register_solver"):
            domain._register_solver(self)  # a `domain.rebuild` rebuilds this problem with the domain
        self.mesh = getattr(domain, "mesh", None)
        self.problem = getattr(domain, "_fem_problem", None)
        self._periodic = None  # periodic-tie reduction (prolongation P), attached by fem()
        self._mean_gauges = ()  # zero-mean gauges (`p.pin(mean=True)`), resolved by fem() at build
        self._saddle_blocks = ()  # field blocks with no diagonal entry, detected by fem() at build
        self._saddle_block_indices = ()  # the same blocks by position in `blocks`
        self._complex_n = None  # half-size n when _op is a fused complex real-equivalent 2n system
        # The unfused (re, im) legs. KNOWN CONSUMERS — check all of them before changing this or the
        # fused layout, since a stale reader does not crash (see the `operator` docstring: the fused
        # value is also a 2-tuple, so it keeps unpacking and silently means something else):
        #   * jno.precond            — `_complex_operator(A_r, A_i)` for the complex-native AMS route
        #   * jno.rcwa `_source_kin` — reads the incident load off the imaginary leg
        #   * FEM.solve              — the complex-native precond branch
        #   * tests/test_fem_nedelec_{complex,anisotropic,impedance,incident}.py,
        #     tests/test_fem_nonnodal_sparse_assembly.py — assert on the legs directly
        self._complex_legs = None
        self._periodic_2n = None  # blkdiag(P, P): the periodic reduction of that 2n system
        #: relative residual of the full system after the most recent ``solve(basis=...)`` — ``None``
        #: for a full solve, or when the reduced one was traced/parametric (nothing concrete to measure).
        self.basis_residual = None
        self._offsets = offsets  # per-field block offsets for the native non-nodal path (else problem.offset)
        self._term_source = None  # (domain, volume_terms); attached by fem() for the provisional term_kinds accessor
        self._constraints = None  # original constraint list; attached by fem() for the adaptive driver
        self._fem_kwargs = {}  # original fem() build options; attached by fem() for the adaptive driver
        self._geometry = []  # `coord.d(t) - v` mesh-motion terms; attached by fem()
        self._mesh_velocity = None  # the MeshVelocityField `coord.d(t)` in a weak form became; attached by fem()

        self._A = self._b = None
        if mode == "linear":
            # the assembler returns either a raw (A, b) tuple (non-parametric)
            # or a FemLinearSystem (runtime-parametric).
            if isinstance(op, FemLinearSystem):
                self._A, self._b = op.A, op.b
            else:
                self._A, self._b = op[0], op[1]

    @property
    def is_transient(self) -> bool:
        """Whether the problem marches in time (a ``u.t`` / ``u.tt`` term was found)."""
        return self._mode == "transient"

    @property
    def mode(self) -> str:
        """The route fixed at build: ``"linear"``, ``"nonlinear"``, ``"transient"`` or ``"complex"``.

        Public because it is the first question anyone asks of a built form, and because every
        ``solve()`` behaviour follows from it -- reading it off ``_mode`` meant reaching for a
        private attribute to learn the single most load-bearing fact about your own problem."""
        return self._mode

    @property
    def is_linear(self) -> bool:
        """Whether the form is linear in the unknowns (for a transient problem: its spatial operator)."""
        if self._mode == "transient":
            return bool(self._op.is_linear())
        return self._mode == "linear"

    @property
    def is_complex(self) -> bool:
        """A complex-valued problem (steady or transient), solved via the real-equivalent block.

        Both steady and transient complex problems — Bloch included — are fused into one real 2n
        system at assembly, so they are ordinary ``"linear"`` / ``"transient"`` modes: a steady one
        announces itself through ``_complex_n`` (the half size), a transient one through its block's
        ``metadata["complex"]``. ``"complex"`` survives only as the internal pre-fusion tag the
        assembly hands to :func:`_fuse_complex_steady`; no finalized ``FEM`` carries it."""
        if self._mode == "complex" or self._complex_n is not None:
            return True
        return bool((getattr(self._op, "metadata", None) or {}).get("complex"))

    @property
    def operator(self) -> Any:
        """The raw assembled block — ``(A, b)`` / ``FemLinearSystem`` /
        ``FemResidualOperator`` (steady) or ``SemidiscreteTimeBlock`` (transient).

        **A COMPLEX problem returns the fused real ``2n`` block**, i.e. an ordinary ``(A, b)`` over
        ``x = [x_r; x_i]`` — NOT the ``(re, im)`` leg pair it used to. Read the unfused legs off
        :attr:`_complex_legs` instead.

        Beware when migrating code: the fused value is *also* a 2-tuple, so ``op_r, op_i =
        fem.operator`` keeps unpacking cleanly and silently binds ``op_i`` to the LOAD VECTOR. It
        does not raise; it just means something else. That is what broke ``jno.rcwa`` and made a
        test report a missing imaginary part that was there all along."""
        self._refresh_attachments()
        return self._op

    @property
    def term_kinds(self):
        """PROVISIONAL — structural classification of each additively-split volume (PDE) term.

        Returns ``list[TermKind]`` (see :mod:`jno.utils.solver.term_kind`) labelling each term
        local/global (``is_local``), its temporal order, trial/test spatial-gradient channel, and
        linearity — the basis for operator-splitting routing. ``None`` on assembly paths that do
        not expose their source terms. API may change once the routing pass lands.
        """
        if self._term_source is None:
            return None
        from .utils.solver.term_kind import classify_term
        from .utils.solver.weak_form import _split_additive_terms

        domain, vterms = self._term_source
        return [classify_term(domain, sub) for vt in vterms for _sign, sub in _split_additive_terms(domain, vt)]

    @property
    def offsets(self) -> Any:
        """Per-field block offsets into the flat solution: ``sol[offsets[i]:offsets[i+1]]`` is field ``i``.

        Set for the native non-nodal (RT/P0) path; falls back to the ``problem.offset`` for the
        Lagrange multi-field path (``None`` for a single field with no block structure)."""
        if self._offsets is not None:
            return list(self._offsets)
        return getattr(self.problem, "offset", None)

    @property
    def blocks(self):
        """Per-field DOF ``slice``s into the flat solution (``None`` without block structure).

        The structural handle block preconditioners build on: ``jno.precond.block_diag`` /
        ``triangular`` resolve their field arguments to these slices (see ``docs/methods/solvers/preconditioners.md``).
        These always slice the FULL solution. When a periodic tie, slip ``n·u = 0`` or hanging-node
        constraint makes the solve run on the reduced ``P^T A P``, a preconditioner is handed the
        per-field slices of that reduced system instead (``PrecondContext.blocks``)."""
        off = self.offsets
        if off is None:
            return None
        return [slice(int(off[i]), int(off[i + 1])) for i in range(len(off) - 1)]

    @property
    def stats(self) -> "dict | None":
        """What the last :meth:`solve` did — observability without changing the solve's return.

        ``None`` before any solve. Afterwards a dict with ``mode``, ``dofs``, ``wall_s`` (dispatch
        time of the solve call — JAX is async; block on the result for compute time), the ``linear``
        and ``precond`` slot reprs, ``nonlinear`` (driver name, final residual norm against its
        bound, step count — every driver reports it: ``newton_direct`` from its forward loop, ``newton_krylov`` and
        ``staggered`` as an auxiliary output of their ``custom_root``), and ``amgx_cache`` (AmgX solver-cache occupancy)
        when jaxamg served the solve. Populated on eager paths; a solve wrapped whole in
        ``jit``/``vmap``/``grad`` records the slots but no residuals — the same concrete-only
        self-disabling as the convergence guards.

        ``march`` is the per-step record of a march, or ``None``: ``what``, ``coord``, ``steps``,
        ``grid`` (the coordinate at each step), ``residual`` / ``bound`` (each step's final residual
        norm and the tolerance it was judged against — ``None`` for a march that does not judge its
        steps, e.g. a linear transient) and ``step_s`` (per-step wall time — ``None`` for a march that
        is one compiled ``lax.scan``, where a step is not a host-visible event and only the mean
        ``wall_s / steps`` is honest). A transient solve returns a deferred node, so its record says
        ``deferred=True`` until the node is evaluated eagerly (``.fn()``), which fills in the
        evaluation's ``wall_s`` and ``evaluation`` count. ``solve_index`` counts solves on this form:
        the first includes tracing and compilation. ``error`` is set when the solve raised; the rest
        of the record then describes that failed solve, not an earlier one.
        """
        st = getattr(self, "_stats", None)
        ev = getattr(getattr(self, "_op", None), "_last_evaluation", None)
        if st is not None and ev and ev.get("at", -1.0) >= getattr(self, "_stats_at", 0.0):
            march = {k: v for k, v in (st.get("march") or {}).items() if k != "note"}  # "runs later": it ran
            march.update({k: v for k, v in ev.items() if k != "at" and v is not None})
            march["deferred"] = False
            st = {**st, "march": march}
        return st

    def _deferred_march_record(self):
        """What a transient march WILL do, known when ``solve()`` returns its deferred node.

        The march itself runs later, when the node is evaluated, so all that is honest here is the
        grid: steps, ``dt``, the window. :meth:`SemidiscreteTimeBlock.solve` adds the evaluation's time
        (and a nonlinear march's per-step residuals) when it is evaluated eagerly.
        """
        if not self.is_transient:
            return None
        try:
            from .utils.solver.backend_blocks import _block_time_grid

            grid = np.asarray(_block_time_grid(self._time_block()), dtype=float)
            return {
                "what": "transient march",
                "coord": "t",
                "steps": int(grid.size - 1),
                "grid": None,
                "dt": float(self.dt),
                "window": (float(self.t0), float(self.t1)),
                "deferred": True,
                "note": "the march runs when the returned node is evaluated (.fn() or jno.core)",
            }
        except Exception:  # noqa: BLE001 -- observability must never fail a solve
            return None

    def block_index(self, field) -> int:
        """Resolve a trial symbol (or plain index) to its position in :attr:`blocks` /
        :attr:`offsets` — the field order is first appearance in the ``jno.fem`` constraints."""
        if isinstance(field, int):
            return field
        field = _lower_unknowns(field)  # a `domain.unknown()` field resolves through its trial symbol
        # the native assembler records the keys in assembly (= offsets) order — snapshotted onto
        # this FEM at finalize time (the domain attribute is overwritten by any later assembly on
        # the same domain, e.g. an auxiliary jno.precond.form); the constraint-walk order is only
        # a fallback for paths that don't set it
        keys = getattr(self, "_block_field_keys", None) or getattr(self, "_trial_field_keys", None)
        fk = getattr(field, "field_key", None)
        if keys is None or fk is None:
            raise TypeError(
                "FEM.block_index: cannot resolve this object to a field block — pass the trial "
                "field from d.unknown() (or the integer block index)."
            )
        if fk not in keys:
            raise KeyError(f"FEM.block_index: trial field {getattr(field, 'name', fk)!r} is not part of this system.")
        return keys.index(fk)

    def _warn_if_saddle_solved_by_the_default(self, solve_fn, linear, precond, nonlinear=None):
        """Say so when the matrix-free default is about to be pointed at a saddle system.

        The default is Jacobi-preconditioned BiCGStab, and a saddle block has a ZERO diagonal -- the
        preconditioner is the identity exactly where the system is hardest, so the iteration stalls
        or stops early. It does not always fail loudly: the convergence guard accepts any relative
        residual under 1e-4, which on a Taylor-Hood system can still be a pressure with no correct
        digits, and the guard steps aside entirely under jit/vmap/grad.

        Warn rather than refuse, on purpose: a 2-D saddle of moderate size does solve acceptably this
        way, and refusing would break working code. Only when no solver was chosen -- passing
        `linear=` or `precond=` means the choice was made deliberately and needs no advice, and a
        sparse-direct Newton (`nonlinear=jno.solve.newton(direct=True)`) factorizes its tangent.
        """
        blocks = getattr(self, "_saddle_blocks", ())
        if not blocks or solve_fn is not None or linear is not None or precond is not None:
            return
        if getattr(nonlinear, "direct", None) is True:
            return
        if getattr(self, "_saddle_warned", False):
            return
        self._saddle_warned = True
        which = ", ".join(str(b) for b in blocks)
        warnings.warn(
            f"jno.fem: {which} has no diagonal block, so this is a saddle-point system, and "
            "fem.solve() is about to use its matrix-free default (Jacobi-preconditioned BiCGStab). "
            "A diagonal preconditioner cannot help where the diagonal is zero: the solve may return "
            "a field whose pressure has no correct digits while reporting success, and the residual "
            "guard it would trip is skipped under jit/vmap/grad. Pass a solver that suits the "
            "structure -- linear=jno.solve.lu() for a direct factorization, or "
            "precond=jno.precond.triangular((u, jno.precond.amg()), (p, jno.precond.form([...]))) "
            "for a block/Schur preconditioner that scales.",
            stacklevel=3,
        )

    def _gauge_project(self, u):
        """Apply any zero-mean gauge (``p.pin(mean=True)``) to a solved field.

        One expression serves every solve path because it needs no indexing and no reassembly: the
        correction is ``mask * (L . u) / sum(L)``, with ``mask`` selecting the gauged field's block
        and ``L_i = int phi_i dx`` that field's load of 1. ``inner(..., keepdims=True)`` contracts
        the DOF axis and keeps it, so a steady vector ``(n_dofs,)`` and a transient trajectory
        ``(n_steps, n_dofs)`` broadcast identically -- and since the operands are ordinary
        trace/array values, the same line applies to a concrete solution and to a lazy solve node,
        under ``jit`` / ``vmap`` / ``grad`` included.

        The mask is exactly zero outside the gauged block, so no other field can move: this shifts
        the pressure, never the velocity.
        """
        ops = getattr(self, "_mean_gauges", ())
        if not ops:
            return u
        # `jno.np.inner` builds a TRACE node even when handed concrete arrays, so it is right for a
        # lazy solve node and wrong for a solved array -- it would turn a returned field back into an
        # unevaluated graph. Same contraction either way, spelled for the value at hand.
        if isinstance(u, Placeholder):
            from .jnp_ops import inner as _inner

            def _weighted(load, w):
                return _inner(load, w, n_contract=1, keepdims=True)
        else:

            def _weighted(load, w):
                return jnp.sum(jnp.asarray(load) * jnp.asarray(w), axis=-1, keepdims=True)

        for mask, load, total in ops:
            u = u - mask * (_weighted(load, u) / total)
        return u

    def _rebuild(self):
        """Assemble this problem again from its term list, in place, on a domain that has just been
        rebuilt (`domain.rebuild`): every trace node holding this object then solves the new one."""
        if self._constraints is None:
            return  # an internal sub-problem; the problem that owns it is rebuilt instead
        import jno

        cur = jno.fem(self._constraints, **self._fem_kwargs)
        self.__dict__.update(cur.__dict__)
        from .utils.solver.electrothermal import peec_source_of

        em = peec_source_of(self)
        if em is not None:
            if em.__dict__.get("_heat") is cur:
                em._heat = self  # the rebuild's throw-away object registered itself as the heated problem
            et = em.__dict__.get("_coupling")
            if et is not None:
                et._result = None

    # docstring-from: jno._fem.FEM._solve_inner
    def solve(
        self,
        solve_fn=None,
        *,
        adapt=None,
        checkpoint=None,
        contact=None,
        continuation=None,
        x0=None,
        nonlinear=None,
        linear=None,
        precond=None,
        time=None,
        tau=None,
        basis=None,
        shard=None,
        profile=False,
        span=None,
        **kwargs,
    ) -> Any:
        """Differentiable forward solve as a trace node — the inverse-problem entry.

        On a transient problem ``x0=`` is the state the march starts from, in place of the initial
        conditions (a frame of an earlier trajectory), and ``span=(t0, t1)`` marches only that window of
        ``domain.time`` (a whole number of its steps; a window after the start needs ``x0=``). The trajectory
        then holds the frames of the window's grid, both ends included, so two windows, the second from the
        first's last frame, are one march.

        Pass ``adapt=jno.solve.remesh(...)`` to run the **adaptive** loop
        (``solve -> estimate -> mark -> refine``): the domain is remeshed in place to
        equidistribute a Zienkiewicz–Zhu error estimate, and this returns the solution
        on the final adapted mesh. After it returns, this ``FEM`` and its ``domain`` refer
        to that final mesh, and ``fem.adapt_history`` records the per-round trace. The
        refinement step is non-differentiable (discrete remeshing); gradients are exact on
        the frozen final mesh, so a differentiable inverse problem is run *after* adapting.
        See :func:`jno.solve.remesh` for h-adaptivity and :func:`jno.solve.relocate` for the
        fixed-connectivity (r-adaptive) alternative, whose vertex map is differentiable in the monitor
        and needs no cross-mesh transfer.

        A **moving mesh** is not a solve argument: put a geometry term ``coord.d(t) - velocity`` in the
        ``jno.fem([...])`` list and the mesh moves as it says. Returns an ``AdaptiveTrajectory`` (each
        frame on its own moved mesh). See :func:`jno.trace.mesh_velocity` for what makes a term a geometry
        term and :func:`jno.utils.solver.fem_adapt.run_mesh_motion` for the method and its scope
        (operator-split ALE; nodal-Lagrange fields, real). A weak form may read the mesh velocity
        ``xi.d(ti)`` (the nodal values then ride with the mesh), and
        ``adapt=jno.solve.remesh(criterion=<mesh-geometry condition>)`` rebuilds a mesh that degrades.

        Delegates to :meth:`FemLinearSystem.solve` (steady linear),
        :meth:`FemResidualOperator.solve` (steady nonlinear), or
        :meth:`SemidiscreteTimeBlock.solve` (transient). The result is a jNO field: compare it
        to data and train any ``jno.np.parameter`` in the weak form through
        ``crux.solve``::

            alpha = jno.np.parameter((1,), name="alpha")
            fem = jno.fem([alpha * (ui.x * vi.x + ui.y * vi.y) - f * vi, u(xb, yb) - 0.0])
            crux = jno.core([(fem.solve() - u_obs).mse])   # domain inferred from the solve node
            crux.solve(n)                      # recovers alpha

        ``solve_fn`` is **your** solver (jNO writes none):

        * steady linear: ``(A, b) -> u``. The **default** is a matrix-free **Jacobi-preconditioned**
          BiCGStab on the BCOO operator — never forms the ``N x N`` matrix (memory ``O(nnz)``),
          GPU-safe, handles general (non-symmetric) systems, ``jit`` + grad; it raises on
          non-convergence. For the indefinite saddle-point systems where Jacobi does not help, pass a
          **direct** ``solve_fn`` — ``jno.utils.solver.linear.sparse_lu_solve`` (JAX ``spsolve``, no
          dependency, robust on CPU), or bring your own. It receives the operator **exactly as
          assembled** — the BCOO, never a densified copy — so a sparse solver of your choosing
          (scipy SuperLU, PETSc, anything taking triplets) can be dropped straight in. jNO does not
          pick the representation for you: densifying is ``O(n^2)`` on an ``O(nnz)`` operator (20.5
          GiB against 9.4 MiB at ``n=51843``), which would defeat the point at the sizes where you
          would reach for your own solver. A **dense** solver must densify itself:
          ``lambda A, b: jnp.linalg.solve(A.todense(), b)``;
        * steady nonlinear: ``(residual_fn, u0) -> u`` (default :func:`jno.solve.newton`: Newton on
          the assembled tangent with a Jacobi-BiCGStab inner solve, matrix-free Newton-Krylov where
          there is no assembled tangent; implicit-diff, no optimistix; pass ``u0=`` for the guess);
        * transient: ``(block, args, save_ts) -> ys`` returning a ``(len(save_ts),
          n_dofs)`` trajectory (default a backward-Euler ``lax.scan`` over the block's assembled
          ``dt``, each step solved by the same default Newton; ``save_ts=`` overrides
          the sample times, default the domain's time grid). For a custom integrator build it
          from the block's ``M`` / ``A`` / ``state0`` and pass it as ``solve_fn``. Evaluated eagerly,
          the built-in schemes keep only the states the ``save_ts`` frames read and return a HOST NumPy
          array; under ``jit``/``grad`` the march stays one scan (docs: solvers, "What a march keeps").

        Enable x64 — the assembly is float64.

        For a **complex** steady linear problem (complex coefficients in the weak form),
        ``solve()`` returns the complex solution ``u_r + i·u_i`` via the real-equivalent block
        ``[[A_r,-A_i],[A_i,A_r]]`` (the assembly produces only real systems); pass ``solve_fn=(A, b) -> u``
        to choose the real block solver.

        **Solver slots** (callables-only; alternative to ``solve_fn``, which stays the total
        override — passing both is an error). The solver space factorises into four orthogonal
        slots; each takes a configured callable from ``jno.solve`` / ``jno.precond`` (or your
        own with the same contract, see those modules), and every ``None`` keeps today's
        default::

            fem.solve(
                x0        = None,                   # warm start (initial guess / iterate)
                nonlinear = jno.solve.newton(),     # linearization driver (nonlinear mode)
                linear    = jno.solve.gmres(),      # inner linear solve
                precond   = jno.precond.jacobi(),   # v -> M^{-1} v spec, materialized per solve
            )

        The slots compose into a ``solve_fn`` internally, so each dispatch path below keeps its
        periodic reduction and implicit-differentiation behaviour; slot solvers receive the
        **BCOO** operator (no densification). On the (matrix-free) **nonlinear** path a
        ``precond`` spec is materialized per Newton/Picard linearization against the JVP
        operator — ``form`` / ``inner(...)`` / ``chebyshev`` / pre-built ``amg`` and their
        ``block_diag``/``triangular`` compositions work; ``jacobi`` (needs the assembled
        diagonal) does not. On a **transient** problem the slots configure the *per-step*
        solves of the default theta-stepper: ``linear``/``precond`` see the step operator
        ``M + θ·dt·A`` (materialized once, before the time loop, when the operator is
        time-independent — an AMG hierarchy / auxiliary form is then reused by every step),
        ``nonlinear`` drives each implicit step, each step warm-starts from the previous state
        (``x0`` is rejected — the ICs own the initial state). Not yet supported: slots on
        complex/complex-transient problems, and slots combined with ``adapt=`` (remeshing
        invalidates warm starts and cached preconditioner setups — pass ``solve_fn=`` there).

        ``basis=U`` solves in the span of an ``(n_dofs, k)`` **Galerkin basis** instead of the full space:
        the reduced system ``UᵀA U x = Uᵀb`` is ``k×k``, and the answer is lifted back to ``u = U x`` so
        nothing downstream changes. This is the reduced-order-model (POD) entry — build ``U`` from a few
        full solves with :func:`jno.solve.svd`, then every later solve in the family costs ``k`` unknowns::

            snapshots = jnp.stack([build(p).solve() for p in sweep])   # (n_snapshots, n_dofs)
            _, s, Vt  = jno.solve.svd(snapshots, k=10)
            u = build(p_new).solve(basis=Vt.T)                         # 10 unknowns, full field back

        Unlike every other way of solving here, this returns an **approximation**, so the relative residual
        of the FULL system at the lifted solution is measured (one matvec) and a basis that does not span
        the solution fails loud rather than returning a plausible wrong field — the measured value stays on
        ``fem.basis_residual``, and ``fem.BASIS_RESIDUAL_LIMIT`` relaxes the bar for deliberately coarse
        work. ``U`` must be orthonormal. It composes with ``linear=``/``precond=`` (which see the reduced
        operator) and is differentiable in the basis itself under ``jax.grad`` — the learned-subspace path.
        Steady and **first-order transient** (linear and nonlinear); a transient block is reduced once at
        solve time and the marcher steps in the reduced space, returning the trajectory at full width —
        certified there by the projection error of the initial state rather than a residual. Refused,
        each with its own reason: second-order-in-time, complex, and periodic-tied problems. A reduced NONLINEAR solve returns a deferred trace node, as a periodic one does. Nonlinear
        reduction is a memory win, not a speed one: the full-order residual is still evaluated per Newton
        step (no hyper-reduction).

        ``shard=`` controls multi-device execution of the default steady-linear solve. The default
        (``None``) is **automatic**: the operator's nonzero axis is partitioned across every visible
        device and one ``all-reduce`` combines the partial scatter-adds. That is a placement decision,
        not a different algorithm — the answer moves only by reduction order (~1e-14) — and it is on by
        default because the alternative on a multi-device box is idle silicon. On a single-device host
        it resolves to the untouched single-device path. ``shard=False`` (or ``1``) opts out,
        ``shard=N`` pins a device count, and a device list pins exactly; over-requesting fails loud.
        What shards: the steady-linear solve (default or a Krylov slot with Jacobi or no preconditioner), a
        linear transient march, and a NONLINEAR solve or march -- which has no operator to partition, so
        its cells are split instead (one all-reduce per residual or ``J.v``). Sparse-direct branches
        (periodic, 1-D, fused-complex, ``lu``) cannot; ``adapt=``, moving geometry and a deferred node
        evaluated by ``crux`` are not wired. ``docs/methods/fem/inverse.md`` has the full table.

        ``profile=True`` runs the (eager, non-parametric) solve inside a JAX Perfetto trace, prints the DOF
        count + wall time, and writes the trace to ``./jno_traces`` — like ``jno.core.solve(profile=True)``.
        Profile a *concrete* forward solve; a parametric solve returns a deferred trace node with no numeric
        work to time.

        ``log=True`` prints each Newton step and each time step while the solve runs (``log=N``: every N-th
        step of each loop, and its last), from inside the compiled program without stopping it. A deferred
        solve reports when it is evaluated. Off by default, and then nothing is added to the program.

        A problem whose source is a ``jno.peec`` network's ``em.loss`` is solved TOGETHER with that network
        (see :mod:`jno.utils.solver.electrothermal`): the result is the converged field, the same state
        ``em.solve()`` then reads the network at, and only ``tol=`` / ``max_iter=`` (the fixed point) are
        accepted.

        Args:
            solve_fn: your own solver, the total override (see above); ``None`` uses the defaults.
            adapt: ``jno.solve.remesh(...)`` (h-adaptivity) or ``jno.solve.relocate(...)`` (r-adaptivity).
            checkpoint: ``jno.solve.checkpoint(path, every=...)`` writes a transient or load-path march to
                disk as it runs and resumes from it, e.g. ``fem.solve(checkpoint=jno.solve.checkpoint("runs/heat",
                every=200))``.
            contact: ``jno.solve.contact()`` re-runs the contact pairing (``u.gap`` / ``u.slide``) from the
                deformed configuration until it settles; required when a gap lists several candidate surfaces.
            continuation: ``jno.solve.continuation(k=values)`` marches a parameter through ``values``, each
                solve warm-started from the last (``"all"`` as first argument returns the whole family).
            x0: warm start for the iterative solve.
            nonlinear: the linearisation driver slot (``jno.solve.newton()``, ...).
            linear: the inner linear solver slot (``jno.solve.gmres()``, ``jno.solve.lu()``, ...).
            precond: the preconditioner slot (``jno.precond.jacobi()``, ``jno.precond.amg()``, ...).
            time: the time scheme of a transient problem (``jno.solve.theta(0.5)``, ``bdf2``, ...,
                optionally ``.adaptive()``).
            tau: the load-step schedule of a ``domain(tau=...)`` march: ``jno.solve.adaptive(limit=...)``,
                ``jno.solve.arclength(...)``, or a recorded ``fem.tau_schedule`` to replay.
            basis: an orthonormal ``(n_dofs, k)`` Galerkin basis (see above).
            shard: multi-device execution (see above).
            profile: run inside a JAX trace and report the time (see above).
            **kwargs: values of the form's ``jno.np.parameter`` nodes by name (``fem.solve(k=2.0)``), which
                make a parametric form concrete for this solve.

        Returns:
            The solution: a DOF vector (steady), a ``(n_steps, n_dofs)`` trajectory (transient), a
            deferred trace node (parametric or periodic nonlinear), or an ``AdaptiveTrajectory`` (moving
            mesh).
        """
        self._refresh_attachments()
        for _u, _ver in getattr(self, "_initial_used", ()):
            if _u.__dict__.get("_initial_version", 0) != _ver:
                raise ValueError(
                    f"fem.solve: {_u.name}.initialize(...) changed after jno.fem was built; the initial state of a "
                    "time-dependent problem is read when the form is built. Call jno.fem(...) again."
                )
        if x0 is None:
            x0 = self._initialized_x0()
            if x0 is not None and adapt is not None:
                raise NotImplementedError(
                    "fem.solve(adapt=...): a field's .initialize(...) start does not survive the change of mesh "
                    "(the DOF layout changes across it). Solve without adapt= from that start, or drop the start."
                )
        import time as _time

        from .utils.solver.electrothermal import ElectroThermalSolution, coupled, peec_source_of

        # Forward only what was given: the defaults are `_solve_inner`'s own, and the coupled path below has
        # to tell an argument the caller passed from one left at its default.
        slots = dict(
            adapt=adapt,
            checkpoint=checkpoint,
            contact=contact,
            continuation=continuation,
            x0=x0,
            nonlinear=nonlinear,
            linear=linear,
            precond=precond,
            time=time,
            tau=tau,
            basis=basis,
            shard=shard,
            span=span,
        )
        given = {k: v for k, v in slots.items() if v is not None}
        if profile:
            given["profile"] = profile
        args = () if solve_fn is None else (solve_fn,)

        _em = peec_source_of(self)
        if _em is not None:
            extra = sorted((set(kwargs) - {"tol", "max_iter"}) | set(given))
            if args or extra:
                raise ValueError(
                    "jno.fem: this problem is heated by a jno.peec network's `em.loss`, so its solve is the "
                    f"coupled fixed point, which takes only tol= and max_iter= (got {extra or 'positional args'}). "
                    "The network's own solve settings go on jno.peec(..., operator=, restart=, matrix_free=)."
                )
            out = coupled(_em, self).solve(**kwargs)
            return self._as_solution(jnp.asarray(out.field)) if isinstance(out, ElectroThermalSolution) else out

        from .utils import beacon
        from .utils.logger import get_logger
        from .utils.solver import newton_krylov as _nk
        from .utils.solver.placement import require_host_backend

        require_host_backend("jno.fem(...).solve()")
        # log=True / N: each Newton and time step (every N-th and the last) as it happens -- see jno.utils.beacon
        log = kwargs.pop("log", False)
        _t0 = _time.perf_counter()
        # A residual linear in the unknown (a linear form marched for its step history) is solved by ONE
        # exact Newton step; the driver reads this while it is traced and then skips the forcing term.
        prev_linear = _nk._LINEAR_FORM[0]
        _nk._LINEAR_FORM[0] = bool(getattr(self._op, "linear_in_unknown", False))
        try:
            with beacon.session(log, "fem.solve"):
                out = self._solve_inner(*args, **given, **kwargs)
        finally:
            _nk._LINEAR_FORM[0] = prev_linear
        if callable(getattr(out, "fn", None)):  # a deferred solve: its loops are traced when it is evaluated
            out.fn = beacon.logged(out.fn, log, "fem.solve")
        get_logger().info(self._solved_line(out, _time.perf_counter() - _t0, since=_t0))
        return self._as_solution(out)

    def _march_phrase(self, since: float) -> str:
        """The march headline for the log line, from THIS solve's stats only (a path that does not
        record them must not borrow an earlier solve's)."""
        st = getattr(self, "_stats", None)
        if not st or not st.get("march") or getattr(self, "_stats_at", -1.0) < since:
            return ""
        from .info import _march_rows

        return _march_rows(st["march"], st.get("solve_index"))[0]

    def _solved_line(self, out, wall: float, since: float = float("inf")) -> str:
        """What the solve actually produced -- the line that says whether to trust it.

        A solve that did not raise can still be wrong in two ways a user cannot see: it can return
        all zeros (an empty load vector), and it can return a vector that does not solve the system
        (a stalled Krylov run that squeaked under its gate). The first is caught here, from the
        SOLUTION RANGE; the second by the solve's own residual gate, which raises -- and
        ``jno.info(sol, context=fem)`` reports ||Au-b||/||b|| on request. Nothing here forces a lazy
        result, which would defeat the point of returning a trace node.
        """
        import numpy as _np

        try:
            parts = [f"solved: {self._mode} · {wall:.3g} s"]
            march = self._march_phrase(since)
            if march:
                parts.append(march)
            if isinstance(out, jax.core.Tracer):
                # Inside the caller's jit/grad/vmap: nothing has run, and nothing here may run it.
                return f"solved: {self._mode} · traced (inside jit/grad/vmap) — reported when it runs"
            if not isinstance(out, (jax.Array, _np.ndarray)) or out.dtype == object or out.ndim == 0:
                # The work has NOT happened yet: this path returns a node and the march runs at
                # evaluation. Reporting the elapsed time here as if it were the solve would say a
                # 200-step transient finished in 6 ms.
                march = self._march_phrase(since)
                return (
                    f"solved: {self._mode} · deferred (trace node) — built in {wall:.3g} s, "
                    f"the solve runs when you evaluate it through jno.core" + (f" · {march}" if march else "")
                )
            # Reduced WHERE THE SOLUTION LIVES; four scalars cross to the host in one transfer.
            # Measured at 73k dofs on an RTX 3070: 0.32 ms, against a 63 ms solve.
            #
            # No residual here, deliberately. ||Au - b|| costs a sparse matvec, and one matvec was
            # 6.7 ms of that 63 ms solve (6.1 ms even jitted) -- 10 % of every solve, for a log
            # line. It is also redundant: every linear solve already gates on its own residual and
            # RAISES when it did not converge. It is computed on request instead, by
            # `jno.info(sol, context=fem)`. (The first version also copied the whole vector to the
            # host and back: three full-vector transfers per GPU solve.)
            flat = jnp.asarray(out).reshape(-1)
            cplx = bool(jnp.iscomplexobj(flat))
            mag = jnp.abs(flat) if cplx else flat
            vals = [jnp.sum(~jnp.isfinite(flat)), jnp.min(mag), jnp.max(mag), jnp.max(jnp.abs(flat))]
            q = _np.asarray(jnp.stack([jnp.real(jnp.asarray(v)).astype(jnp.real(mag).dtype) for v in vals]))
            n_bad, lo, hi, amax = int(q[0]), float(q[1]), float(q[2]), float(q[3])
            if n_bad:
                parts.append(f"**{n_bad} non-finite entries**")
            else:
                parts.append(f"{'|u|' if cplx else 'u'} in [{lo:.4g}, {hi:.4g}]")
                if amax <= 1e-8:
                    parts.append("ALL ZERO — is the load term present?")
            return " · ".join(parts)
        except Exception:  # noqa: BLE001 - a log line must never be what fails a solve
            return f"solved: {self._mode} · {wall:.3g} s"

    def _solve_inner(
        self,
        solve_fn=None,
        *,
        adapt=None,
        checkpoint=None,
        contact=None,
        continuation=None,
        x0=None,
        nonlinear=None,
        linear=None,
        precond=None,
        time=None,
        tau=None,
        basis=None,
        shard=None,
        profile=False,
        span=None,
        **kwargs,
    ) -> Any:
        """Differentiable forward solve as a trace node — the inverse-problem entry.

        On a transient problem ``x0=`` is the state the march starts from, in place of the initial
        conditions (a frame of an earlier trajectory), and ``span=(t0, t1)`` marches only that window of
        ``domain.time`` (a whole number of its steps; a window after the start needs ``x0=``). The trajectory
        then holds the frames of the window's grid, both ends included, so two windows, the second from the
        first's last frame, are one march.

        Pass ``adapt=jno.solve.remesh(...)`` to run the **adaptive** loop
        (``solve -> estimate -> mark -> refine``): the domain is remeshed in place to
        equidistribute a Zienkiewicz–Zhu error estimate, and this returns the solution
        on the final adapted mesh. After it returns, this ``FEM`` and its ``domain`` refer
        to that final mesh, and ``fem.adapt_history`` records the per-round trace. The
        refinement step is non-differentiable (discrete remeshing); gradients are exact on
        the frozen final mesh, so a differentiable inverse problem is run *after* adapting.
        See :func:`jno.solve.remesh` for h-adaptivity and :func:`jno.solve.relocate` for the
        fixed-connectivity (r-adaptive) alternative, whose vertex map is differentiable in the monitor
        and needs no cross-mesh transfer.

        A **moving mesh** is not a solve argument: put a geometry term ``coord.d(t) - velocity`` in the
        ``jno.fem([...])`` list and the mesh moves as it says. Returns an ``AdaptiveTrajectory`` (each
        frame on its own moved mesh). See :func:`jno.trace.mesh_velocity` for what makes a term a geometry
        term and :func:`jno.utils.solver.fem_adapt.run_mesh_motion` for the method and its scope
        (operator-split ALE; nodal-Lagrange fields, real). A weak form may read the mesh velocity
        ``xi.d(ti)`` (the nodal values then ride with the mesh), and
        ``adapt=jno.solve.remesh(criterion=<mesh-geometry condition>)`` rebuilds a mesh that degrades.

        Delegates to :meth:`FemLinearSystem.solve` (steady linear),
        :meth:`FemResidualOperator.solve` (steady nonlinear), or
        :meth:`SemidiscreteTimeBlock.solve` (transient). The result is a jNO field: compare it
        to data and train any ``jno.np.parameter`` in the weak form through
        ``crux.solve``::

            alpha = jno.np.parameter((1,), name="alpha")
            fem = jno.fem([alpha * (ui.x * vi.x + ui.y * vi.y) - f * vi, u(xb, yb) - 0.0])
            crux = jno.core([(fem.solve() - u_obs).mse])   # domain inferred from the solve node
            crux.solve(n)                      # recovers alpha

        ``solve_fn`` is **your** solver (jNO writes none):

        * steady linear: ``(A, b) -> u``. The **default** is a matrix-free **Jacobi-preconditioned**
          BiCGStab on the BCOO operator — never forms the ``N x N`` matrix (memory ``O(nnz)``),
          GPU-safe, handles general (non-symmetric) systems, ``jit`` + grad; it raises on
          non-convergence. For the indefinite saddle-point systems where Jacobi does not help, pass a
          **direct** ``solve_fn`` — ``jno.utils.solver.linear.sparse_lu_solve`` (JAX ``spsolve``, no
          dependency, robust on CPU), or bring your own. It receives the operator **exactly as
          assembled** — the BCOO, never a densified copy — so a sparse solver of your choosing
          (scipy SuperLU, PETSc, anything taking triplets) can be dropped straight in. jNO does not
          pick the representation for you: densifying is ``O(n^2)`` on an ``O(nnz)`` operator (20.5
          GiB against 9.4 MiB at ``n=51843``), which would defeat the point at the sizes where you
          would reach for your own solver. A **dense** solver must densify itself:
          ``lambda A, b: jnp.linalg.solve(A.todense(), b)``;
        * steady nonlinear: ``(residual_fn, u0) -> u`` (default :func:`jno.solve.newton`: Newton on
          the assembled tangent with a Jacobi-BiCGStab inner solve, matrix-free Newton-Krylov where
          there is no assembled tangent; implicit-diff, no optimistix; pass ``u0=`` for the guess);
        * transient: ``(block, args, save_ts) -> ys`` returning a ``(len(save_ts),
          n_dofs)`` trajectory (default a backward-Euler ``lax.scan`` over the block's assembled
          ``dt``, each step solved by the same default Newton; ``save_ts=`` overrides
          the sample times, default the domain's time grid). For a custom integrator build it
          from the block's ``M`` / ``A`` / ``state0`` and pass it as ``solve_fn``. Evaluated eagerly,
          the built-in schemes keep only the states the ``save_ts`` frames read and return a HOST NumPy
          array; under ``jit``/``grad`` the march stays one scan (docs: solvers, "What a march keeps").

        Enable x64 — the assembly is float64.

        For a **complex** steady linear problem (complex coefficients in the weak form),
        ``solve()`` returns the complex solution ``u_r + i·u_i`` via the real-equivalent block
        ``[[A_r,-A_i],[A_i,A_r]]`` (the assembly produces only real systems); pass ``solve_fn=(A, b) -> u``
        to choose the real block solver.

        **Solver slots** (callables-only; alternative to ``solve_fn``, which stays the total
        override — passing both is an error). The solver space factorises into four orthogonal
        slots; each takes a configured callable from ``jno.solve`` / ``jno.precond`` (or your
        own with the same contract, see those modules), and every ``None`` keeps today's
        default::

            fem.solve(
                x0        = None,                   # warm start (initial guess / iterate)
                nonlinear = jno.solve.newton(),     # linearization driver (nonlinear mode)
                linear    = jno.solve.gmres(),      # inner linear solve
                precond   = jno.precond.jacobi(),   # v -> M^{-1} v spec, materialized per solve
            )

        The slots compose into a ``solve_fn`` internally, so each dispatch path below keeps its
        periodic reduction and implicit-differentiation behaviour; slot solvers receive the
        **BCOO** operator (no densification). On the (matrix-free) **nonlinear** path a
        ``precond`` spec is materialized per Newton/Picard linearization against the JVP
        operator — ``form`` / ``inner(...)`` / ``chebyshev`` / pre-built ``amg`` and their
        ``block_diag``/``triangular`` compositions work; ``jacobi`` (needs the assembled
        diagonal) does not. On a **transient** problem the slots configure the *per-step*
        solves of the default theta-stepper: ``linear``/``precond`` see the step operator
        ``M + θ·dt·A`` (materialized once, before the time loop, when the operator is
        time-independent — an AMG hierarchy / auxiliary form is then reused by every step),
        ``nonlinear`` drives each implicit step, each step warm-starts from the previous state
        (``x0`` is rejected — the ICs own the initial state). Not yet supported: slots on
        complex/complex-transient problems, and slots combined with ``adapt=`` (remeshing
        invalidates warm starts and cached preconditioner setups — pass ``solve_fn=`` there).

        ``basis=U`` solves in the span of an ``(n_dofs, k)`` **Galerkin basis** instead of the full space:
        the reduced system ``UᵀA U x = Uᵀb`` is ``k×k``, and the answer is lifted back to ``u = U x`` so
        nothing downstream changes. This is the reduced-order-model (POD) entry — build ``U`` from a few
        full solves with :func:`jno.solve.svd`, then every later solve in the family costs ``k`` unknowns::

            snapshots = jnp.stack([build(p).solve() for p in sweep])   # (n_snapshots, n_dofs)
            _, s, Vt  = jno.solve.svd(snapshots, k=10)
            u = build(p_new).solve(basis=Vt.T)                         # 10 unknowns, full field back

        Unlike every other way of solving here, this returns an **approximation**, so the relative residual
        of the FULL system at the lifted solution is measured (one matvec) and a basis that does not span
        the solution fails loud rather than returning a plausible wrong field — the measured value stays on
        ``fem.basis_residual``, and ``fem.BASIS_RESIDUAL_LIMIT`` relaxes the bar for deliberately coarse
        work. ``U`` must be orthonormal. It composes with ``linear=``/``precond=`` (which see the reduced
        operator) and is differentiable in the basis itself under ``jax.grad`` — the learned-subspace path.
        Steady and **first-order transient** (linear and nonlinear); a transient block is reduced once at
        solve time and the marcher steps in the reduced space, returning the trajectory at full width —
        certified there by the projection error of the initial state rather than a residual. Refused,
        each with its own reason: second-order-in-time, complex, and periodic-tied problems. A reduced NONLINEAR solve returns a deferred trace node, as a periodic one does. Nonlinear
        reduction is a memory win, not a speed one: the full-order residual is still evaluated per Newton
        step (no hyper-reduction).

        ``shard=`` controls multi-device execution of the default steady-linear solve. The default
        (``None``) is **automatic**: the operator's nonzero axis is partitioned across every visible
        device and one ``all-reduce`` combines the partial scatter-adds. That is a placement decision,
        not a different algorithm — the answer moves only by reduction order (~1e-14) — and it is on by
        default because the alternative on a multi-device box is idle silicon. On a single-device host
        it resolves to the untouched single-device path. ``shard=False`` (or ``1``) opts out,
        ``shard=N`` pins a device count, and a device list pins exactly; over-requesting fails loud.
        What shards: the steady-linear solve (default or a Krylov slot with Jacobi or no preconditioner), a
        linear transient march, and a NONLINEAR solve or march -- which has no operator to partition, so
        its cells are split instead (one all-reduce per residual or ``J.v``). Sparse-direct branches
        (periodic, 1-D, fused-complex, ``lu``) cannot; ``adapt=``, moving geometry and a deferred node
        evaluated by ``crux`` are not wired. ``docs/methods/fem/inverse.md`` has the full table.

        ``profile=True`` runs the (eager, non-parametric) solve inside a JAX Perfetto trace, prints the DOF
        count + wall time, and writes the trace to ``./jno_traces`` — like ``jno.core.solve(profile=True)``.
        Profile a *concrete* forward solve; a parametric solve returns a deferred trace node with no numeric
        work to time.

        ``log=True`` prints each Newton step and each time step while the solve runs (``log=N``: every N-th
        step of each loop, and its last), from inside the compiled program without stopping it. A deferred
        solve reports when it is evaluated. Off by default, and then nothing is added to the program.

        A problem whose source is a ``jno.peec`` network's ``em.loss`` is solved TOGETHER with that network
        (see :mod:`jno.utils.solver.electrothermal`): the result is the converged field, the same state
        ``em.solve()`` then reads the network at, and only ``tol=`` / ``max_iter=`` (the fixed point) are
        accepted.

        Args:
            solve_fn: your own solver, the total override (see above); ``None`` uses the defaults.
            adapt: ``jno.solve.remesh(...)`` (h-adaptivity) or ``jno.solve.relocate(...)`` (r-adaptivity).
            checkpoint: ``jno.solve.checkpoint(path, every=...)`` writes a transient or load-path march to
                disk as it runs and resumes from it, e.g. ``fem.solve(checkpoint=jno.solve.checkpoint("runs/heat",
                every=200))``.
            contact: ``jno.solve.contact()`` re-runs the contact pairing (``u.gap`` / ``u.slide``) from the
                deformed configuration until it settles; required when a gap lists several candidate surfaces.
            continuation: ``jno.solve.continuation(k=values)`` marches a parameter through ``values``, each
                solve warm-started from the last (``"all"`` as first argument returns the whole family).
            x0: warm start for the iterative solve.
            nonlinear: the linearisation driver slot (``jno.solve.newton()``, ...).
            linear: the inner linear solver slot (``jno.solve.gmres()``, ``jno.solve.lu()``, ...).
            precond: the preconditioner slot (``jno.precond.jacobi()``, ``jno.precond.amg()``, ...).
            time: the time scheme of a transient problem (``jno.solve.theta(0.5)``, ``bdf2``, ...,
                optionally ``.adaptive()``).
            tau: the load-step schedule of a ``domain(tau=...)`` march: ``jno.solve.adaptive(limit=...)``,
                ``jno.solve.arclength(...)``, or a recorded ``fem.tau_schedule`` to replay.
            basis: an orthonormal ``(n_dofs, k)`` Galerkin basis (see above).
            shard: multi-device execution (see above).
            profile: run inside a JAX trace and report the time (see above).
            **kwargs: values of the form's ``jno.np.parameter`` nodes by name (``fem.solve(k=2.0)``), which
                make a parametric form concrete for this solve.

        Returns:
            The solution: a DOF vector (steady), a ``(n_steps, n_dofs)`` trajectory (transient), a
            deferred trace node (parametric or periodic nonlinear), or an ``AdaptiveTrajectory`` (moving
            mesh).
        """
        # ONE site, in the public entry: the mode-specific paths below return at different points
        # (nonlinear and transient both bypass `_compose_slots`), so logging inside them left two of
        # the three modes silent about which solver actually ran.
        from .utils.logger import get_logger
        from .utils.solver.auto import auto_solver_enabled, select_for_fem
        from .utils.solver.solver_api import at_solve_spec

        if (
            linear is None
            and solve_fn is None
            and adapt is None
            and basis is None
            and contact is None
            and getattr(tau, "name", None) != "arclength"
            and not getattr(self, "_geometry", None)
            and auto_solver_enabled()
        ):
            linear, precond = select_for_fem(
                self,
                linear=linear,
                precond=precond,
                nonlinear=nonlinear,
                time=time,
                x0=x0,
                shard=shard,
                has_values=bool(kwargs.get("values")),
            )
        if linear is None and all(
            a_ is None
            for a_ in (solve_fn, adapt, checkpoint, contact, continuation, x0, nonlinear, precond, time, tau, basis, shard)
        ):
            linear = _default_direct(self)
        if linear is None and precond is None and solve_fn is None:
            linear = _default_saddle_step_solve(self)
        if (
            linear is None
            and getattr(nonlinear, "direct", None) is True
            and (
                getattr(nonlinear, "name", None) == "staggered"
                # newton(direct=True) factorizes the ASSEMBLED tangent; a materialised dense one keeps its dense LU
                or (
                    getattr(nonlinear, "name", None) == "newton"
                    and precond is None
                    and getattr(getattr(self, "_op", None), "jacobian", None) is not None
                )
            )
        ):
            # staggered(direct=True) factorizes each field's block, newton(direct=True) the assembled tangent: with no
            # linear slot that is what lu() resolves to (cuDSS where it runs, else JAX's spsolve), not an unconditional
            # spsolve -- on a GPU, cuSolver's sparse QR.
            from .solve import lu

            linear = lu()
        linear = at_solve_spec(linear)  # the log, a shared factorisation and the composed solve see the same one
        get_logger().info(_route_line(self, linear=linear, precond=precond, nonlinear=nonlinear, time=time))

        # Structural singularity is checked at BUILD and reported HERE. A form whose terms cover only
        # part of the mesh is a legitimate object -- `jno.core([femL, fdmR, ...])` and `jno.dd.couple`
        # are built from exactly those, one per subdomain -- so refusing to construct it is wrong. It
        # is only an error for a system solved on its own, which is this call. The decomposition drives
        # `prob._op` directly and never arrives here.
        _starved = getattr(self, "_starved_message", None)
        if _starved:
            raise ValueError(_starved)
        # Cleared on EVERY solve, not only a reduced one: a leftover value from an earlier
        # ``basis=`` call would read as "this answer was certified" on an answer that never was.
        self.basis_residual = None
        reduction = None if basis is None else self._basis_reduction(basis, adapt=adapt)

        def _run():
            prev_periodic, prev_op = self._periodic, self._op
            if reduction is not None:
                if self.is_transient:
                    # A transient block is reduced ONCE, here, into a new block that carries ``P`` on its
                    # ``prolongation`` field — the marcher then steps in the reduced space and lifts the
                    # trajectory itself. Installing the reduction as ``_periodic`` instead would reduce a
                    # second time inside the step, so the block is swapped rather than the dict.
                    self._op = _reduce_transient_block_periodic(self._op, reduction)
                else:
                    self._periodic = reduction
            try:
                self._warn_if_saddle_solved_by_the_default(solve_fn, linear, precond, nonlinear)
                # A steady NONLINEAR solve has no assembled operator to partition, so its CELLS are split
                # instead: the residual (and so every Jacobian-free J.v) is evaluated per device on a share
                # of the elements, one all-reduce per evaluation. Read while the solve traces; a deferred
                # node that `crux` evaluates later is traced outside this block and stays on one device.
                from .utils.solver.sharding import element_devices, resolve_devices

                _edev = resolve_devices(shard) if self._mode == "nonlinear" and adapt is None else []
                with element_devices(_edev):
                    result = self._solve_dispatch(
                        solve_fn,
                        adapt=adapt,
                        checkpoint=checkpoint,
                        contact=contact,
                        continuation=continuation,
                        x0=x0,
                        nonlinear=nonlinear,
                        linear=linear,
                        precond=precond,
                        time=time,
                        tau=tau,
                        shard=shard,
                        span=span,
                        **kwargs,
                    )
            finally:
                # the basis is per-CALL; neither the reduction nor the reduced block sticks to the object.
                # ONLY when this call installed one, though. Restoring unconditionally also undid a
                # rebinding the call itself asked for: every adapt= driver ends by rebinding the caller's
                # FEM to the final adapted state, and `_op` is what a later `fem.solve()` dispatches on --
                # so `fem.A` was the adapted matrix while `fem.solve()` silently re-solved the ORIGINAL
                # problem. Measured on p-adaptivity, where the space (not just the mesh) changes and the
                # two answers differ by 6%; the h- and r-drivers carried the same staleness.
                if reduction is not None:
                    self._periodic, self._op = prev_periodic, prev_op
            if reduction is not None:
                self._check_basis_residual(result, reduction)
            # Zero-mean gauges are applied HERE, at the one point every mode funnels through, so a
            # steady array, a transient trajectory node and an adaptive result are all normalised by
            # the same line -- rather than each driver having to remember to do it.
            result = self._gauge_project(result)
            if isinstance(result, Placeholder):
                # Tag the solve node with its domain so jno.core can infer the domain straight from the graph
                # (a data-misfit inverse `jno.core([(fem.solve() - u_obs).mse])` needs no explicit `domain=`).
                result._domain = self.domain
                # ... and with its FEM, so orchestration (the tune `sequence` axis) can find the operator
                # behind a constraint without a side channel. Lazy nodes only: a concrete array needs none.
                result._fem_ref = self
                result._linear_spec = linear  # the solver it was asked to use: forms share a factorisation only on one spec
            return result

        def _run_with_stats():
            import sys as _sys
            import time as _time

            from .utils.solver.history_march import LAST_MARCH_STATS
            from .utils.solver.newton_krylov import LAST_NEWTON_STATS
            from .utils.solver.solver_api import LAST_LINEAR_STATS, clear_gate_failures, raise_if_gate_failed

            LAST_NEWTON_STATS.clear()
            LAST_LINEAR_STATS.clear()
            LAST_MARCH_STATS.clear()
            clear_gate_failures()  # so this solve cannot be blamed for an earlier one's failure
            t0 = _time.perf_counter()

            self._n_solves = getattr(self, "_n_solves", 0) + 1

            def _record(error=None):
                self._stats_at = t0
                self._stats = {
                    # The first solve of a form pays its tracing and compilation, and every time
                    # below includes it; later solves reuse the compiled program.
                    "solve_index": self._n_solves,
                    "mode": self._mode,
                    "dofs": self.dofs,
                    # Dispatch time of the solve CALL: JAX is async, so for a compiled eager solve this
                    # includes compute only if something blocked; block on the result for compute time.
                    "wall_s": _time.perf_counter() - t0,
                    "linear": repr(linear) if linear is not None else "default",
                    "precond": repr(precond) if precond is not None else None,
                    # Written by the drivers' eager convergence check; empty under jit/vmap/grad, where
                    # the check self-disables -- the same silence the guard itself has.
                    "nonlinear": dict(LAST_NEWTON_STATS) or None,
                    # Per-step record of a march (load path, arc-length, continuation, an eagerly
                    # evaluated nonlinear transient) -- see `history_march.LAST_MARCH_STATS`.
                    "march": dict(LAST_MARCH_STATS) or self._deferred_march_record(),
                }
                if error is not None:
                    # A failed solve used to leave the PREVIOUS solve's stats in place, which then read
                    # as this one's. Record the failure instead -- with the march's per-step record up
                    # to the failing step, which is what the user needs next to that error.
                    self._stats["error"] = f"{type(error).__name__}: {str(error).splitlines()[0][:200]}"

            # Krylov iteration counts (fem.stats["linear_iterations"]) are recorded for an eager, steady,
            # non-adaptive solve only: a march's compiled step makes no host call, and a deferred node is
            # evaluated later, outside this solve. The switch is jit-keyed (see `solver_api.iterations_recorded`).
            from .utils.solver.solver_api import iterations_recorded

            _steady = (
                self._mode in ("linear", "nonlinear", "complex")
                and adapt is None
                and tau is None
                and not getattr(self._op, "history_specs", None)
                and not getattr(self._op, "surface_history_specs", None)
                and not getattr(self, "_geometry", None)
            )
            try:
                with iterations_recorded(_steady):
                    result = _run()
            except Exception as exc:
                named = self._name_factorization_failure(exc)
                _record(named or exc)
                if named is not None:
                    raise named from exc
                raise
            _record()
            if "jaxamg" in _sys.modules:  # AmgX solver-cache summary, only if jaxamg is in play
                try:
                    info = _sys.modules["jaxamg"].get_solver_cache_info()
                    gpu = info.get("single_gpu", {})
                    self._stats["amgx_cache"] = {"size": gpu.get("size"), "capacity": gpu.get("capacity")}
                except Exception:  # noqa: BLE001 -- observability must never fail a solve
                    pass
            # A TRACED residual_gate records rather than raises -- raising from inside the callback
            # propagates on the CPU backend and is swallowed into a log line on GPU, which left the
            # firewall silently off on the platform that matters. Drain it here, where there is a
            # caller to raise to. `block_until_ready` first: the callback fires while the compiled
            # program runs, so an un-materialised result may not have recorded yet. Only on a
            # CONCRETE result -- under an outer jit/grad/vmap the solve returns a tracer, nothing has
            # run, and there is nothing to drain (the limitation is documented in docs/methods/solvers/diagnostics.md).
            if not any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(result)):
                try:
                    jax.block_until_ready(result)  # an asynchronous failure surfaces here
                except Exception as exc:
                    named = self._name_factorization_failure(exc)
                    if named is None:
                        raise
                    _record(named)
                    raise named from exc
                # The counts arrive through the solves' callbacks, so they are complete only now.
                self._stats["linear_iterations"] = _summarise_linear_iterations(LAST_LINEAR_STATS)
                raise_if_gate_failed()
            return result

        if not profile:  # profile=True: run the (eager) solve inside a JAX Perfetto trace + print a summary
            return _run_with_stats()
        from .utils.profiling import profile_solve

        return profile_solve(_run_with_stats, label=f"fem profile · {self.dofs} DOFs · {self._mode}", warm=(adapt is None))

    #: relative residual of the FULL system above which a ``basis=`` solve is refused. Not a tuning
    #: knob: at this size the basis does not span the solution at all (a modelling error), rather than
    #: merely resolving it coarsely — which is the legitimate use of a reduced basis.
    BASIS_RESIDUAL_LIMIT = 0.1

    def _basis_reduction(self, basis, *, adapt=None):
        """Validate ``basis=`` against this problem and wrap it as a reduction dict."""
        if adapt is not None:
            which = "adapt="
            raise NotImplementedError(
                f"jno.fem: fem.solve(basis=..., {which}...) is not supported — {which} rebuilds or moves "
                "the mesh, so the DOF count and layout the basis was built against change underneath it. "
                "The basis would then be silently meaningless. Adapt first, then build a basis on the "
                "final mesh."
            )
        if self.dofs is None:
            raise NotImplementedError(
                f"jno.fem: fem.solve(basis=...) needs a known DOF count to validate the basis against, "
                f"and this {self._mode} problem does not report one."
            )
        if self._periodic is not None:
            raise NotImplementedError(
                "jno.fem: fem.solve(basis=...) together with a periodic tie is not supported yet — both "
                "reduce the system by a prolongation, and composing the two needs a decided convention "
                "for which space the basis is expressed in (full, or already periodic-reduced). Build the "
                "basis from snapshots of the untied problem, or drop the tie."
            )
        # Ask `is_complex`, NOT the mode. A steady complex form is FUSED into a real 2n system at
        # assembly, so its mode is an ordinary "linear" and a mode-based test silently lets it through:
        # `dofs` then reports 2n, an n-row basis fails a shape check deep inside the reduction, and a
        # 2n-row one runs in the internal [Re; Im] layout with the imaginary part cast away.
        if self.is_complex:
            raise NotImplementedError(
                "jno.fem: fem.solve(basis=...) is not wired for a complex problem — a complex form solves "
                "through the real-equivalent 2n block over [Re; Im], so the basis would have to be "
                "expressed in that internal layout rather than in the n complex DOFs you author against. "
                "Real steady problems (linear and nonlinear) are supported."
            )
        if self._mode == "transient" and ((getattr(self._op, "metadata", None) or {}).get("second_order")):
            # A u_tt block marches the AUGMENTED state y = [u; v], so `dofs` is 2n while the basis you
            # would build from snapshots of the field is (n, k). Reducing it needs blkdiag(U, U) — which
            # `_duplicate_periodic` can build — but the convention (does the user hand n or 2n rows?) is
            # a decision, not a detail, and getting it wrong reduces the velocity block by a displacement
            # basis without complaining. Refused until that is chosen deliberately.
            raise NotImplementedError(
                "jno.fem: fem.solve(basis=...) on a SECOND-ORDER-in-time (u_tt) problem is not supported "
                "yet — that block marches the augmented state [u; v], so a field basis has to be applied "
                "to both halves and the row convention (n vs 2n) is not settled. First-order transients "
                "(u_t) and steady problems are supported."
            )
        return _galerkin_reduction(basis, self.dofs)

    def _check_basis_residual(self, u, reduction):
        """Measure how well the reduced answer satisfies the FULL system, and refuse a hopeless basis.

        A reduced solve is the ONE path here that returns an approximation rather than the answer, which
        cuts against the rest of the stack. ``‖A u − b‖/‖b‖`` at the lifted ``u`` costs a single
        full-size matvec — negligible against the full solve it replaces — and is a real certificate: it
        cannot prove the answer is good, but it does catch a basis that does not span the solution.

        Only the concrete, non-parametric linear path is measurable; a parametric or nonlinear solve is
        a deferred trace node with no values yet, so ``basis_residual`` stays ``None`` there and the
        span check does NOT run — a real hole in the guarantee, stated here rather than papered over.
        The measured value is kept on ``self.basis_residual`` (cleared at the top of every solve).

        A TRANSIENT reduced solve gets a different, weaker certificate: the relative projection error of
        the INITIAL STATE, ``‖u0 − U Uᵀ u0‖/‖u0‖``. It costs one projection, and it is honest about what
        it proves — if the span cannot represent where the trajectory starts, the march is hopeless from
        step 0, which is the failure a basis built from the wrong family actually produces. It says
        nothing about whether the span follows the trajectory *later*, so it is a floor, not a bound.
        """
        if self.is_transient:
            u0 = _concrete(getattr(self._op, "state0", None))
            U = _concrete(reduction["P"])
            if u0 is None or U is None:
                return
            u0 = np.asarray(u0).reshape(-1)
            nrm = float(np.linalg.norm(u0))
            if nrm == 0.0:
                return  # a zero initial state is representable in any span; nothing to certify
            rel = float(np.linalg.norm(u0 - U @ (U.T @ u0))) / nrm
            self.basis_residual = rel
            if not np.isfinite(rel) or rel > self.BASIS_RESIDUAL_LIMIT:
                raise ValueError(
                    f"jno.fem: the basis cannot represent the INITIAL state (relative projection error "
                    f"{rel:.3e} > {self.BASIS_RESIDUAL_LIMIT:g}), so the reduced march is wrong from step "
                    "0. Build the basis from snapshots of this problem's own trajectory. The measured "
                    "value is on `fem.basis_residual`; raise `fem.BASIS_RESIDUAL_LIMIT` for deliberately "
                    "coarse work."
                )
            return
        if self._mode != "linear" or isinstance(self._op, FemLinearSystem):
            return
        uc = _concrete(u)
        if uc is None:
            return  # traced (jax.grad/jit through the basis) — nothing to check yet
        A, b = self._op
        rel = _relative_residual(A, b, jnp.asarray(uc, jnp.asarray(b).dtype))
        if rel is None:
            return
        self.basis_residual = rel
        if not np.isfinite(rel) or rel > self.BASIS_RESIDUAL_LIMIT:
            k = int(np.asarray(reduction["P"]).shape[1])
            raise ValueError(
                f"jno.fem: the reduced solve does not satisfy the full system (relative residual "
                f"{rel:.3e} > {self.BASIS_RESIDUAL_LIMIT:g}) — this {k}-column basis does not span the "
                "solution, so the returned field would be plausible and wrong. Add modes, or include this "
                "parameter's regime in the snapshots the basis was built from. The measured value is on "
                "`fem.basis_residual`; deliberately coarse work (a rank sweep, a rough design pass) can "
                "raise the bar with `fem.BASIS_RESIDUAL_LIMIT = ...`."
            )

    def _solve_dispatch(
        self,
        solve_fn=None,
        *,
        adapt=None,
        checkpoint=None,
        contact=None,
        x0=None,
        nonlinear=None,
        linear=None,
        precond=None,
        time=None,
        tau=None,
        shard=None,
        continuation=None,
        span=None,
        **kwargs,
    ):
        """Mode dispatch for :meth:`solve` — returns the solution array or a differentiable trace node."""
        if self._mode in ("transient", "complex_transient") and isinstance(getattr(self._op, "metadata", None), dict):
            # the linear march reads its device placement from the block (see `_sharded_transient`), and a
            # nonlinear one splits its cells only when it is a plain march (`_element_split_devices`)
            self._op.metadata["shard"] = shard
            self._op.metadata["split_cells"] = adapt is None and not getattr(self, "_geometry", None)
        if self._mode == "transient":
            # The CSR-or-COO choice is measured (two timed programs, each synced), so it is decided HERE, on the
            # built operators, and not when the march is evaluated: a deferred march must stay asynchronous.
            from .utils.solver.matvec_format import prime

            prime(getattr(self._op, "M", None), getattr(self._op, "A", None))
        if contact is None and not getattr(self, "_in_contact_loop", False):
            # ... and NOT when the contact driver is re-entering this method for one of its own rounds:
            # it dispatches with `contact=None` by design, so an unguarded check would refuse the very
            # solve it was asked to run.
            _multi = {
                k: v[1] for k, v in (getattr(self.domain, "_contact_pairs", {}) or {}).items() if isinstance(v[1], tuple)
            }
            if _multi:
                _s, _m = next(iter(_multi.items()))
                raise ValueError(
                    f"u.gap({_s[4:]!r}, {list(_m)!r}) names several candidate surfaces, which needs "
                    "`fem.solve(contact=jno.solve.contact())`. A frozen pairing is built once, from the "
                    "reference configuration, against ONE main surface -- with candidates there is no "
                    "one answer to freeze, and picking one silently is exactly the failure this "
                    "mechanism exists to remove. Pass `contact=`, or name a single main surface."
                )
        _marches = bool(getattr(self._op, "history_specs", None) or getattr(self._op, "surface_history_specs", None))
        if contact is not None and self._mode in ("transient", "complex_transient"):
            # A time march re-pairs at EVERY time step (`run_transient_contact_march`): wrapping the whole
            # march in the steady driver below would apply one configuration's pairing to every step.
            if self._mode == "complex_transient":
                raise NotImplementedError(
                    "fem.solve(contact=...) on a complex time-dependent form is not implemented: the search "
                    "projects a real displacement."
                )

            if solve_fn is not None:
                raise NotImplementedError(
                    "fem.solve(contact=..., solve_fn=...): a bring-your-own integrator owns the whole march, and the "
                    "contact search has to run between its steps. Configure the per-step solve with `nonlinear=` / "
                    "`linear=` / `precond=` instead."
                )
            from .utils.solver import timeschemes as _ts

            # The contact march re-pairs inside every implicit solve the scheme asks the block for
            # (`transient_contact_stepper`), so it takes any scheme that advances through `block.step`.
            _base = getattr(time, "base", time)
            _off = {
                _ts._BDFScheme: "the variable-order BDF solves its steps with its own Newton, not the block's step",
                _ts._RosenbrockScheme: "a Rosenbrock step linearises the residual itself, with no solve to re-pair in",
                _ts._ExponentialScheme: "an exponential integrator is for a LINEAR block, and contact is nonlinear",
                _ts._ERKScheme: "an explicit Runge-Kutta step evaluates the residual, with no implicit solve to re-pair in",
            }
            for _cls, _why in _off.items():
                if isinstance(_base, _cls):
                    raise NotImplementedError(
                        f"fem.solve(contact=..., time={time!r}): {_why}. The contact march takes the schemes that "
                        "step through the block: jno.solve.theta, sdirk, bdf2 and adaptive(...) over them."
                    )
            _unknown = sorted(set(kwargs) - {"save_ts", "values"})
            if _unknown:
                raise TypeError(f"fem.solve(contact=...) on a time march: unexpected argument(s) {_unknown}.")
            if not (getattr(self._op, "is_nonlinear", None) and self._op.is_nonlinear()):
                raise NotImplementedError(
                    "fem.solve(contact=...) on this time march: its block was assembled as LINEAR, so the "
                    "search has no residual to re-pair -- the contact law must depend on `u.gap(...)` inside "
                    "the form (e.g. `max(0, -k * g) * inner(n, v)` on the secondary surface)."
                )
            from .solve import newton as _newton
            from .utils.logger import get_logger
            from .utils.solver.backend_blocks import _block_time_grid, window_block
            from .utils.solver.contact_search import transient_contact_stepper
            from .utils.solver.solver_api import compose_transient_step_solvers

            # Default: the MATRIX-FREE Newton. It needs no tangent pattern, so the pairing rides in as traced
            # values and the march is one traced program, under jit and grad (`transient_contact_stepper`); an
            # assembled tangent builds its pattern from the pairing's node ids and marches eagerly instead.
            # `linear=` / `precond=` configure that Newton's inner solve, as on any nonlinear march.
            _spec = nonlinear if nonlinear is not None else _newton(direct=False)
            _cfg = dict(getattr(_spec, "config", {}) or {})
            if (
                getattr(_spec, "name", None) == "newton"
                and _cfg.get("direct", False) is None
                and not (_cfg.get("reuse") or _cfg.get("ptc"))
            ):
                # `newton()`'s default assembles the tangent, whose pattern is built from the pairing's node ids:
                # that would march eagerly, outside jit and grad. Same root, matrix-free: traced and differentiable.
                get_logger().info(
                    "fem.solve(contact=...) time march: jno.solve.newton() runs matrix-free (direct=False), so the "
                    "march stays traced; pass direct=True for the assembled sparse-direct Newton (eager)."
                )
                _spec = _newton(**{**_cfg, "direct": False})
            _lin, _nl = compose_transient_step_solvers(_spec, linear, precond, self, self._op, time)
            _march = transient_contact_stepper(
                self, contact, nonlinear_solve=_nl, linear_solve=_lin, theta=getattr(time, "theta", None), time=time
            )
            if x0 is not None or span is not None:  # march a window from a given state (checked here, once)
                _window_grid = _block_time_grid(window_block(self._op, span, x0, who="fem.solve"))
                if kwargs.get("save_ts") is None:
                    kwargs = {**kwargs, "save_ts": _window_grid}

            def _contact_stepper(block, args, save_ts):
                return _march(window_block(block, span, x0, who="fem.solve"), args, save_ts)

            _eager = getattr(_march, "eager", None)
            if _eager is None:
                return self._op.solve(_contact_stepper, **kwargs)
            if self._op.runtime_parameter_exprs and not kwargs.get("values"):
                raise NotImplementedError(
                    f"fem.solve(contact=...) on this time march runs as a host loop ({_eager}), so it cannot be a "
                    "deferred node that jno.core evaluates with trainable parameters. Use the default matrix-free "
                    "Newton (drop `nonlinear=`, or `jno.solve.newton(direct=False)`), which marches traced and "
                    "differentiates; or pass the parameter values to fem.solve(...)."
                )
            out = self._op.solve(_contact_stepper, **kwargs)
            return out if kwargs.get("values") else out.fn()  # evaluated now, eagerly
        if contact is not None and not _marches:
            # The contact search owns the sequence of solves the way continuation does: each round is an
            # ordinary solve with the current pairing threaded on ``args``, and the loop re-runs the
            # search at ``x + u`` between them. Dispatched ahead of the mode branches so every slot below
            # composes unchanged -- the driver re-enters this method with ``contact=None``.
            #
            # On a form that MARCHES it is the march that owns the loop instead, re-pairing at every
            # load step: wrapping the whole march in this driver would re-solve the entire path with the
            # final configuration's pairing applied to every step. The trigger is step history, not
            # ``tau=`` -- the march runs with nothing passed -- so that is what the test above keys on.
            # That branch falls through to the march below, which takes ``contact=`` directly.
            from .utils.solver.contact_search import run_contact_solve

            return run_contact_solve(
                self,
                contact,
                solve_fn=solve_fn,
                adapt=adapt,
                x0=x0,
                nonlinear=nonlinear,
                linear=linear,
                precond=precond,
                time=time,
                shard=shard,
                continuation=continuation,
                **kwargs,
            )
        if continuation is not None:
            # Parameter continuation owns the sequence of solves, so it is dispatched before the mode
            # branches: each step is an ordinary steady solve, warm-started from the last.
            from .utils.solver.solver_api import run_continuation

            return run_continuation(
                self, continuation, nonlinear=nonlinear, linear=linear, precond=precond, x0=x0, kwargs=kwargs
            )
        # Runtime PARAMETER VALUES given as keywords: `fem.solve(cap=3.5)`. A parametric problem
        # otherwise resolves its parameters only through a `crux` evaluation, which leaves no way to say
        # "solve at this value" -- and the workaround, rebuilding `jno.fem` per value, re-assembles and
        # re-compiles the whole problem to change one number. The operator already accepts the values
        # (it builds `args` from them and threads the assembled tangent, so a sparse-direct Newton and a
        # reduced system both keep working); what was missing was a way in. `continuation=` above owns
        # them on its own path, so this only applies here -- and the MOVING-MESH driver below owns its
        # runtime parameters the same way (it threads them into the march and validates its kwargs
        # strictly), so a geometry problem keeps them raw: packing them into `values` here handed that
        # driver a key it rightly refuses, and `fem.solve(kap=...)` on a moving mesh raised.
        _param_names = set(getattr(self._op, "runtime_parameter_exprs", None) or {})
        if not getattr(self, "_geometry", None):
            _values = {k: kwargs.pop(k) for k in list(kwargs) if k in _param_names}
            if _values:
                kwargs["values"] = _values
        if (
            self._mode == "transient"
            and solve_fn is None
            and linear is None
            and precond is None
            and getattr(self.domain, "_fem_prefer_direct", False)
        ):
            # The C0/C1 vertex families (Hermite/Argyris/Morley, the 1-D beam) march on a sparse-direct step,
            # as their steady solve does: the Krylov default returned NaN on a u_tt beam, and its noise pins
            # an adaptive controller at its smallest step (see `compose_transient_step_solvers`).
            from . import solve as _solve_ns
            from .utils.solver.solver_api import at_solve_spec

            linear = at_solve_spec(_solve_ns.lu())  # what lu() resolves to where this solve runs
        has_slots = (
            (x0 is not None)
            or (span is not None)
            or (nonlinear is not None)
            or (linear is not None)
            or (precond is not None)
            or (time is not None)
            or (tau is not None)
        )
        if getattr(self, "_geometry", None):
            # A geometry term (`coord.d(t) - velocity`) states that the mesh moves. Its driver owns the
            # MARCH -- so anything else that owns a march cannot share the call. The per-STEP solver
            # slots are a different thing entirely: they configure the implicit solve inside one step,
            # which the march does not own, and the transient adaptive driver already composes them for
            # exactly that reason. Refusing them here left a moving-mesh problem on the matrix-free
            # default, with no way to reach a sparse-direct Newton -- which is the only thing that
            # converges on a saddle step. adapt= is not a march owner here either: the driver consumes it,
            # as a remesh triggered between chunks of the march (see `run_mesh_motion`).
            _march_owners = (
                ("time", time),
                ("tau", tau),
                ("x0", x0),
            )
            _clash = [n for n, val in _march_owners if val is not None]
            if _clash:
                raise NotImplementedError(
                    f"jno.fem: a geometry term (`coord.d(t) - velocity`) does not compose with "
                    f"{'/'.join(_clash)}= — the mesh-motion driver owns the march and re-assembles each "
                    "step. The per-step solver slots (nonlinear=/linear=/precond=) DO compose, and so does "
                    "adapt= as a remesh triggered by a mesh-geometry condition."
                )
            if self._mode != "transient":
                raise NotImplementedError(
                    f"jno.fem: a geometry term needs a transient problem (a u.t term); this FEM is "
                    f"'{self._mode}'. `coord.d(t) - velocity` moves the mesh *in time* — add the time "
                    "derivative and a domain time grid, or drop the geometry term."
                )
            from .utils.solver.fem_adapt import run_mesh_motion

            return run_mesh_motion(
                self,
                adapt=adapt,
                solve_fn=solve_fn,
                nonlinear=nonlinear,
                linear=linear,
                precond=precond,
                checkpoint=checkpoint,
                **kwargs,
            )
        if checkpoint is not None:
            # `checkpoint=` writes a MARCH down as it runs. The moving-mesh driver above consumes it; below,
            # the transient stepper and the load-path march do. Everything else used to accept it and drop
            # it -- a run returned its answer and left the directory empty, which is exactly the run a
            # checkpoint exists to save. Refuse those up front.
            _marches = (
                self._mode == "transient"
                or getattr(self._op, "history_specs", None)
                or getattr(self._op, "surface_history_specs", None)
            )
            if adapt is not None:
                raise NotImplementedError(
                    "fem.solve(adapt=..., checkpoint=...): checkpointing an adaptive march is wired for the "
                    "MOVING-MESH driver (a geometry term `coord.d(t) - velocity` with adapt=jno.solve.remesh(...)). "
                    "A fixed-mesh adapt= rebuilds the problem between segments and does not write itself down. "
                    "Drop one of the two."
                )
            if not _marches:
                raise ValueError(
                    f"fem.solve(checkpoint=): this is a {self._mode!r} solve, so there is no march to write down. "
                    "checkpoint= applies to a transient (`u.t`) march, a load-path march (`.i(k)` with "
                    "`domain(tau=...)`), or a moving mesh."
                )
        if adapt is not None:
            # A load-path march is dispatched BELOW this branch, so an `adapt=` on a form carrying step
            # history used to return here with a single STEADY solve -- shape (n_dofs,) where the caller
            # asked for a (n_steps, n_dofs) trajectory -- and a `tau=` alongside it was dropped without a
            # word. Silently solving a different problem is the one thing this codebase does not do.
            if getattr(self._op, "history_specs", None) or getattr(self._op, "surface_history_specs", None):
                raise NotImplementedError(
                    "fem.solve: adapt= does not compose with a pseudo-time LOAD-PATH march (this form "
                    "reads step history via `.i(k)`). Remeshing changes the DOF layout, and the march "
                    "carries per-quadrature-point state across every step, so the state would have to be "
                    "transferred onto each new mesh — wired for the transient stepper, not for `tau=`. "
                    "For a fixed graded mesh instead, put the refinement in the geometry: "
                    "`shape.box(...).sized(lambda x, y, z: fine if <in band> else coarse)`."
                )
            if getattr(adapt, "alpha", None) is not None:
                # `alpha=` re-triangulates the MOVED nodes. Without a geometry term nothing moves them,
                # so there is nothing to reconnect -- and the flag would otherwise fall through to an
                # ordinary remesh, which is a different operation (new nodes, no topology change).
                raise NotImplementedError(
                    "jno.solve.remesh(alpha=...) re-triangulates the nodes a MOVING mesh has carried, so "
                    "that bodies which come within about 2*alpha*h merge. This problem has no geometry "
                    "term, so nothing moves the nodes: add one (`coord.d(t) - velocity`), or drop alpha=."
                )
            if getattr(adapt, "relocate", False) or getattr(adapt, "enrich", False):
                # These two drivers take the solver slots only as keywords they forward to the solves they
                # hand back (relocate: the solve on the final mesh; enrich: each round's solve). The slots
                # never reached them -- so `linear=jno.solve.lu()`, the very advice the saddle-point warning
                # gives, was dropped without a word and the default iterative solve ran anyway. They are
                # forwarded now. The relocation DESCENT keeps its own differentiable solves (sparse-direct,
                # Newton, or the default march), which these slots do not configure.
                if (x0 is not None) or (time is not None):
                    raise NotImplementedError(
                        "fem.solve(adapt=jno.solve.relocate(...) / enrich(...)) does not take x0= or time=: a "
                        "warm start and a time scheme do not survive the change of mesh or space. The "
                        "nonlinear=/linear=/precond= slots configure the solve it hands back."
                    )
                kwargs = {
                    **kwargs,
                    **{
                        k: v
                        for k, v in (("nonlinear", nonlinear), ("linear", linear), ("precond", precond))
                        if v is not None
                    },
                }
            if getattr(adapt, "enrich", False):
                # p-adaptivity: raise the local order by switching interpolation covers on at the marked
                # NODES. The mesh -- points, cells, connectivity -- is untouched, so the DOF *nodes* are
                # the same every round and only the coefficient count per node changes.
                if self._mode == "transient":
                    raise NotImplementedError(
                        "jno.solve.enrich() is wired on the steady adaptive loop; this problem is "
                        "transient. Enriching mid-march changes the DOF layout under the stepper, and the "
                        "state transfer that carries a solution across a mesh change is written for a "
                        "change of MESH, not of space. Enrich on a steady solve, or march on a fixed "
                        "uniformly-enriched space (space='cover' with no adapt=)."
                    )
                from .utils.solver.fem_adapt import run_adaptive_enrich

                return run_adaptive_enrich(self, adapt, solve_fn=solve_fn, **kwargs)
            if getattr(adapt, "relocate", False):
                # r-adaptivity: relocate the .trainable() vertices (fixed connectivity), not h-refinement.
                from .utils.solver.fem_adapt import run_adaptive_relocate

                return run_adaptive_relocate(self, adapt, solve_fn=solve_fn, **kwargs)
            # x0= (warm start) and time= do not compose with a remesh — the DOF layout changes across it,
            # staling a warm start and any cached step operator. The nonlinear=/linear=/precond= slots DO
            # compose: they configure the per-step (Newton / theta) solve or the steady solve, which is
            # layout-independent. The transient driver takes them as arguments; the steady loop forwards
            # them to the solve it repeats on every remeshed problem.
            if (x0 is not None) or (time is not None):
                raise NotImplementedError(
                    "fem.solve: adapt= does not take x0= (warm start) or time=: the DOF layout changes "
                    "across a remesh, which stales both. Drop them, or pass solve_fn= for a custom loop. "
                    "The nonlinear=/linear=/precond= slots are accepted."
                )
            if self._mode != "transient":
                kwargs = {
                    **kwargs,
                    **{
                        k: v
                        for k, v in (("nonlinear", nonlinear), ("linear", linear), ("precond", precond))
                        if v is not None
                    },
                }
            from .utils.solver.fem_adapt import run_adaptive_solve, run_adaptive_transient

            if getattr(adapt, "split", False) and self._mode == "transient":
                # The transient driver carries state across each remesh by basis-aware transfer into a
                # FREE nodal space; a refined mesh's hanging DOFs are not free, so the transferred state
                # would violate the constraint the very first step after a split.
                raise NotImplementedError(
                    "jno.solve.refine() is wired on the steady adaptive loop; this problem is transient. "
                    "The transient driver transfers the state across each mesh change, and that transfer "
                    "does not yet apply the hanging-node constraint, so the carried state would break it "
                    "on the first step. Use jno.solve.remesh() on a simplex mesh for transient "
                    "h-adaptivity, or refine once up front and march on the fixed refined mesh."
                )
            if self._mode == "transient":
                # Adapt the mesh AS the problem marches: remesh every `adapt.every` steps and carry the
                # state across (basis-aware transfer), tracking a moving feature. A fused COMPLEX
                # transient rides the same driver: the stacked ``[u_r; u_i]`` halves transfer as a
                # doubled field layout, the modulus drives the metric, and each saved frame recombines
                # to the complex field. The nonlinear=/linear=/precond= slots configure the per-step
                # (Newton / theta) solve. Returns an AdaptiveTrajectory.
                return run_adaptive_transient(
                    self, adapt, solve_fn=solve_fn, nonlinear=nonlinear, linear=linear, precond=precond, **kwargs
                )
            # A steady COMPLEX problem adapts via the ISOTROPIC ZZ estimator, which uses the modulus of the
            # (complex) recovered-gradient gap; only the anisotropic Hessian metric is real-only (guarded in
            # run_adaptive_solve).
            return run_adaptive_solve(self, adapt, solve_fn=solve_fn, **kwargs)
        # ---- ARC-LENGTH refuses the drivers it cannot serve, BEFORE the slots are composed (a composed
        # solve_fn no longer says which spec it came from). Both refusals are correctness, not scope:
        # a staggered sweep freezes the load factor, which IS load control, and load control has no
        # equilibrium past the fold arc-length exists to pass. ----
        if getattr(tau, "name", None) == "arclength":
            _nl_name = getattr(nonlinear, "name", None)
            if _nl_name == "staggered":
                raise NotImplementedError(
                    "fem.solve(tau=jno.solve.arclength(...), nonlinear=jno.solve.staggered(...)) is not "
                    "supported. Alternate minimization sweeps one field at a time with the others held "
                    "fixed, and holding the load factor fixed while solving for u IS load control — which "
                    "has no equilibrium past the limit point, the exact configuration arc-length exists to "
                    "get through. Giving the load factor its own 1x1 block does not help; that is a "
                    "Gauss-Seidel update that stalls precisely at the fold. Use "
                    "nonlinear=jno.solve.newton(line_search=True)."
                )
            if getattr(nonlinear, "direct", False):
                raise NotImplementedError(
                    "fem.solve(tau=jno.solve.arclength(...), nonlinear=jno.solve.newton(direct=True)) is "
                    "not supported: the bordered (N+1) tangent is not assembled — arc-length presents the "
                    "bordered system to a MATRIX-FREE Newton-Krylov, whose jax.linearize builds the border "
                    "row and column for free. Drop direct=True."
                )

        # `tau=` sizes the load-path steps; it configures the MARCH, not the per-step solve, so it is
        # consumed below rather than composed into `solve_fn` (and on its own it must not force the
        # composition, which would replace the operator's default driver with an explicit equivalent).
        if has_slots and not (tau is not None and not _any_step_slot(x0, nonlinear, linear, precond, time)):
            solve_fn, kwargs = self._compose_slots(
                solve_fn,
                x0=x0,
                nonlinear=nonlinear,
                linear=linear,
                precond=precond,
                time=time,
                shard=shard,
                kwargs=kwargs,
                span=span,
            )
            from_slots = True
        else:
            from_slots = False

        # ---- BOX CONSTRAINTS (`u.bounds(lo, hi)`): wrap whatever nonlinear driver was composed above so
        # it root-finds the min-map instead of the bare residual. Done here, once, so the same wrapper
        # serves the plain steady solve and every step of the history march below, and composes with any
        # `nonlinear=` slot the caller picked. ----
        # Whether a parametric solve's verdict may RAISE (see `_record_values_verdict`): only for jNO's own
        # drivers, whose tolerances the verdict knows. A user `solve_fn=` carries its own tolerances, and a
        # box-constrained solve root-finds the min-map, not the residual the verdict re-evaluates.
        _jno_driver = (solve_fn is None or from_slots) and not getattr(self, "_bound_specs", None)
        # The per-step solver's value identity, for the history march's compiled-program cache: jNO's own
        # drivers have one (the default, or one composed from the slots), under the same rule the steady
        # nonlinear path uses -- a `precond=` holding state built from concrete values does not compile and
        # is not cached. A user `solve_fn=` has none. Read BEFORE the box wrapper below, which hides it.
        from .utils.solver.solver_api import precond_compiles

        if solve_fn is None:
            _march_key = ("default",)
        elif getattr(solve_fn, "cache_key", None) is not None and precond_compiles(precond):
            _march_key = solve_fn.cache_key
        else:
            _march_key = None
        if getattr(self, "_bound_specs", None):
            solve_fn = self._bounded_solve_fn(solve_fn)

        # ---- pseudo-time HISTORY MARCH (path-dependent state, e.g. plasticity): the op carries step-
        # history buffers (``.i(k)`` in the form) and the domain a ``tau=`` pseudo-time grid. March the
        # grid, threading τ as the load coordinate and the per-QP internal state on ``args["__history__"]``;
        # each step solves equilibrium then advances the states via their ``.evolves`` readout. Triggered
        # with NOTHING passed — exactly as ``u.t`` triggers the transient stepper. A reduction on
        # ``self._periodic`` (periodic tie / slip / hanging nodes) is applied per step INSIDE the march,
        # which is why this dispatch sits above the reduced steady-nonlinear branch below. ----
        if getattr(self._op, "history_specs", None) or getattr(self._op, "surface_history_specs", None):
            if not getattr(self.domain, "_is_pseudo_time", False):
                raise ValueError(
                    "jno.fem: this form reads step history (`.i(k)`) but the domain has no pseudo-time load "
                    "path, so `fem.solve()` has no steps to march over. Build the domain with "
                    "`domain(tau=(start, end, n))` (the load written as a function of τ in the form). "
                    "A plain steady solve cannot carry step history."
                )
            if getattr(self._op, "state_readout", None) is None:
                raise NotImplementedError(
                    "jno.fem: the history march is only wired on the real, steady native-Lagrange path "
                    "(single-field or coupled); this form assembled through another route."
                )
            from .utils.solver.history_march import run_history_march

            return run_history_march(
                self,
                solve_fn if from_slots else solve_fn,
                path=tau,
                contact=contact,
                values=kwargs.get("values"),
                checkpoint=checkpoint,
                cache_key=_march_key,
            )
        if tau is not None:
            raise ValueError(
                "fem.solve(tau=...) sizes the steps of a pseudo-time LOAD-PATH march, but this form does "
                "not march one: the march is triggered by step history (`.i(k)` in the terms) together "
                "with a `domain(tau=(start, end, n))` grid. Add both, or drop tau=."
            )
        _cn_linear = bool((getattr(linear, "traits", None) or {}).get("complex_native"))
        if from_slots and (getattr(precond, "complex_native", False) or _cn_linear) and self._complex_legs is not None:
            # A complex-native preconditioner (AMS), or a direct backend that factors complex matrices
            # (MKL PARDISO), solves the sparse COMPLEX operator ``A_r + i·A_i`` directly, never the
            # real-equivalent block — so it wants the Re/Im legs the fusion retained, not the fused 2n
            # system. The direct case halves the factor memory, and the periodic reduction and the host
            # copies run on n-sized legs instead of a 2n block with four times the entries. Real-equivalent
            # preconditioners (form/jacobi/…) stay on the block.
            if kwargs.get("values"):
                raise NotImplementedError(
                    "fem.solve(<complex-native linear or precond>, <parameter>=...): the complex-native solve works "
                    "on the assembled Re/Im legs, which carry no runtime parameter, so the values would be dropped. "
                    "Use a real-equivalent solver (e.g. jno.solve.lu(backend='host')), or build the form with the "
                    "value fixed."
                )
            return _solve_complex_block(self._complex_legs, periodic=self._periodic, complex_solve=solve_fn)
        if self._mode == "linear" and not isinstance(self._op, FemLinearSystem):
            # Non-parametric steady linear. Default: matrix-free Jacobi-preconditioned BiCGStab on the
            # BCOO operator (never densifies -> memory O(nnz); GPU-safe; solves general systems). Pass
            # your own ``solve_fn=(A, b) -> u`` to use a dense / direct solver instead -- it receives
            # the densified (A, b). (The runtime-parametric case is a FemLinearSystem below.)
            from .utils.solver.placement import to_solve_device

            # Assembled on the host (`_host_assembly_scope`); moved to the solving device once, here,
            # rather than copied there again by every solve.
            self._op = to_solve_device(self._op)
            A, b = self._op
            b = jnp.asarray(b).reshape(-1)
            # A fused complex system solves as the real 2n block, so its periodic reduction is
            # blkdiag(P, P) and the result is recombined u = x[:n] + i·x[n:] on the way out.
            _per = self._periodic_2n if self._complex_n is not None else self._periodic
            _fin = _complex_recombine(self._complex_n) if self._complex_n is not None else (lambda x: x)
            if getattr(A, "matrix_free", False):
                # jno.fem(matrix_free=True): the operator is a matvec, there is no matrix to reduce or factor
                if _per is not None or self._complex_n is not None:
                    raise NotImplementedError(
                        "jno.fem(matrix_free=True): a periodic tie or a complex problem reduces the ASSEMBLED "
                        "operator. Drop matrix_free=True for this problem."
                    )
                if solve_fn is not None:
                    return _fin(solve_fn(A, b))  # a Krylov slot (linear=jno.solve.cg(), ...) takes the matvec
                return _fin(_solve_matrix_free_operator(A, b))
            if _per is not None:
                # periodic tie: eliminate secondary DOFs via the prolongation P, solve the reduced
                # (P^T A P) u_red = P^T b, then prolong u = P u_red back to the full nodal layout.
                # The reduction stays sparse (BCOO triplet-remap) -- it never materialises the dense
                # full operator, so it is GPU-able at large N. The *_periodic helpers reduce block-wise
                # per field, so this serves coupled problems too.
                from .utils.solver.fem_utils import (
                    impose_reduced_dirichlet,
                    prolong_periodic,
                    reduce_matrix_periodic,
                    reduce_vector_periodic,
                )

                A_red = reduce_matrix_periodic(_per, A)
                b_red = reduce_vector_periodic(_per, b)
                # `P^T` sums an eliminated DOF's equation into the rows it ties to, destroying the
                # unit row of a prescribed DOF that is a tie target. Put those rows back, in the
                # reduced space -- the one helper every reduced solve path shares.
                A_red, b_red = impose_reduced_dirichlet(_per, A_red, b_red)
                if solve_fn is not None:
                    u_red = solve_fn(A_red, b_red)  # user solver receives the (BCOO) reduced operator
                elif hasattr(A_red, "todense"):
                    # sparse-direct on the reduced BCOO (robust on the indefinite/saddle reduced systems
                    # a coupled periodic problem can produce; never densifies the full operator)
                    u_red = _preferred_direct_solve(A_red, b_red)
                else:
                    u_red = jnp.linalg.solve(jnp.asarray(A_red), b_red)  # dense reduced (1D / dense fallback)
                return _fin(prolong_periodic(_per, u_red))
            if (
                solve_fn is None
                and not from_slots
                and getattr(self.domain, "dimension", None) == 1
                and hasattr(A, "todense")
            ):
                # A 1D (LINE2) operator is TRIDIAGONAL: a sparse-direct solve is O(N) — as cheap as
                # iterating — and exact to round-off, where Jacobi-BiCGStab converges only to its
                # tolerance and its error GROWS with N (measured 8.9e-16 vs 2.7e-11 at n=101, and
                # 4.6e-14 vs 2.6e-10 at n=1001). Iterating a tridiagonal system is strictly worse.
                return _fin(_preferred_direct_solve(A, b))
            if solve_fn is None and self._complex_n is not None and hasattr(A, "todense"):
                # SPARSE-DIRECT is the complex default, and deliberately so: the real-equivalent block
                # is **indefinite** for Helmholtz / PML, where the Jacobi-preconditioned BiCGStab that
                # serves real elliptic systems does not converge at all (measured: relative residual
                # 1.4 on the PML benchmark). Carry the choice over rather than inherit the real default.
                return _fin(_preferred_direct_solve(A, b))
            if solve_fn is None and getattr(self.domain, "_fem_prefer_direct", False) and hasattr(A, "todense"):
                # SPARSE-DIRECT for the C0/C1 vertex families (Hermite/Argyris/Morley). They used to
                # hand back a DENSE operator, so this landed on `jnp.linalg.solve` -- a direct solve.
                # Now that they assemble sparsely the default would silently become the Jacobi-
                # preconditioned BiCGStab that serves real elliptic systems, and these are 4th-order
                # biharmonic operators (the Morley suite asserts the WELL-conditioned form is only
                # cond < 1e12), where it does not converge. Carrying the choice over keeps the storage
                # change from being a solver change. Same reasoning as the two branches above.
                return _fin(_preferred_direct_solve(A, b))
            if solve_fn is None and hasattr(A, "todense"):
                return _fin(_solve_linear_matrix_free(A, b, shard=shard))
            if from_slots:
                return _fin(solve_fn(A, b))  # slot-composed solvers take the BCOO operator directly
            if solve_fn is not None:
                # YOUR solver gets the operator exactly as assembled -- the BCOO, not a densified copy.
                # jNO does not decide the representation on your behalf: densifying is O(n^2) on an
                # O(nnz) operator (20.5 GiB against 9.4 MiB at n=51843, a 2179x blow-up that OOMs
                # before your solver runs), so it made bringing a sparse solver pointless at the sizes
                # where you would want one. Densify inside your own solver if that is what you need.
                return _fin(solve_fn(A, b))
            A = jnp.asarray(A.todense()) if hasattr(A, "todense") else jnp.asarray(A)
            return _fin(jnp.linalg.solve(A, b))
        if self._mode == "linear" and isinstance(self._op, FemLinearSystem):
            # Runtime-parametric steady linear: solve A(θ)x=b(θ) as a trace node (∂u/∂θ flows through
            # solve_fn). A periodic tie reduces per-call inside FemLinearSystem.solve, after A(θ) is
            # re-formed: u = P · solve(PᵀA(θ)P, Pᵀb(θ)); self._periodic is None for the untied case.
            _node = self._op.solve(
                solve_fn, periodic=self._periodic_2n if self._complex_n else self._periodic, values=kwargs.get("values")
            )
            if self._complex_n is None:
                return _node
            if kwargs.get("values"):  # solved at the given values: an array, recombined directly
                return _complex_recombine(self._complex_n)(_node)
            # Fused complex inverse: the trace node solves the real 2n block, so recombine INSIDE it —
            # the caller must receive a complex field, and ∂u/∂θ still flows through the wrapped fn.
            from .trace import FunctionCall

            _rc = _complex_recombine(self._complex_n)
            node = FunctionCall(lambda *v, _f=_node.fn: _rc(_f(*v)), _node.args, name="fem_complex_solve")
            node._per_evaluation = True
            node._solve_fls, node._solve_recombine = self._op, _rc  # for a shared factorisation (trace_evaluator)
            node._solve_fn = getattr(_node, "_solve_fn", None)
            return node
        if self._mode == "nonlinear" and self._periodic is not None:
            # Periodic nonlinear: solve Newton in the reduced space -- r_red(u_red) = P^T r(P u_red) = 0,
            # then prolong u = P u_red (the tie is then satisfied exactly). Wraps the user's solve_fn
            # (or the operator's default Newton) so it operates on the reduced residual.
            from .utils.solver.fem_utils import prolong_periodic, reduce_vector_periodic, restrict_state_periodic

            periodic_static = self._periodic
            user_fn = solve_fn

            def _reduced(residual_fn, y0, jacobian=None, args=None):
                # A slip surface on runtime coordinates: P for THIS solve's coordinates (unchanged otherwise).
                from .utils.solver.slip_runtime import bind_periodic

                periodic = bind_periodic(periodic_static, args)

                def _base(rf, y, jac=None):
                    if user_fn is not None:
                        # A sparse-direct Newton asks for the ASSEMBLED tangent; hand it the REDUCED one,
                        # PᵀJP, so it factorizes the same operator it is solving. Without this the driver
                        # saw `jacobian=None` and refused — a reduced system could only ever be solved
                        # matrix-free, which is exactly the regime where the direct path is needed.
                        if jac is not None and getattr(user_fn, "wants_jacobian", False):
                            return user_fn(rf, y, jacobian=jac)
                        return user_fn(rf, y)
                    # Default Newton: the assembled tangent when there is one, else matrix-free.
                    from .utils.solver.newton_krylov import newton_default

                    return newton_default(rf, y, jacobian=jac)

                red_jac = None
                if jacobian is not None:
                    from .utils.solver.fem_utils import reduce_matrix_periodic

                    def red_jac(ur):  # noqa: F811  -- PᵀJP at the prolonged iterate
                        return reduce_matrix_periodic(periodic, jacobian(prolong_periodic(periodic, ur)))

                def _r_free_red(ur):
                    return reduce_vector_periodic(
                        periodic, jnp.asarray(residual_fn(prolong_periodic(periodic, ur))).reshape(-1)
                    )

                # `Pᵀ` sums an eliminated DOF's equation into the rows it ties to, so a prescribed DOF
                # that is a tie target loses the row holding its value. Re-impose in the reduced space --
                # the same helper the matrix paths use, in its residual form.
                from .utils.solver.fem_utils import wrap_reduced_dirichlet

                _r_red, red_jac = wrap_reduced_dirichlet(periodic, _r_free_red, red_jac)

                ur = _base(_r_red, restrict_state_periodic(periodic, y0), red_jac)
                return prolong_periodic(periodic, ur)

            # Propagate the flag so the operator hands `_reduced` the full tangent to reduce.
            _reduced.wants_jacobian = bool(getattr(user_fn, "wants_jacobian", False))
            _reduced.wants_args = True  # so a runtime-coordinate slip P can be rebuilt (see bind_periodic)
            periodic = periodic_static
            # Carry the composed solver's value-identity through the reduction wrapper, so a cached
            # compiled solve is still recognised as the same solver on a constrained problem.
            _k = getattr(user_fn, "cache_key", None)
            if _k is not None:
                _reduced.cache_key = ("reduced", _k)

            _out = self._op.solve(solve_fn=_reduced, **kwargs)
            if kwargs.get("values"):
                # see that method: jit hides the guard
                self._record_values_verdict(_out, kwargs, nonlinear, judge=_jno_driver)
            # A SLIP reduction returns the array, matching the non-reduced steady-nonlinear branch below:
            # it is a boundary condition, not a training construct, and leaving it lazy meant
            # `np.asarray(fem.solve(...))` silently produced a 0-d OBJECT array that only blew up later
            # inside the next residual call. A PERIODIC tie deliberately stays lazy — its `FunctionCall`
            # is what flows into `crux` for an inverse problem, and evaluating it here breaks that
            # (measured: test_periodic_nonlinear_reaction_diffusion). A tie to a CONSTANT is a boundary
            # condition like a slip, and returned lazily it ran only when the caller evaluated it -- after
            # `fem.stats` had been recorded, so stats["nonlinear"] was None and the convergence verdict lost.
            if periodic.get("coupling") in ("slip", "constant_tie") and not getattr(self._op, "is_parametric", False):
                return _out.fn()
            return _out
        if self._mode == "nonlinear" and not getattr(self._op, "is_parametric", False):
            # Non-parametric steady nonlinear: return the numeric solution eagerly (mirrors the linear
            # branch above). `fem.solve()` builds a FunctionCall trace node so a trainable parameter can
            # flow to crux; with no parameter it is just a forward solve, so evaluate it to an array.
            from .utils.solver.solver_api import precond_compiles

            if solve_fn is None or (getattr(solve_fn, "cache_key", None) is not None and precond_compiles(precond)):
                # jNO's own solvers (the default, or one composed from the slots) have a value identity, so
                # the solve is compiled once and reused: evaluated lazily, every call re-staged the Newton
                # `while_loop` and `custom_root` and ran each residual op by op -- measured 2.3 s per warm
                # solve of an 87k-DOF 3-D problem, of which the GPU was busy for 26%. The composed solver's
                # cache_key names the preconditioner's built state too (`compose_solver`).
                return self._op.solve(solve_fn, values={}, **kwargs)
            # A user `solve_fn=` has no identity to cache on (a fresh lambda per call would recompile every
            # time) and may do things that need concrete values, so it keeps running eagerly. So does a
            # `precond=` holding state built from concrete values (a hierarchy rebuilt per solve, a
            # Picard-lagged form refreshed from the entry iterate) that a cached compiled solve would keep
            # stale -- see `precond_compiles`. A kept (`reuse=True`) one runs here once, to build.
            return self._op.solve(solve_fn, **kwargs).fn()
        if self._mode == "transient" and self.is_complex and not self._op.runtime_parameter_exprs:
            # Non-parametric COMPLEX transient: return the concrete complex trajectory eagerly, exactly as
            # the steady linear / nonlinear branches above do — and as the complex transient did before its
            # Re/Im legs were fused into one block. (A *real* transient stays lazy; that asymmetry predates
            # the fusion and is a separate call to make, not something a refactor should change silently.)
            return self._op.solve(solve_fn, checkpoint=checkpoint, **kwargs).fn()
        if self._mode == "transient":
            kwargs = {**kwargs, "checkpoint": checkpoint}
        out = self._op.solve(solve_fn, **kwargs)
        if kwargs.get("values") and self._mode == "nonlinear":
            self._record_values_verdict(out, kwargs, nonlinear, judge=_jno_driver)
        return out

    def _name_factorization_failure(self, exc):
        """A named ``RuntimeError`` for a host SuperLU factorization that failed inside this solve, else None.

        On the CPU the sparse-direct solve (``jno.solve.lu()``, ``newton(direct=True)``) is JAX's
        ``spsolve``, whose callback runs scipy's SuperLU. A singular or structurally rank-deficient
        operator makes SuperLU abort ("failed to factorize matrix at line ... dpanel_bmod.c"), which
        reaches the caller wrapped in a JAX callback error that names neither the matrix nor the cause.
        Called only on the failure path, so a successful solve pays nothing for it.
        """
        from .utils.solver.linear import (
            SUPERLU_SINGULAR_PHRASE,
            superlu_failure_detail,
            superlu_singular_message,
        )

        text = str(exc)
        if SUPERLU_SINGULAR_PHRASE in text:  # `lu(backend="host")` already named it, with the exact size
            line = next(ln for ln in reversed(text.splitlines()) if SUPERLU_SINGULAR_PHRASE in ln)
            return RuntimeError(line.split("RuntimeError:", 1)[-1].strip())
        detail = superlu_failure_detail(text)
        if detail is None:
            return None
        n = int(self.dofs)
        per = getattr(self, "_periodic", None)
        if per is not None:
            from .utils.solver.fem_utils import _periodic_blocks

            n = int(_periodic_blocks(per)[2][-1])  # the REDUCED system is the one factorized
        return RuntimeError(superlu_singular_message((n, n), detail, known_size=False))

    def _record_values_verdict(self, out, kwargs, nonlinear, *, judge=True):
        """Judge a ``fem.solve(param=value)`` solve, write it to :attr:`stats`, and raise if it stalled.

        That solve is jitted -- which is how it avoids re-staging for every value -- and the driver's
        own convergence check self-disables under a trace, so without this it returns with NO verdict
        and ``fem.stats`` keeps whatever an earlier eager solve left behind. The judgement is made on
        the residual the solver actually worked on: the REDUCED one on a reduced system, because the
        full residual of a constrained problem keeps the constraint's reaction, which is physical and
        stays O(1) however well converged the solve is.

        A failed verdict RAISES, exactly as the driver's own check does on an eager solve. It used to be
        recorded only (``fem.stats["nonlinear"]["converged"] = False``), so a stalled Newton -- a 3-D
        rolling model warm-started from a different problem, residual 1e-1 against a 1e-10 tolerance --
        came back as an ordinary-looking field. ``judge=False`` (a user ``solve_fn=`` or a box-constrained
        solve, whose tolerances or residual the verdict does not know) records without raising.
        """
        from .utils.solver.slip_runtime import bind_periodic
        from .utils.solver.solver_api import record_nonlinear_verdict

        op, per, vals = self._op, self._periodic, kwargs["values"]
        if per is not None:
            from .utils.solver.slip_runtime import check_pruned

            check_pruned(per, vals)  # eager: a pruned P entry must still be zero at these coordinates
        per = bind_periodic(per, vals) if per is not None else None
        u = jnp.asarray(out).reshape(-1)
        zero = jnp.zeros((int(op.size),), dtype=jnp.result_type(float))
        u0 = jnp.asarray(kwargs.get("u0", zero)).reshape(-1)
        if per is None:
            res_at = lambda uu: op.residual(uu, vals)  # noqa: E731
        else:
            from .utils.solver.fem_utils import (
                prolong_periodic,
                reduce_vector_periodic,
                restrict_state_periodic,
                wrap_reduced_dirichlet,
            )

            def _free(ur, _p=per, _o=op, _v=vals):
                full = _o.residual(prolong_periodic(_p, ur), _v)
                return reduce_vector_periodic(_p, jnp.asarray(full).reshape(-1))

            # The residual the solve worked on, so with the prescribed rows `Pᵀ` polluted re-imposed (a
            # prescribed DOF that is a tie target): the bare `Pᵀ r(P u)` keeps the eliminated DOFs'
            # reaction in those rows, which no iterate removes, and a converged Newton was refused.
            res_at = wrap_reduced_dirichlet(per, _free)[0]

            u = restrict_state_periodic(per, u)
            if u0.shape[0] != u.shape[0]:
                u0 = restrict_state_periodic(per, u0)
        who = getattr(nonlinear, "name", None) or "newton"
        r_end, bound, ok = record_nonlinear_verdict(res_at, u, u0, nonlinear, who)
        if ok is False and judge:
            cfg = getattr(nonlinear, "config", None) or {}
            traits = getattr(nonlinear, "traits", None) or {}
            rtol, atol = float(traits.get("rtol", 1e-8)), float(traits.get("atol", 1e-8))
            cap = f" in max_steps={cfg['max_steps']}" if "max_steps" in cfg else ""
            raise RuntimeError(
                f"fem.solve({', '.join(f'{k}=...' for k in vals)}): {who} did not converge{cap}: residual norm "
                f"{r_end:.3e} against the tolerance atol + rtol*||r(u0)|| = {bound:.3e} (atol={atol:g}, "
                f"rtol={rtol:g}){' on the reduced system' if per is not None else ''}. The last iterate is "
                "NOT a root -- raise max_steps, loosen atol/rtol, globalize the iteration "
                "(jno.solve.newton(line_search=True) or damping<1), or start from a better x0 (a nearby "
                "solved parameter value, e.g. fem.solve(continuation=...))."
            )

    def _operator_key(self):
        """A structural key of this form's operator (load summands left out; cached), for sharing one
        factorisation between forms that differ only in their load -- see `utils/solver/operator_key.py`.
        ``None`` where the solve does not take the assembled operator as it is (a periodic reduction)."""
        if getattr(self, "_op_key_cache", None) is not None:
            return self._op_key_cache[0]
        key = None
        if self._mode == "linear" and (self._periodic_2n if self._complex_n is not None else self._periodic) is None:
            from .utils.solver.operator_key import operator_key

            try:
                key = operator_key(
                    self.domain,
                    list(self._constraints or []),
                    extra=(self._mode, self._complex_n, repr(sorted((self._fem_kwargs or {}).items()))),
                )
            except Exception:  # noqa: BLE001 -- a form the key cannot describe is simply never shared
                key = None
        self._op_key_cache = (key,)
        return key

    def _linear_solver_context(self):
        """What a direct solver may know about the steady linear operator beyond its values (cached):
        ``pattern`` -- its COO indices as a concrete array, from one COMPILED evaluation (the same program a
        traced solve runs, so the same entry order), which lets a factorisation be planned while the values
        are still tracers; ``complex_n`` -- the half size when the operator is a fused complex block;
        ``owner`` -- this FEM (factor slots are per form). ``None`` where the solve does not hand over the
        assembled operator unchanged (a periodic reduction re-forms it per call)."""
        if getattr(self, "_solver_ctx", None) is not None:
            return self._solver_ctx
        if self._mode != "linear" or (self._periodic_2n if self._complex_n is not None else self._periodic) is not None:
            return None
        op = self._op
        if isinstance(op, FemLinearSystem):
            if op.operator_fn is not None:
                names = list(op.runtime_parameter_exprs)
                shapes = []
                known = (op.metadata or {}).get("runtime_value_shapes") or {}
                for n_ in names:
                    if n_ in known:  # the assembler recorded it (coordinates, a field frozen to another solve)
                        shapes.append(np.zeros(known[n_]))
                        continue
                    mod = getattr(getattr(op.runtime_parameter_exprs[n_], "model", None), "module", None)
                    val = getattr(mod, "value", None)
                    if val is None:
                        return None  # a parameter whose shape is not known here: no planned pattern
                    shapes.append(np.zeros(np.shape(val), np.asarray(val).dtype))
                # The pattern of the COMPILED evaluation: it is what a traced solve sees (an eager evaluation
                # can differ, e.g. 336 entries fewer on a 3-D N1E form). Run on a worker thread, whose JAX
                # trace state is its own, so the result is concrete even when first asked from inside a
                # trace (`ensure_compile_time_eval` would run the jit op by op: the EAGER pattern).
                import concurrent.futures

                _pat = lambda: np.asarray(jax.jit(lambda *v: op.evaluate(dict(zip(names, v)))[0].indices)(*shapes))  # noqa: E731
                with concurrent.futures.ThreadPoolExecutor(1) as _ex:
                    idx = _ex.submit(_pat).result()
            else:
                idx = getattr(op.A, "indices", None)
        else:
            idx = getattr(op[0], "indices", None)
        if idx is None:
            return None
        if isinstance(idx, jax.core.Tracer):
            return None
        self._solver_ctx = {
            "pattern": np.asarray(idx),
            "complex_n": self._complex_n,
            "owner": self,
            "symmetric": self._symmetric_operator(),
        }
        return self._solver_ctx

    def _symmetric_operator(self):
        """Is this real linear form's operator provably symmetric (see ``operator_key.symmetric_operator``)?
        A direct cuDSS solve then factors it LDL^T inside the compiled program instead of LU through a host
        callback. ``False`` for a complex form (its own path decides) and wherever it cannot be shown."""
        if self._complex_n is not None or self._mode != "linear":
            return False
        from .utils.solver.operator_key import symmetric_operator

        try:
            return bool(symmetric_operator(self.domain, list(self._constraints or [])))
        except Exception:  # noqa: BLE001 -- a form the check cannot read is solved as a general one
            return False

    def _compose_slots(self, solve_fn, *, x0, nonlinear, linear, precond, time=None, shard=None, kwargs, span=None):
        """Compose the solver slots into the mode-appropriate ``solve_fn`` (see :meth:`solve`)."""
        from .utils.solver.solver_api import compose_linear_solve_fn, compose_nonlinear_solve_fn

        if solve_fn is not None:
            raise ValueError(
                "fem.solve: pass either solve_fn= (the total override) or the solver slots "
                "(x0/nonlinear/linear/precond/time), not both."
            )
        if time is not None and self._mode != "transient":
            raise ValueError(
                f"fem.solve(time=...) picks a time-integration scheme, but this problem is {self._mode}, not transient."
            )
        if span is not None and self._mode != "transient":
            raise ValueError(f"fem.solve(span=...) marches a window of a transient problem; this one is {self._mode}.")
        if time is not None and getattr(time, "limit", None) is not None:
            # Checked here rather than in the scheme, because not every transient route reaches a
            # scheme's own `integrate` — and applying the wrong step-size criterion silently would be a
            # plausible wrong answer, which is exactly what this codebase refuses to do.
            raise ValueError(
                "fem.solve(time=jno.solve.adaptive(limit=...)): `limit` bounds the per-step SOLUTION "
                "CHANGE on a pseudo-time LOAD PATH, and belongs in the `tau=` slot of a "
                "`domain(tau=...)` march. A transient is sized by its local truncation error instead — "
                "drop `limit` and use rtol/atol here."
            )
        if self._mode == "transient":
            # thread the slots into the default theta-stepper as per-step solvers: the linear
            # slot/precond see the step operator (M + theta dt A) -- materialized ONCE before the
            # scan when the operator is time-independent -- and the nonlinear slot drives each
            # implicit step. The bring-your-own (block, args, save_ts) contract is unchanged.
            from .utils.solver.backend_blocks import _block_time_grid, _default_transient_integrate, window_block

            if x0 is not None or span is not None:  # march a window from a given state (checked here, once)
                _window_grid = _block_time_grid(window_block(self._op, span, x0, who="fem.solve"))
                if kwargs.get("save_ts") is None:
                    kwargs = {**kwargs, "save_ts": _window_grid}
            from .utils.solver.solver_api import (
                _refresh_cadence,
                _uncached,
                compose_transient_step_solvers,
            )

            # `reuse=k` asks for a rebuild every k steps. A setup that cannot run under a
            # trace can only be rebuilt between scans, so the march is chunked at that cadence instead of
            # running as one scan; without it nothing changes.
            _cadence = None if precond is None else _refresh_cadence(precond)
            if _cadence is not None and time is not None:
                raise NotImplementedError(
                    f"fem.solve(precond=jno.precond.<spec>(reuse={_cadence})) asks for a rebuild every "
                    f"{_cadence} steps, but a jno.solve.theta(...)/exponential(...) scheme integrates the march "
                    "itself and is not chunked here, so the setup would silently never refresh. Drop the "
                    "cadence, or use the default scheme."
                )
            # Composed per chunk below when a cadence is set; composing here too would build once more
            # than asked for (measured: 4 builds where 3 were requested).
            lin_s, nonlin_s = (
                (None, None)
                if _cadence is not None
                else compose_transient_step_solvers(nonlinear, linear, precond, self, self._op, time)
            )

            # A scheme's structural refusals read concrete values; inside `jno.core` the march is traced and
            # they would skip, so the scheme gets to run them once here, on the built operator.
            _preflight = getattr(time, "preflight", None)
            if _preflight is not None:
                _preflight(self._op)

            def _stepper(block, args, save_ts):
                block = window_block(block, span, x0, who="fem.solve")  # the block itself without x0= / span=
                if time is not None:  # jno.solve.theta(...) / jno.solve.exponential(...)
                    return time.integrate(block, args, save_ts, linear_solve=lin_s, nonlinear_solve=nonlin_s)
                if _cadence is not None and not isinstance(save_ts, jax.core.Tracer):
                    from .utils.solver.backend_blocks import _refreshing_transient_integrate

                    return _refreshing_transient_integrate(
                        block,
                        args,
                        save_ts,
                        cadence=_cadence,
                        compose=lambda blk, st: compose_transient_step_solvers(
                            nonlinear, linear, _uncached(precond), self, blk, time, st
                        ),
                    )
                return _default_transient_integrate(block, args, save_ts, linear_solve=lin_s, nonlinear_solve=nonlin_s)

            return _stepper, kwargs
        if self._mode == "nonlinear":
            fn = compose_nonlinear_solve_fn(nonlinear, linear, precond, self)
            if x0 is not None:
                if "u0" in kwargs:
                    raise ValueError("fem.solve: x0= and u0= are the same initial guess; pass one.")
                kwargs = {**kwargs, "u0": jnp.asarray(x0).reshape(-1)}
            return fn, kwargs
        if nonlinear is not None:
            raise ValueError(f"fem.solve: nonlinear= given, but this problem is {self._mode} (no linearization).")
        if self._complex_n is not None and x0 is not None:
            # A complex guess enters the real-equivalent layout the solve runs in: x0 = [Re; Im].
            _x0 = jnp.asarray(x0).reshape(-1)
            x0 = jnp.concatenate([jnp.real(_x0), jnp.imag(_x0)]) if jnp.iscomplexobj(_x0) else _x0
        _per_x0 = self._periodic_2n if self._complex_n is not None else self._periodic
        if _per_x0 is not None and x0 is not None:
            # the solve runs in the periodic-reduced space; restrict the guess to match
            from .utils.solver.fem_utils import restrict_state_periodic

            x0 = restrict_state_periodic(_per_x0, jnp.asarray(x0).reshape(-1))
        return compose_linear_solve_fn(linear, precond, x0, self, shard=shard), kwargs

    @property
    def points(self):
        """Node coordinates the DOFs live on.

        For a higher-order (P2) element these are the assembly-mesh nodes
        (vertices + edge midpoints), which differ from the linear ``mesh`` the
        domain keeps — use these to interpret the solution vector."""
        prob = self.problem
        meshes = getattr(prob, "mesh", None) if prob is not None else None
        if meshes:
            return jnp.asarray(meshes[0].points)
        # Native Lagrange path (no problem object): the assembler records the DOF coordinates
        # (vertices + edge midpoints for P2) the flat solution lives on. Prefer the snapshot
        # captured at finalize time — the domain attribute is overwritten by any later assembly
        # on the same domain (e.g. a jno.precond.form auxiliary operator).
        native_pts = getattr(self, "_native_dof_points", None)
        if native_pts is None:
            native_pts = getattr(self.domain, "_fem_native_dof_points", None)
        if native_pts is not None:
            return jnp.asarray(native_pts)
        if self.mesh is not None:
            return jnp.asarray(self.mesh.points)[:, : self.domain.dimension]
        return None

    @property
    def field_points(self):
        """Per-field DOF coordinates: ``field_points[i]`` is the ``(n_nodes_i, dim)`` node array the
        block ``sol[offsets[i]:offsets[i+1]]`` lives on. For a coupled problem the fields may use
        different nodes (e.g. Taylor-Hood P2 velocity vs P1 pressure). Backed by the per-field meshes
        of the problem object, or the native assembler's recorded per-field DOF points."""
        prob = self.problem
        meshes = getattr(prob, "mesh", None) if prob is not None else None
        if meshes:
            return [jnp.asarray(m.points) for m in meshes]
        # snapshot first (see .points): the live domain attribute is clobbered by later assemblies
        native_all = getattr(self, "_native_dof_points_all", None)
        if native_all is None:
            native_all = getattr(self.domain, "_fem_native_dof_points_all", None)
        if native_all is not None:
            return [jnp.asarray(p) for p in native_all]
        pts = self.points
        return [pts] if pts is not None else []

    # -- steady linear --
    @property
    def A(self):
        """Dense ``(n_dofs, n_dofs)`` stiffness matrix of the steady linear system, ready for
        ``jnp.linalg.solve`` (use ``fem.operator`` for the raw sparse form on large problems)."""
        if self._mode != "linear":
            raise AttributeError(f"FEM is {self._mode}; .A is only for a steady linear problem (see .operator / .M).")
        return _as_dense(self._A)

    @property
    def b(self):
        """Load vector of the steady linear system as a flat ``(n_dofs,)`` JAX array."""
        if self._mode != "linear":
            raise AttributeError(f"FEM is {self._mode}; .b is only for a steady linear problem (see .operator / .M).")
        return _as_flat(self._b)

    def eigs(
        self,
        *,
        mass,
        k: int = 6,
        which: str = "smallest",
        sigma=None,
        linear=None,
        precond=None,
        tol=None,
        maxiter=None,
        X0=None,
        contour=None,
        log=False,
        deflate=None,
    ):
        """Generalized eigenproblem ``K x = λ M x`` on this fem: ``K`` is this **source-less** fem's
        operator (its stiffness bilinear form) and ``M`` is the ``mass`` bilinear form assembled on the
        same space. Returns ``(λ, X)`` — the ``k`` eigenvalues at ``which`` (``'smallest'``/``'largest'``)
        and their **M-orthonormal** eigenvectors. Eigenvalues are differentiable (see :func:`jno.solve.eigs`).

        Modal analysis, buckling, EM cavity/waveguide resonances, photonic band structure::

            u = d.unknown(); v = u.test(); ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
            K = jno.fem([ui.x * vi.x + ui.y * vi.y])      # stiffness (no source term)
            lam, X = K.eigs(mass=[ui * vi], k=6)          # K x = λ M x  → λ = ω² (Neumann box)

        ``precond=`` switches from the dense reduction to **preconditioned LOBPCG**, which never
        densifies the operator and so scales past it; ``sigma=`` targets the ``k`` eigenvalues
        **nearest the shift** (interior modes — a cavity resonance in a band, a Brillouin-zone point
        away from the band edge) via the shift-invert transformation, with ``linear=`` picking the
        inner solver against ``K − σM`` (default: a once-factorized host sparse LU). ``tol``/``maxiter``
        tune the iterative paths and are rejected on the dense one. See :func:`jno.solve.eigs` for the
        full contract::

            lam, X = K.eigs(mass=[ui * vi], k=6, precond=jno.precond.amg())
            lam, X = K.eigs(mass=[ui * vi], k=4, sigma=60.0)   # the 4 modes nearest λ = 60

        ``contour=jno.solve.contour(centre=, radius=, ...)`` returns **every** eigenvalue inside a circle
        instead of a count (Beyn contour integration), differentiable through the eigenvectors; it refuses
        ``which``/``sigma``/``precond``/``X0``. A Bloch tie ``u(A) - c*u(B)`` among the terms (a band
        structure: one ``eigs`` per k-point) makes the pencil complex; the modes come back complex on the
        ``n``-space, and a complex ``X0`` warm-starts the next k-point.

        ``deflate=`` (with ``precond=``) leaves a known subspace out: formulas in the domain's coordinates, an
        ``(n, m)`` array on the full DOF space, or a callable -- the space values :func:`jno.precond.coarse`
        takes. A free structure's rigid-body modes, ``deflate=[(1, 0), (0, 1), (-y, x)]``, then skip its zero
        eigenvalues and the solve returns the first ``k`` elastic modes::

            lam, X = K.eigs(mass=[rho * ui @ vi], k=6, precond=jno.precond.amg(), deflate=[(1, 0), (0, 1), (-y, x)])

        ``log=True`` prints each iteration of LOBPCG (``precond=``) or of the shift-invert iteration (``sigma=``)
        while it runs (``log=N``: every N-th and the last); the dense reduction and ARPACK have no loop to report.
        """
        from .utils import beacon

        with beacon.session(log, "fem.eigs"):
            return self._eigs_inner(
                mass=mass,
                k=k,
                which=which,
                sigma=sigma,
                linear=linear,
                precond=precond,
                tol=tol,
                maxiter=maxiter,
                X0=X0,
                contour=contour,
                deflate=deflate,
            )

    def _eigs_inner(
        self,
        *,
        mass,
        k: int = 6,
        which: str = "smallest",
        sigma=None,
        linear=None,
        precond=None,
        tol=None,
        maxiter=None,
        X0=None,
        contour=None,
        deflate=None,
    ):
        """The body of :meth:`eigs` (which documents it), run inside its ``log=`` session."""
        self._refresh_attachments()
        if self._mode != "linear":
            raise AttributeError(f"FEM.eigs needs a steady-linear (source-less) bilinear form; this fem is {self._mode}.")
        _reject_source_terms(self, "FEM.eigs")
        if contour is not None:
            bad = [
                nm
                for nm, val in (
                    ("which", None if which == "smallest" else which),
                    ("sigma", sigma),
                    ("precond", precond),
                    ("X0", X0),
                    ("deflate", deflate),
                )
                if val is not None
            ]
            if bad:
                raise ValueError(
                    f"fem.eigs(contour=...) names a REGION of the complex plane, so it does not take "
                    f"{', '.join(bad)} — those target the k eigenvalues at one end of the spectrum, "
                    f"which is a different question. Drop them, or drop contour=."
                )
            return self._eigs_contour(mass, contour, tol=tol, maxiter=maxiter)
        from . import solve as _solve
        from .utils.solver.solver_api import LinearOperator

        if getattr(self._op, "is_parametric", False):
            names = sorted(getattr(self._op, "runtime_parameter_exprs", {}) or {})
            raise NotImplementedError(
                f"FEM.eigs: this form carries trainable parameter(s) {names}, and an eigensolve here would need "
                "their values. For eigenvalues differentiable in them, assemble at the values and call the "
                "solver directly: `K, _ = fem.operator.evaluate({name: value}); M, _ = mass_fem.operator; "
                "lam, X = jno.solve.eigs(k=...)(K, M)` -- gradients flow through `evaluate` and the eigensolve."
            )
        K = self.operator[0]
        n_full = int(jnp.shape(K)[0] if getattr(K, "shape", None) is not None else LinearOperator(K).shape[0])
        # Read the constraint sets BEFORE assembling the mass form. `_fem_native_dirichlet_pairs` is
        # stashed on the shared DOMAIN, so assembling the (Dirichlet-free) mass form overwrites it with
        # an empty list — the elimination would then silently not happen and the row-replaced spurious
        # modes would come back.
        restrict, prolong, n_red, _kind = _eigs_constraint_maps(self, n_full)
        # The Dirichlet DOF set must be captured NOW too (the sigma path assembles its selection P
        # from it) — after the mass assembly below the domain stash is empty and a P built from it
        # would silently be the identity.
        _pairs = list(getattr(self.domain, "_fem_native_dirichlet_pairs", None) or [])
        _dir_dofs = sorted({int(dof) for dof, _v in _pairs})
        _mass_fem = fem(list(mass))
        M = _mass_fem.operator[0]  # mass matrix on the same FE space
        # A complex / Bloch-tied K lives on the fused real-equivalent 2n block; lift M into it.
        _cn = self._complex_n
        if _cn is not None:
            M = _fuse_mass_like(_cn, _mass_fem, M)
        # RESTORE the stash the (Dirichlet-free) mass assembly just cleared: without this, a SECOND
        # eigs() on the same fem finds no constraints, skips the elimination, and silently returns the
        # row-replaced spurious spectrum — eigs would not be idempotent (measured: the repeat call gave
        # 47.2 where the true reduced spectrum has no such eigenvalue).
        self.domain._fem_native_dirichlet_pairs = _pairs

        # A warm start (the previous sweep point's eigenvectors) arrives in the FULL DOF space the
        # caller sees; the constrained solve runs in the reduced one, so restrict its columns.
        if X0 is not None and _cn is not None and int(jnp.shape(jnp.asarray(X0))[0]) == _cn:
            X0 = _expand_complex_guess(X0, _cn)  # complex n-space guess -> real-equivalent 2n
        if X0 is not None and restrict is not None:
            _W = jnp.asarray(X0)
            _W = _W[:, None] if _W.ndim == 1 else _W
            X0 = jax.vmap(restrict, in_axes=1, out_axes=1)(_W)
        if deflate is not None:
            if _cn is not None:
                raise NotImplementedError(
                    "fem.eigs(deflate=...) on a complex (or Bloch-tied) pencil is not supported: the space would have "
                    "to be lifted into the real-equivalent block. Drop deflate=."
                )
            from .utils.solver.deflation import resolve_space

            deflate = jnp.asarray(resolve_space(deflate, self, n_full, A=K, who="fem.eigs(deflate=...)"))
            if restrict is not None:
                deflate = jax.vmap(restrict, in_axes=1, out_axes=1)(deflate)
        # the real-equivalent block doubles every complex mode, so ask for 2k and thin afterwards
        _k_solve = 2 * k if _cn is not None else k
        _finish = (
            (lambda lam, X: _thin_real_equivalent_pairs(lam, X, _cn)) if _cn is not None else (lambda lam, X: (lam, X))
        )
        solver = _solve.eigs(
            k=_k_solve,
            which=which,
            sigma=sigma,
            linear=linear,
            precond=precond,
            tol=tol,
            maxiter=maxiter,
            X0=X0,
            deflate=deflate,
        )
        if restrict is None:
            return _finish(*solver(K, M))

        if sigma is not None:
            # Shift-invert factorizes K − σM, so the constrained pencil must be ASSEMBLED in the
            # reduced space — sparsely, via the same triplet-remap the periodic solve reduction uses
            # (a Dirichlet elimination is a selection P, a periodic tie its own P). The matvec-only
            # reduction below cannot serve here: there is nothing to factorize.
            import jax.experimental.sparse as jsparse

            from .utils.solver.fem_utils import reduce_matrix, reduce_matrix_periodic

            if _kind == "periodic":
                _per = _eigs_periodic(self)
                K_red, M_red = reduce_matrix_periodic(_per, K), reduce_matrix_periodic(_per, M)
            else:  # dirichlet: the free-DOF selection P as a BCOO, reduced by the sparse remap
                free = jnp.asarray(sorted(set(range(n_full)) - set(_dir_dofs)), dtype=jnp.int32)
                P = jsparse.BCOO(
                    (jnp.ones(n_red, dtype=K.dtype), jnp.stack([free, jnp.arange(n_red)], axis=1)),
                    shape=(n_full, n_red),
                )
                K_red, M_red = reduce_matrix(P, K, is_selection=True), reduce_matrix(P, M, is_selection=True)
            lam, Xr = solver(K_red, M_red)
            return _finish(lam, jax.vmap(prolong, in_axes=1, out_axes=1)(Xr))

        # Reduced pencil (PᵀKP) x̂ = λ (PᵀMP) x̂ as MATVECS — never assembled, so this composes with the
        # matrix-free LOBPCG path and never densifies a big operator just to drop some rows.
        Kop, Mop = LinearOperator(K), LinearOperator(M)

        def _red_diag_fn(A_raw):
            # diag(PᵀAP) for the diagonal-reading preconditioners (jacobi): a Dirichlet elimination is
            # a SELECTION, so it is a gather of A's diagonal at the free DOFs; a periodic tie's diag
            # comes from one sparse triplet-remap of the reduction (the operator itself stays
            # matvec-only — only its diagonal is ever formed). Without this, `precond=jacobi()` on a
            # constrained pencil died on `diag()` of a matvec-only operator — a hole the eigs
            # idempotency fix exposed (the repeat call used to skip the reduction entirely, so the
            # "reduced" LOBPCG quietly ran the FULL pencil and never asked for this diagonal).
            from .utils.solver.fem_utils import reduce_matrix_periodic
            from .utils.solver.linear import matrix_diagonal

            if _kind == "dirichlet":
                _free = jnp.asarray(sorted(set(range(n_full)) - {int(dof) for dof, _v in _pairs}), dtype=jnp.int32)
                return lambda: matrix_diagonal(A_raw)[_free]
            return lambda: matrix_diagonal(reduce_matrix_periodic(_eigs_periodic(self), A_raw))

        def red(op, A_raw):
            mv = lambda v: restrict(op.mv(prolong(v)))  # noqa: E731
            # `dense_fn` only fires on the small-problem dense path, which materializes anyway; the
            # LOBPCG path never calls it and so never builds the reduced matrix.
            return LinearOperator.from_matvec(
                mv,
                shape=(n_red, n_red),
                diag_fn=_red_diag_fn(A_raw),
                dense_fn=lambda: jax.vmap(mv, in_axes=1, out_axes=1)(jnp.eye(n_red)),
            )

        lam, Xr = solver(red(Kop, K), red(Mop, M))
        return _finish(lam, jax.vmap(prolong, in_axes=1, out_axes=1)(Xr))  # modes back on the full mesh

    def _eigs_contour(self, mass, spec, *, tol=None, maxiter=None):
        """Beyn contour integration on this fem's pencil; see :func:`jno.solve.contour`.

        A complex form (which a Bloch tie makes, since ``u(A) - c*u(B)`` with ``c != 1`` is a
        complex relation) is solved on the **complex n-space pencil built from the Re/Im legs**, not
        on the fused real-equivalent ``2n`` block the other paths use. That is not a detail: the
        realified block carries every eigenvalue TWICE, and Beyn resolves each artificial pair as two
        nearby simple values. Measured on a Bloch-tied photonic-crystal cell, the realified route
        gave 1.2e-03 relative where the complex one gives 1.0e-05, at half the system size.
        """
        from .utils.solver.eigen import contour_geneigh
        from .utils.solver.fem_utils import prolong_periodic, reduce_vector_periodic
        from .utils.solver.solver_api import LinearOperator

        _pairs = list(getattr(self.domain, "_fem_native_dirichlet_pairs", None) or [])
        _dir = sorted({int(dof) for dof, _v in _pairs})
        mass_fem = fem(list(mass))
        M_raw = mass_fem.operator[0]
        self.domain._fem_native_dirichlet_pairs = _pairs  # the mass assembly clears the stash

        cn = self._complex_n
        if cn is not None:
            (A_r, _br), (A_i, _bi) = self._complex_legs
            K_raw = _complex_operator(A_r, A_i)  # the n-space complex operator
        else:
            K_raw = self.operator[0]
        Kop, Mop = LinearOperator(K_raw), LinearOperator(M_raw)
        n_full = int(Kop.shape[0])

        per = self._periodic
        if per is not None:
            restrict = lambda w: jnp.asarray(reduce_vector_periodic(per, w, conj=True))  # noqa: E731
            prolong = lambda v: jnp.asarray(prolong_periodic(per, v))  # noqa: E731
            n_red = int(jnp.shape(restrict(jnp.zeros(n_full, dtype=jnp.complex128)))[0])
        elif _dir:
            free = jnp.asarray(sorted(set(range(n_full)) - set(_dir)), dtype=jnp.int32)
            restrict = lambda w: w[free]  # noqa: E731
            prolong = lambda v: jnp.zeros(n_full, v.dtype).at[free].set(v)  # noqa: E731
            n_red = int(free.shape[0])
        else:
            restrict = prolong = None
            n_red = n_full

        if restrict is None:
            Kr, Mr = Kop, Mop
        else:
            red = lambda op: LinearOperator.from_matvec(  # noqa: E731
                lambda v: restrict(op.mv(prolong(v))), shape=(n_red, n_red)
            )
            Kr, Mr = red(Kop), red(Mop)

        lam, Xr = contour_geneigh(
            Kr,
            Mr,
            centre=spec.centre,
            radius=spec.radius,
            points=spec.points,
            probes=spec.probes,
            rank=spec.rank,
            tol=spec.tol if tol is None else float(tol),
            maxiter=spec.maxiter if maxiter is None else int(maxiter),
            seed=spec.seed,
        )
        if restrict is None:
            return lam, Xr
        return lam, jax.vmap(prolong, in_axes=1, out_axes=1)(Xr)

    # -- domain-decomposition coupling (`jno.core([...])`): the region this subdomain owns + a pinned solve --
    def _dd_region(self):
        # The weak-form coordinates are retagged for quadrature, so read the region from `classification`
        # (`"volume@A"`), which `_region_and_support` already resolved correctly.
        src = getattr(self.domain, "_source_regions", {}) or {}
        regions = {
            cl.split("@", 1)[1]
            for cl in (self.classification or [])
            if isinstance(cl, str) and "@" in cl and cl.split("@", 1)[1] in src
        }
        return (next(iter(regions)), src[next(iter(regions))]) if len(regions) == 1 else (None, None)

    @property
    def region(self):
        """The named sub-region this FEM problem owns (from its weak-form coordinates), or ``None``."""
        return self._dd_region()[0]

    @property
    def region_geometry(self):
        """The shapely geometry of :attr:`region`, or ``None`` — used by ``jno.core([...])`` coupling."""
        return self._dd_region()[1]

    def _refresh_attachments(self):
        """Re-assemble if a property these terms read was re-attached since the last assembly.

        ``d.<prop>`` reads plain values from the domain when the terms are lowered, so rebuilding from the
        stored terms picks up the new value; the mesh and anything built on it (an enclosure's view
        factors) are not touched. A property whose value is an expression was captured when the term was
        written and cannot be re-read: that refuses instead of solving with the old value."""
        watch = self.__dict__.get("_attach_watch")
        if not watch:
            return
        changed = [(p, live) for dom, p, v, live in watch if (dom.__dict__.get("_attach_versions") or {}).get(p, 0) != v]
        if not changed:
            return
        frozen = sorted({p for p, live in changed if not live})
        if frozen:
            raise ValueError(
                f"jno.fem: {frozen[0]!r} was re-attached after this fem was built, but its value is an "
                f"expression, which the terms captured when they were written, so the new value cannot reach "
                f"this fem. Build a new one after the attach: jno.fem([...])."
            )
        new = fem(self._constraints, **self.__dict__.get("_rebuild_kwargs", self._fem_kwargs))
        self.__dict__.update(new.__dict__)
        from .utils.logger import get_logger

        names = ", ".join(repr(p) for p in sorted({p for p, _ in changed}))
        get_logger().info(f"jno.fem: re-assembled, since domain.attach changed {names} after the last assembly.")

    def _as_whole_mesh(self):
        """Rebuild this region-tagged FEM with WHOLE-MESH assembly (no ``RegionMask``) while keeping its
        region label. A region-local matrix can't reconcile an overlapping-Schwarz band (its artificial
        boundary reaches no neighbour cells), so the overlap driver swaps in this whole-mesh rebuild. One
        extra assemble + factorization, reused across every iteration — cheap next to the Schwarz loop."""
        if not getattr(self, "_constraints", None):
            return self
        return fem(self._constraints, _dd_overlap=True, **(getattr(self, "_fem_kwargs", None) or {}))

    def pinned_solver(self, node_ids):
        """A reusable ``f(values) -> field`` that solves the linear system with ``node_ids`` pinned to
        ``values`` (row-replacement) — the interface Dirichlet data a coupled Schwarz step supplies. The
        (fixed) matrix is prefactored once; each iteration only re-solves against a new right-hand side.
        The dense LU runs on the host (robust: the GPU ``cuSolver`` dense path can be flaky).

        Args:
            node_ids: the DOFs to pin.

        Returns:
            Callable: ``f(values) -> field``.
        """
        import numpy as _np
        import scipy.linalg as _sla

        a = _np.asarray(self.A).copy()
        b = _np.asarray(self.b).reshape(-1)
        pin = _np.asarray(node_ids, dtype=int)
        a[pin, :] = 0.0
        a[pin, pin] = 1.0  # row-replacement: pinned rows → identity (columns kept)
        lu = _sla.lu_factor(a)  # factor once; the interface pin only changes the RHS across iterations

        def solve(values):
            rhs = b.copy()
            rhs[pin] = _np.asarray(values).reshape(-1)
            return _sla.lu_solve(lu, rhs)

        return solve

    # -- nonlinear residual / Jacobian (steady and transient) --
    @property
    def residual(self):
        """Residual callable for a custom solver, returning a flat ``(n_dofs,)`` JAX array.

        Steady linear: ``residual(u)`` is ``A u - b`` (pass ``args=`` for a runtime-parametric form).
        Steady nonlinear: ``residual(u)``. Transient: ``residual(u, t)`` — the per-step semidiscrete
        residual (pass ``args=`` only for a runtime-parametric solve). Use ``fem.operator`` for the raw
        (unflattened) form.

        **Scoring a field this FEM did not produce.** The residual is the only thing that can say
        whether a field *not* obtained from ``fem.solve()`` — a reduced-basis answer, a coarse-mesh
        interpolant, a neural operator's prediction — actually satisfies this system, and it costs one
        sparse matvec against the ``O(N^3)`` of the solve it would certify::

            rel = jnp.linalg.norm(fem.residual(u_pred)) / jnp.linalg.norm(fem.b)

        That is exactly the check ``fem.solve(basis=...)`` already runs on itself (``fem.basis_residual``).
        It is a **certificate, not a bound**: a small residual does not bound the error without the
        operator's conditioning, and on an ill-conditioned system a plausible-looking residual can still
        hide a large error. It does reliably catch a field that is simply not a solution.

        The linear branch never densifies — ``A`` stays the assembled BCOO, so this is ``O(nnz)``.
        """
        self._refresh_attachments()
        if self._mode == "linear":

            def _linear_residual(u, args=None):
                A, b = self._op.evaluate(args) if isinstance(self._op, FemLinearSystem) else self._op
                return _as_flat(A @ _as_flat(u)) - _as_flat(b)

            return _linear_residual
        if self._mode == "nonlinear":
            r = self._op.residual
            return lambda u: _as_flat(r(u))
        if self._mode == "transient":
            return lambda u, t, args=None: _as_flat(self._op.residual(u, t, args or {}))
        raise AttributeError(f"FEM is {self._mode}; .residual is for a steady (linear or nonlinear) or transient problem.")

    def eval(self, term, u, *, args=None):
        """Read a term back at the solution ``u``. What comes out depends on the KIND of expression.

        A **weak term** (one carrying the test function) assembles to the free ``(n_dofs,)`` vector, with
        **no** essential elimination applied. An expression with **no** test function is an integrand — an
        energy or stress density — and reduces instead to the scalar ``∫ F dΩ`` over its region, which is
        how an objective (compliance, a volume fraction, a stress p-norm, a mechanism output) is written.
        The two are described in turn below; a list mixing them is refused, since they have no common
        return shape.

        **The weak term: a free residual.**

        This is the readout primitive. The conjugate quantity on a constrained region — **reaction
        force** in mechanics, **total heat flux** through a Dirichlet wall, **current** in
        electrostatics, **flow rate** in Darcy — is that vector summed over the region's DOFs::

            fem = jno.fem([mech, *bcs])
            u   = fem.solve()
            R   = fem.eval(mech, u)                       # internal force at every DOF
            Fy  = R[fem.region_dofs("top", component=1)].sum()   # reaction on the top edge

        It has to be a separate entry point because every solve path elimination-mutates the system it
        keeps: the linear route applies symmetric elimination (``A``/``b`` here have the constrained rows
        zeroed and a unit diagonal set), and Newton replaces those rows with ``u[d] - g``. Both are
        correct for solving and both return **exactly zero** at the DOFs a reaction readout is asking
        about — so reading it off ``fem.A``/``fem.b``/``fem.residual`` gives a plausible, silent zero.

        ``term`` is any weak term built from this domain's symbols; it does **not** have to be one of the
        terms this FEM was built from, so a diagnostic form — a sub-term, a different stress measure — can
        be assembled against an existing solution. On a transient problem a weak term is assembled at
        ``t = 0``; a state vector carries no rate, so a term with ``u.t`` is refused -- read the transient
        part as ``fem.M @ du_dt``.

        **The integrand: a domain integral.** Drop the test function and the same call returns a scalar::

            C = fem.eval(sig(u, rho) @ eps(u), sol, args=design)   # ∫ σ(u):ε(u) dΩ — the compliance
            V = fem.eval(rho, sol, args=design)                    # ∫ ρ dΩ — the material volume
            g = fem.eval(inner(u.bind(x=xo, y=yo), e), sol)        # ∮ u·e ds — a mechanism's output

        It integrates on **the quadrature the operator was assembled with**, so
        ``fem.eval(a(u,u), sol) == sol @ fem.eval(a(u,phi), sol)`` exactly — the same rule on both sides,
        rather than a difference nothing would report. Differentiable in the solution, in the runtime
        parameters, and in the mesh coordinates (``∂/∂X`` flows through ``|det J|`` and the facet area
        element), which is what a deformable-mesh design problem needs.

        The region is read off the expression's coordinate Variables exactly as for a weak term, so a
        boundary integrand is spelled by binding the field to that region's coordinates; a term naming two
        regions is refused, because an integral has one measure. Narrower in scope than the weak path: steady
        problems only -- on a native-Lagrange form the whole volume and tagged boundary regions, on a
        non-nodal form the whole volume (below). Where it is unavailable, ``sum(fem.eval(F * phi, u))`` is the same integral — a Lagrange basis is a
        partition of unity.

        On a **non-nodal** form (N1E / N2E / RT / DG, alone or mixed with Lagrange) the test-free integrand is
        integrated over the whole volume, real or complex, with coefficient fields of any space — e.g. the
        current through an impressed field ``E`` of an eddy-current form,
        ``I = (sigma * inner(E - 1j*w*A, E)).integrate(fem)``. Boundary integrands are not wired there.
        """
        self._refresh_attachments()
        return self._eval_at(term, u, 0.0, args=args)

    def _eval_at(self, term, u, t_eval, *, args=None):
        """:meth:`eval` at time ``t_eval``. A transient remesh criterion needs it: one that reads the time -- a
        moving heat source, a switch-on -- would otherwise be marked as it stood at ``t = 0`` at every
        remesh. Private because the adaptive driver is its only caller; ``eval`` is this at ``t = 0``.
        Not named ``t``: the term loop below binds ``t``, and the time would silently become a term.
        """
        from .utils.solver.solver_helper import contains_node_type

        terms = _lower_unknowns(list(term) if isinstance(term, (list, tuple)) else [term])
        bares = [getattr(t, "expr", t) for t in terms]
        weak = [contains_node_type(b, TestFunction) for b in bares]
        if any(weak) and not all(weak):
            raise ValueError(
                "fem.eval: every entry must be the same kind — either all WEAK TERMS (each carrying the "
                "test function, assembling to one value per DOF) or all TEST-FREE integrands (each "
                "integrating to a scalar). The two reduce differently, so a mixed list has no single "
                "return shape."
            )
        if not any(weak):
            return self._eval_functional(terms, bares, u, args)

        factory = getattr(self, "_term_residual_factory", None)
        if factory is None:
            raise NotImplementedError(
                "fem.eval: this problem was not assembled through the native Lagrange assembler, which is "
                "the only route that publishes a free (pre-Dirichlet) residual. Not wired for: non-nodal "
                "(Argyris/Morley/edge) elements, 1-D, and the VPINN path."
            )
        # `bares` is every entry; the weak path additionally splits it by measure, so the volume
        # bucket needs its own name rather than shadowing it -- `_eval_functional` above is handed
        # the full list.
        vol_bares: list = []
        b_bares: dict = {}
        for t, bare in zip(terms, bares):
            support, region = _region_and_support(t, self.domain)
            # Surface terms are bucketed per region and handed to the factory's own `bterms` channel --
            # the same one the front-end fills at build time. This used to refuse outright, on the
            # reading that the bucketing was unavailable here; it is not, it just was not passed. So a
            # SURFACE readout (a Robin/impedance flux, a traction on a tagged wall) assembles like any
            # other, and the facet normals it integrates against move with the mesh coordinates.
            if support != "volume" and not getattr(self, "_has_facet_tables", False):
                raise NotImplementedError(
                    f"fem.eval: this term lives on boundary region {region!r}, but this problem's facet "
                    "quadrature tables were never built -- they are tabulated at BUILD time, and only "
                    "when the form itself carries at least one surface term. Include the surface term "
                    "in the jno.fem([...]) term list (a Neumann/Robin flux, a slip condition), or read "
                    "the quantity as a volume term."
                )
            # Point its coordinates at the quadrature pool, as the build does with its own terms: a region
            # variable asked for again (`d.variable("top")` a second time) is a new object still tagged with
            # the region, and would otherwise be read at the region's sample points instead of the quadrature's.
            _retag_coords_for_quadrature(t, support, region)
            (vol_bares.append(bare) if support == "volume" else b_bares.setdefault(region, []).append(bare))
        return _as_flat(factory(vol_bares, b_bares or None)(jnp.asarray(u).reshape(-1), t_eval, args))

    def _eval_functional(self, terms, bares, u, args):
        """``∫ F dΩ`` / ``∮ F ds`` for the test-free entries of :meth:`eval` — see its docstring.

        Each entry is routed to the volume or the boundary bucket by the same region classifier the weak
        form uses, then integrated on the SAME quadrature the operator was assembled with. That is what
        makes ``∫ σ(u):ε(u) dΩ`` equal ``u·fem.eval(a(u,φ), u)`` exactly, instead of to within a
        quadrature error nothing would report."""
        return jnp.asarray(self._functional_fn(terms, bares)(jnp.asarray(u).reshape(-1), 0.0, args)).reshape(())

    def _integral_node(self, expr, solver=None):
        """``expr.integrate(fem)`` — the traced form of the scalar :meth:`eval` returns eagerly.

        This is the objective/constraint entry point: the returned node is a scalar, so it drops straight
        into ``jno.core([...])`` as a loss or inside ``jno.le(...)`` as a constraint, and it is
        differentiable in the design parameters and the mesh coordinates through the solve it depends on.

        Built as a plain ``FunctionCall`` over ``[solution, *runtime parameters]`` rather than as an
        ``Integral`` node, and deliberately. An ``Integral`` whose target holds a trial symbol is marked
        weak by its own constructor, and ``jno.core`` then hands anything so marked to the VPINN
        assembler, which has no test function to work with here; the trial symbol also has no evaluator
        handler of its own. Assembling through the FEM kernel instead keeps the expression where it
        already means something, and the node's arguments state the real data dependencies -- which is
        what makes the gradient right.
        """
        from .trace import FunctionCall
        from .utils.solver.parametric_helpers import _collect_runtime_parameter_exprs

        expr = _lower_unknowns(expr)  # a `domain.unknown()` field is the trial here, not a coefficient
        bare = getattr(expr, "expr", expr)
        op = getattr(self, "operator", None)
        declared = dict(getattr(op, "runtime_parameter_exprs", None) or {})

        # A parameter the FORM never declared has no slot in the assembled kernel's per-cell pack, so it
        # would read a placeholder rather than its value. Name it instead of integrating a silent zero.
        used: dict = {}
        _collect_runtime_parameter_exprs(bare, used)
        undeclared = [n for n in used if n not in declared]
        if undeclared:
            raise ValueError(
                f"expr.integrate(fem): the integrand uses parameter(s) {sorted(undeclared)} that the weak "
                "form does not, so the assembler has no slot for them and they would not reach the "
                "kernel. Use a parameter the form declares, or fold it in outside the integral."
            )

        fn = self._functional_fn([expr], [bare])  # host side: classify the measure, retag, build once
        names = list(declared)
        params = [declared[n] for n in names]
        sol = self._functional_solution(solver)

        def _run(u, *vals):
            return jnp.asarray(fn(jnp.asarray(u).reshape(-1), 0.0, dict(zip(names, vals)))).reshape(())

        from .utils.solver.parametric_helpers import mark_global_scalar

        node = FunctionCall(_run, [sol, *params], name="fem_integral")
        node._per_evaluation = True  # a scalar of the parameters: evaluated once per evaluation
        # one number per solve: usable as another FEM's coefficient, read once rather than per point
        return mark_global_scalar(node, f"__fem_integral_{id(expr)}")

    def _functional_solution(self, solver=None):
        """The one solve every functional over this system shares.

        Memoised on purpose: ``solve()`` builds a NEW node on each call and CSE keys unrecognised nodes by
        identity, so an objective and three constraints written as four integrals would otherwise solve
        the same system four times per step.

        ``solver`` is the slot spec from ``expr.integrate(fem, solver=...)``. Because the solve is
        SHARED, the choice belongs to the system rather than to any one integral -- so the first
        functional fixes it and a later, different one is refused rather than silently ignored, which
        is what would otherwise happen to a constraint that asked for a backend the objective had
        already settled.
        """
        sol = getattr(self, "_functional_sol", None)
        if sol is not None:
            prev = getattr(self, "_functional_solver", None)
            if solver is not None and prev is not solver:
                raise ValueError(
                    "expr.integrate(fem, solver=...): every functional over one `fem` shares a single "
                    f"solve, and this one is already {'set to another spec' if prev is not None else 'using the default solver'}"
                    ". Pass the same solver to the first integral over this system (or to none of "
                    "them), rather than per-integral."
                )
            return sol
        self._functional_solver = solver
        from .utils.solver.solver_api import LinearSolver

        if solver is None:
            sol = self.solve()
        elif isinstance(solver, LinearSolver):  # a `jno.solve.*` spec fills the linear slot, with this FEM as context
            sol = self.solve(linear=solver)
        else:
            sol = self.solve(solver)
        self._functional_sol = sol
        return sol

    def _functional_fn(self, terms, bares):
        """Classify each test-free entry onto its measure and return ``f(u_flat, t, args) -> ()``.

        Split out of :meth:`_eval_functional` because it is the HOST-SIDE half — region classification and
        the coordinate retag are done once, here, so the traced route (``expr.integrate(fem)``) can build
        the callable at graph-construction time and call it per evaluation."""
        factory = getattr(self, "_term_functional_factory", None)
        if factory is None:
            raise NotImplementedError(
                "fem.eval: a test-free integrand is integrated on STEADY problems of the native Lagrange "
                "and the non-nodal assemblers, which publish the functional. Not wired for: transient, "
                "1-D, and the VPINN path. On a Lagrange form, assemble the equivalent weak term `F * phi` "
                "and sum it instead — a Lagrange basis is a partition of unity, so that is the same integral."
            )
        vol, surf = [], {}
        for t, bare in zip(terms, bares):
            support, region = _region_and_support(t, self.domain, integrand=True)
            if support == "volume":
                if region != "volume":
                    raise NotImplementedError(
                        f"fem.eval: a functional restricted to the sub-region {region!r} is not wired yet "
                        "— only the whole volume and tagged boundary regions are. Integrate over the "
                        "whole domain against a region mask instead."
                    )
                _retag_coords_for_quadrature(t, "volume", region)
                vol.append(bare)
            elif support == "boundary":
                _retag_coords_for_quadrature(t, "boundary", region)
                surf.setdefault(region, []).append(bare)
            else:
                raise NotImplementedError(
                    f"fem.eval: an integrand on support {support!r} is not an integral over the mesh; "
                    "only the volume and tagged boundary regions are."
                )
        return factory(vol, surf or None)

    def region_dofs(self, region, *, field=0, component=None):
        """Global DOF indices of a tagged region — the companion to :meth:`eval`.

        ``field`` selects the block (a trial symbol or an index, resolved by :meth:`block_index`);
        ``component`` picks one component of a vector field (``None`` = all of them). Returns a plain
        ``numpy`` int array, so it indexes a solution or a residual directly.
        """

        idx = field if isinstance(field, int) else self.block_index(field)
        pts = self.field_points
        if pts is None:
            raise NotImplementedError("fem.region_dofs: this assembly route does not expose DOF coordinates.")
        pts_f = np.asarray(pts[idx])
        mask = self.domain.tag_node_mask(region, pts_f)
        if mask is None:
            known = sorted(getattr(self.domain, "_boundary_regions", {}) or {})
            raise KeyError(f"fem.region_dofs: unknown region {region!r}. Tagged regions: {known}")
        nodes = np.flatnonzero(np.asarray(mask))
        if nodes.size == 0:
            raise ValueError(
                f"fem.region_dofs: region {region!r} matched no DOF node of field {idx}. A tag tolerance "
                "finer than the mesh, or a region on a different field's nodes, is the usual cause."
            )
        offs = self.offsets
        vec = int(self._field_vec(idx))
        base = int(offs[idx]) if offs is not None else 0
        comps = range(vec) if component is None else [int(component)]
        return np.concatenate([base + nodes * vec + c for c in comps])

    _MESHIO_CELLS = {
        (1, 2): "line", (1, 3): "line3",
        (2, 3): "triangle", (2, 6): "triangle6", (2, 4): "quad", (2, 8): "quad8", (2, 9): "quad9",
        (3, 4): "tetra", (3, 10): "tetra10", (3, 8): "hexahedron", (3, 20): "hexahedron20", (3, 27): "hexahedron27",
    }  # fmt: skip

    def _solution_layout(self):
        """``((name, ((start, stop), ...), shape), ...)``: each field's slice(s) of the DOF vector (two for a complex
        field's real halves) and its shape per node (``()`` for a constant unknown's value)."""
        offs = list(self.offsets) if self.offsets is not None else None
        keys = list(getattr(self, "_block_field_keys", None) or getattr(self, "_trial_field_keys", None) or [])
        if offs is None or not keys:
            return None
        names = _field_names(self._constraints or [])
        trials = {}
        for c in self._constraints or []:
            for n in _walk(_bare(c)):
                if isinstance(n, TrialFunction):
                    trials.setdefault(getattr(n, "field_key", n.op_id), n)
        out = {}
        for i, k in enumerate(keys[: len(offs) - 1]):
            t = trials.get(k)
            vs = tuple(getattr(t, "value_shape", ()) or ())
            shape = vs if getattr(t, "_is_constant", False) else (-1,) + vs
            out[names.get(k, str(k))] = ([(int(offs[i]), int(offs[i + 1]))], shape)
        for nm in [n for n in out if n.endswith("_re") and n[:-3] + "_im" in out]:
            (re, shape), (im, _) = out.pop(nm), out.pop(nm[:-3] + "_im")
            out[nm[:-3]] = (re + im, shape)
        return tuple((nm, tuple(parts), shape) for nm, (parts, shape) in out.items()), int(offs[-1])

    def _as_solution(self, out):
        """``out`` as a :class:`Solution` when it is this problem's DOF vector (or a trajectory of them); anything
        else (a deferred trace node, an adaptive trajectory, a coupled solve's own object) is returned as it is."""
        if isinstance(out, Solution) or not (isinstance(out, (jax.Array, np.ndarray)) and out.ndim >= 1):
            return out
        lay = self._solution_layout()
        if lay is None or int(out.shape[-1]) != lay[1]:
            return out
        return Solution(out, lay[0])

    def _initialized_x0(self):
        """The starting point from the fields' ``.initialize(value)`` (zero where a field has none), or None when no
        field of a steady problem is initialized. A number fills its field (or one value per component), a nodal
        array is taken as it is, and a formula of the coordinates is evaluated at the field's DOF nodes."""
        if self._mode not in ("linear", "nonlinear", "complex") or getattr(self.domain, "_is_time_dependent", False):
            return None  # a time-dependent form: initialize is its initial state, built in by jno.fem
        trials = {}
        for c in self._constraints or []:
            for nd in _walk(_bare(c)):
                if isinstance(nd, TrialFunction) and "_initial" in nd.__dict__:
                    trials.setdefault(getattr(nd, "field_key", nd.op_id), nd)
        if not trials:
            return None
        offs = list(self.offsets) if self.offsets is not None else None
        keys = list(getattr(self, "_block_field_keys", None) or getattr(self, "_trial_field_keys", None) or [])
        if offs is None or len(keys) < len(offs) - 1:
            raise ValueError(
                "u.initialize: this problem's DOF layout per field is not known; pass the start to the solver."
            )
        points = None
        x = jnp.zeros((int(offs[-1]),))
        for i, k in enumerate(keys[: len(offs) - 1]):
            u = trials.get(k)
            if u is None:
                continue
            size, val = int(offs[i + 1] - offs[i]), u.__dict__["_initial"]
            ncomp = int(np.prod(getattr(u, "value_shape", ()) or (1,)))
            if isinstance(_bare(val), Placeholder):
                if getattr(u, "_is_constant", False):
                    raise ValueError(f"{u.name}.initialize: a constant unknown starts at a number, not a formula.")
                points = self.field_points if points is None else points
                if i >= len(points) or int(np.asarray(points[i]).shape[0]) * ncomp != size:
                    raise ValueError(
                        f"{u.name}.initialize: the DOF nodes of this field are not known here; give a nodal array."
                    )
                vals = jnp.asarray(_eval_value_node_at(_bare(val), jnp.asarray(points[i]))).reshape(-1)
            else:
                vals = jnp.asarray(val).reshape(-1)
            if jnp.iscomplexobj(vals):
                raise ValueError(f"{u.name}.initialize: a real field takes a real value (a complex field splits its own).")
            n_nodes = size // ncomp
            if vals.size == size:
                blk = vals
            elif vals.size == 1:
                blk = jnp.full((size,), vals[0])
            elif ncomp > 1 and vals.size == ncomp:
                blk = jnp.tile(vals, n_nodes)
            elif ncomp > 1 and vals.size == n_nodes:
                blk = jnp.repeat(vals, ncomp)
            else:
                raise ValueError(
                    f"{u.name}.initialize: {vals.size} values for a field of {size} DOFs; give a number, one value per "
                    "component, or one per DOF."
                )
            x = x.at[offs[i] : offs[i + 1]].set(blk.astype(x.dtype))
        return x

    def export(self, solution, save_path: str, *, file_format=None):
        """Write a solution to VTK (or any meshio format) — **one file per field**.

        ``d.export_vtk()`` writes geometry only; this writes the answer. Each field goes to its own file
        on its **own** point set, because a coupled problem's fields do not share one: Taylor-Hood
        velocity is P2 (vertices + edge midpoints) while its pressure is P1 (vertices only). Writing
        them together would mean interpolating one of them, and an exported field that is not the
        solution is worse than several files::

            u_h = fem.solve()
            fem.export(u_h, "runs/flow.vtu")      # -> runs/flow.v.vtu, runs/flow.p.vtu

        The per-field connectivity comes from the assembler's own tables
        (``domain._fem_native_assembly_cells_all``), so each file carries real cells rather than a point
        cloud, and a P2 field is written on quadratic elements rather than silently sampled at vertices.
        A single-field problem writes ``save_path`` unchanged. Returns the list of paths written.

        Vector fields are reshaped ``(n_nodes, vec)`` so a viewer reads them as vectors, not as
        interleaved scalars.

        Refused by name rather than guessed: a **transient trajectory** ``(n_steps, n_dofs)`` — pass one
        step, ``fem.export(traj[k], ...)`` — and a **complex** solution, where taking a part silently is
        exactly the kind of quiet choice that hides a wrong answer; pass ``sol.real`` / ``sol.imag``.

        Args:
            solution: one solution vector (a single step of a trajectory).
            save_path: the output path; a multi-field problem inserts the field name before the extension.
            file_format: a ``meshio`` format name; ``None`` infers it from the extension.

        Returns:
            list: the paths written.
        """
        import os

        import meshio

        arr = np.asarray(solution)
        if np.iscomplexobj(arr):
            raise ValueError(
                "fem.export: the solution is complex and no viewer format carries that. Export the part "
                "you mean explicitly -- `fem.export(sol.real, ...)` / `fem.export(sol.imag, ...)` -- or "
                "the magnitude, rather than having one picked for you."
            )
        if arr.ndim > 1:
            raise ValueError(
                f"fem.export: expected a single solution vector, got shape {tuple(arr.shape)}. A transient "
                "march returns a trajectory (n_steps, n_dofs); export one step, e.g. "
                "`fem.export(traj[-1], ...)`."
            )
        pts_all = self.field_points
        cells_all = getattr(self.domain, "_fem_native_assembly_cells_all", None)
        if pts_all is None or cells_all is None:
            raise NotImplementedError(
                "fem.export: this assembly route does not publish per-field DOF coordinates and "
                "connectivity, so a field cannot be placed on a mesh. The native Lagrange path does."
            )
        offs = self.offsets if self.offsets is not None else [0, int(arr.size)]
        if int(offs[-1]) != int(arr.size):
            raise ValueError(
                f"fem.export: the solution has {int(arr.size)} entries but this problem has {int(offs[-1])} "
                "DOFs. Pass the solve's own output, not a slice of it."
            )

        names = _field_names(self._constraints or [])
        # the assembler's field order -- what `offsets` indexes. `_trial_field_keys` is trace-walk
        # order and does not always agree (see `_finalize`).
        keys = list(getattr(self, "_block_field_keys", None) or getattr(self, "_trial_field_keys", None) or [])
        dim = int(self.domain.dimension)
        root, ext = os.path.splitext(save_path)
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

        written = []
        n_fields = len(offs) - 1
        for i in range(n_fields):
            pts_i = np.asarray(pts_all[i])[:, :dim]
            cells_i = np.asarray(cells_all[i])
            ctype = self._MESHIO_CELLS.get((dim, int(cells_i.shape[1])))
            if ctype is None:
                raise NotImplementedError(
                    f"fem.export: no meshio cell type for a {dim}-D element with {int(cells_i.shape[1])} "
                    "nodes. Export the mesh with `d.export_vtk()` and the field separately."
                )
            vec = int(self._field_vec(i))
            block = arr[int(offs[i]) : int(offs[i + 1])].reshape(-1, vec)
            nm = names.get(keys[i], f"field{i}") if i < len(keys) else f"field{i}"
            out = save_path if n_fields == 1 else f"{root}.{nm}{ext}"
            meshio.write(
                out,
                meshio.Mesh(points=pts_i, cells=[(ctype, cells_i)], point_data={nm: block}),
                file_format=file_format,
            )
            written.append(out)
        return written

    def _field_vec(self, idx):
        """Values stored per node in block ``idx`` (``n(n+1)/2`` for a symmetric ``n x n`` field)."""
        from .utils.solver.fem_utils import _value_shape_num_components

        vecs = getattr(self, "_block_vecs", None)
        if vecs and idx < len(vecs):
            return int(vecs[idx])
        return int(_value_shape_num_components(self._field_value_shape(idx)))

    def _field_value_shape(self, idx):
        """The ``value_shape`` of block ``idx`` — from the assembler's own field list."""
        shapes = getattr(self, "_block_value_shapes", None)
        if shapes and idx < len(shapes):
            return shapes[idx]
        return ()

    @property
    def tau_schedule(self):
        """The load-path τ values the last ``fem.solve(tau=...)`` actually stepped through (``None`` if
        no adaptive/explicit path has run).

        Pass it straight back as ``fem.solve(tau=fem.tau_schedule)`` to replay that schedule — which is
        how a *differentiable* run gets an adapted path, since the pilot that discovers one needs
        concrete values and a differentiable solve has only tracers."""
        s = getattr(self, "_tau_schedule", None)
        return None if s is None else np.asarray(s)

    # ---- box constraints (``u.bounds(lo, hi)``) -------------------------------------------------
    def _bounded_solve_fn(self, solve_fn):
        """Wrap a ``(residual_fn, u0) -> u`` solver so it root-finds the box's **min-map** instead.

        The KKT conditions of the box-constrained problem — ``R = 0`` strictly inside, ``R >= 0`` on
        ``lo``, ``R <= 0`` on ``hi`` — are exactly the zeros of

            Phi(u) = min( max( R(u), u - hi ), u - lo )

        the *natural residual* / min function of the box-constrained variational inequality (Facchinei &
        Pang, *Finite-Dimensional Variational Inequalities and Complementarity Problems*, Springer 2003,
        §1.5). ``Phi`` is semismooth rather than smooth, and Newton on it converges locally
        superlinearly (Qi & Sun, *A nonsmooth version of Newton's method*, Math. Programming 58, 1993).

        This needs no new solver: ``jax.linearize`` differentiates through ``min``/``max`` by selecting
        the active branch, which IS the semismooth Jacobian (the residual row where the constraint is
        inactive, an identity row where it is active), so the existing Newton-Krylov and sparse-direct
        drivers apply unchanged — and ``lax.custom_root`` differentiates the result on that same
        operator, which is the implicit-function theorem for the active set at the solution.

        **Sign convention.** ``Phi`` fixes the multiplier's sign from the residual's, so the weak form
        must be written in the standard variational orientation ``a(u,v) - L(v)`` (the gradient of an
        energy). Written with the opposite sign it states the *other* inequality. There is no way to
        detect this from the residual alone, so it is a documented convention, not a checked one."""

        def _prepare_residual(residual_fn, u0):
            """``(root_fn, start)`` — what the driver is actually handed for this warm start.

            Split out from ``_bounded`` so a caller that must *judge* the solve afterwards measures the
            same function the driver root-found. It matters: on an ACTIVE bound the bare residual is
            deliberately non-zero (it is the constraint's multiplier), so scoring a converged
            box-constrained solve against ``residual_fn`` reads a correct answer as a failure. Only
            ``Phi`` vanishes at the solution."""
            u0 = jnp.asarray(u0).reshape(-1)
            resolved = self._resolve_bounds_in(u0)
            if resolved is None:
                return residual_fn, u0
            lo, hi = resolved
            has_lo, has_hi = jnp.isfinite(lo), jnp.isfinite(hi)
            # Finite stand-ins under the `where`: an infinite bound would put +-inf into the arithmetic
            # (and its tangent) even on the branch that is discarded.
            lo_s = jnp.where(has_lo, lo, 0.0)
            hi_s = jnp.where(has_hi, hi, 0.0)

            def phi(u):
                u = jnp.asarray(u).reshape(-1)
                r = jnp.asarray(residual_fn(u)).reshape(-1)
                r = jnp.where(has_hi, jnp.maximum(r, u - hi_s), r)
                return jnp.where(has_lo, jnp.minimum(r, u - lo_s), r)

            # Start inside the box: the min-map is only informative on a feasible iterate, and a warm
            # start from the previous load step can sit exactly on the old bound.
            start = jnp.clip(u0, jnp.where(has_lo, lo, -jnp.inf), jnp.where(has_hi, hi, jnp.inf))
            return phi, start

        def _prepare_jacobian(residual_fn, jacobian_fn, u0):
            """``Phi``'s **semismooth** Jacobian: the residual row where the box is inactive, an identity
            row where it is active.

            ``jax.linearize`` derives exactly this by selecting the live branch of the ``min``/``max``,
            which is what makes the matrix-free driver work with no extra code. A driver that factorizes
            an ASSEMBLED tangent gets no such help — it is handed the bare ``R``'s Jacobian, which is the
            wrong operator for the constrained problem — so the same selection is applied to the matrix
            here. The active set is a function of the iterate, hence a traced mask rather than a DOF
            list, which is what :func:`bcoo_identity_rows` exists for."""
            resolved = self._resolve_bounds_in(u0)
            if resolved is None:
                return jacobian_fn
            from .utils.solver.fem_utils import bcoo_identity_rows

            lo, hi = resolved
            has_lo, has_hi = jnp.isfinite(lo), jnp.isfinite(hi)
            lo_s = jnp.where(has_lo, lo, 0.0)
            hi_s = jnp.where(has_hi, hi, 0.0)

            def jac(u):
                u = jnp.asarray(u).reshape(-1)
                r = jnp.asarray(residual_fn(u)).reshape(-1)
                # Which branch `phi` took, row by row — the `min` is applied to the `max`'s OUTPUT, so
                # the lower test reads `r1`, not `r`.
                r1 = jnp.where(has_hi, jnp.maximum(r, u - hi_s), r)
                active = (has_hi & ((u - hi_s) > r)) | (has_lo & ((u - lo_s) < r1))
                return bcoo_identity_rows(jacobian_fn(u), active)

            return jac

        def _box_projector(u0):
            """``u -> clip(u, lo, hi)`` for the declared boxes, or ``None`` if there are none.

            Handed to a driver that extrapolates past its own sub-solve (``staggered(over_relax>1)``):
            the sub-solve's answer is feasible by construction, a step BEYOND it need not be."""
            resolved = self._resolve_bounds_in(u0)
            if resolved is None:
                return None
            lo, hi = resolved
            return lambda u: jnp.clip(jnp.asarray(u).reshape(-1), lo, hi)

        def _bounded(residual_fn, u0, *, jacobian=None):
            root_fn, start = _prepare_residual(residual_fn, u0)
            if solve_fn is None:
                jac = _prepare_jacobian(residual_fn, jacobian, u0) if jacobian is not None else None
                return _default_newton(root_fn, start, jacobian=jac)
            extra = {}
            if jacobian is not None and getattr(solve_fn, "wants_jacobian", False):
                extra["jacobian"] = _prepare_jacobian(residual_fn, jacobian, u0)
            if getattr(solve_fn, "wants_project", False):
                extra["project"] = _box_projector(u0)
            return solve_fn(root_fn, start, **extra)

        _bounded.prepare_residual = _prepare_residual
        # Keep the wrapped driver's own flags visible THROUGH the wrapper: the caller decides whether to
        # assemble a tangent at all by reading `wants_jacobian`, and judges convergence by `tolerances`.
        for _attr in ("tolerances", "wants_jacobian", "wants_project"):
            if getattr(solve_fn, _attr, None) is not None:
                setattr(_bounded, _attr, getattr(solve_fn, _attr))
        if solve_fn is None:
            _bounded.wants_jacobian = True  # the default Newton runs on the assembled tangent when offered
        return _bounded

    def _resolve_bounds_in(self, u):
        """``(lo, hi)`` in the space ``u`` lives in, or ``None`` if there are no boxes.

        Usually the full DOF vector. A form with a periodic tie root-finds on the REDUCED unknowns
        ``u = P ũ``, so its box must be stated on ``ũ``: it is the full box restricted to the kept DOFs.
        That is exact, not an approximation — a tie that reaches here is a weight-1 selection and every
        eliminated DOF's bound equals the bound of the DOF it resolves to, both checked when the form is
        built (:func:`_check_bounds_under_reduction`). The full box is resolved at ``P ũ``, so a
        ``u.i(-1)`` bound still reads the previous step's full field."""
        u = jnp.asarray(u).reshape(-1)
        per = getattr(self, "_periodic", None)
        if per is None or u.shape[0] == int(self.dofs):
            return self._resolve_bounds(u)
        from .utils.solver.fem_utils import _periodic_blocks, prolong_periodic, restrict_state_periodic

        n_red = int(_periodic_blocks(per)[2][-1])
        if u.shape[0] != n_red:
            raise ValueError(
                f"jno.fem internal: a box-constrained solve was handed a state of size {u.shape[0]}, which "
                f"is neither the full DOF count {int(self.dofs)} nor the tie's reduced count {n_red}."
            )
        resolved = self._resolve_bounds(jnp.asarray(prolong_periodic(per, u)).reshape(-1))
        if resolved is None:
            return None
        lo, hi = resolved
        return restrict_state_periodic(per, lo), restrict_state_periodic(per, hi)

    def _resolve_bounds(self, u_warm):
        """``(lo, hi)`` over the whole DOF vector for the declared boxes, or ``None`` if there are none.

        Unbounded entries come back as ``-inf`` / ``+inf``, so an unconstrained DOF passes through the
        min-map untouched. ``u_warm`` is the solve's warm start; a ``field.i(-1)`` bound reads that
        field's block out of it, which on a ``domain(tau=...)`` march is the previous load step."""
        specs = getattr(self, "_bound_specs", None)
        if not specs:
            return None
        n = int(self.dofs)
        lo = jnp.full((n,), -jnp.inf, dtype=jnp.zeros(()).dtype)
        hi = jnp.full((n,), jnp.inf, dtype=lo.dtype)
        u_warm = jnp.asarray(u_warm).reshape(-1)
        for field_key, spec in specs.items():
            idx = self.block_index(spec.target)
            sl = self.blocks[idx] if self.blocks is not None else slice(0, n)
            width = int(sl.stop) - int(sl.start)
            for side, node in (("lo", spec.lo), ("hi", spec.hi)):
                if node is None:
                    continue
                vals = self._bound_side_values(node, idx, width, u_warm, sl, side, field_key)
                if side == "lo":
                    lo = lo.at[sl].set(vals)
                else:
                    hi = hi.at[sl].set(vals)
        return lo, hi

    def _bound_side_values(self, node, idx, width, u_warm, sl, side, own_key):
        """One side of a box, as a ``(width,)`` vector over that field's DOF block."""
        from .trace import HistoryRef, Placeholder

        if isinstance(node, (int, float, np.floating, np.integer)):
            return jnp.full((width,), float(node), dtype=u_warm.dtype)
        if isinstance(node, HistoryRef):
            # ``u.i(-1)``: the previous load step's values for this field — which is exactly the warm
            # start the march hands the solver. Only depth 1 means anything here; a deeper read would
            # need a DOF-space trajectory the solve does not carry.
            if int(node.offset) != -1:
                raise NotImplementedError(
                    f"jno.fem: `.bounds(...)` accepts `.i(-1)` (the previous load step) as the {side} bound; "
                    f"`.i({int(node.offset)})` would need a DOF-space history the solve does not carry."
                )
            if getattr(node.base, "field_key", None) != own_key:
                raise NotImplementedError(
                    "jno.fem: a `.i(-1)` bound must read the field it bounds — a cross-field history bound "
                    "is not wired (the two fields need not share a DOF layout)."
                )
            if not getattr(self.domain, "_is_pseudo_time", False):
                raise ValueError(
                    "jno.fem: `.bounds(..., u.i(-1), ...)` means *the previous load step*, so it needs a "
                    "pseudo-time load path — build the domain with `domain(tau=(start, end, n))`. On a plain "
                    "steady solve there is no previous step for the bound to refer to."
                )
            return u_warm[sl]
        if isinstance(node, Placeholder):
            # A coordinate expression: evaluated at this field's own DOF points, exactly as a
            # spatially-varying Dirichlet value is (the mesh is built, so this is one forward pass).
            pts = np.asarray(self.field_points[idx])
            vals = jnp.reshape(jnp.asarray(_eval_value_node_at(node, pts)), (-1,))
            vec = max(1, width // max(1, int(pts.shape[0])))
            if vals.shape[0] * vec != width:
                raise ValueError(
                    f"jno.fem: the {side} bound expression produced {vals.shape[0]} values for a field with "
                    f"{pts.shape[0]} DOF nodes — a bound must be a scalar function of the coordinates."
                )
            return jnp.repeat(vals, vec) if vec > 1 else vals
        raise TypeError(
            f"jno.fem: the {side} of `.bounds(...)` must be a number, a coordinate expression, or `u.i(-1)`; "
            f"got {type(node).__name__}."
        )

    @property
    def jacobian(self):
        """Jacobian callable for a custom solver, returning a dense ``(n_dofs, n_dofs)`` JAX
        array — ``jacobian(u)`` (steady nonlinear) or ``jacobian(u, t)`` (transient). Use
        ``fem.operator`` for the raw sparse (BCOO) form on large problems."""
        self._refresh_attachments()
        if self._mode == "nonlinear":
            j = self._op.jacobian
            return lambda u: _as_dense(j(u))
        if self._mode == "transient":
            return lambda u, t, args=None: _as_dense(self._op.jacobian(u, t, args or {}))
        raise AttributeError(f"FEM is {self._mode}; .jacobian is for a steady-nonlinear or transient problem.")

    # -- transient (semidiscrete: M u_dot + ... ; integration window from the domain) --
    @property
    def M(self):
        """Dense ``(n_dofs, n_dofs)`` mass matrix of the semidiscrete transient system
        (use ``fem.operator`` for the raw sparse form on large problems)."""
        if self._mode != "transient":
            raise AttributeError("FEM is steady; .M (mass matrix) is only for a transient problem.")
        # the nonlinear-transient route carries the mass as a callable (the ``.M`` attribute is
        # unset); evaluate it once at t0 -- the mass is constant in the standard ``u_t * v`` form.
        M = self._op.M
        if M is None and getattr(self._op, "mass_residual", None) is not None:
            raise AttributeError(
                "FEM has a STATE-DEPENDENT (nonlinear) mass ``c(u)·u_t``: there is no single mass matrix "
                "(the mass M(u) varies with the solution). Its per-step action is assembled inside the "
                "solve; use ``fem.solve()`` to march it, not ``fem.M``."
            )
        if M is None:
            M = self._op.mass(self.t0, {})
        return _as_dense(M)

    @property
    def state0(self):
        """Initial nodal state as a flat ``(n_dofs,)`` JAX array (from the `u(initial) - u0`
        residual, else zeros)."""
        if self._mode != "transient":
            raise AttributeError("FEM is steady; .state0 is only for a transient problem.")
        return _as_flat(self._op.state0)

    def _time_block(self):
        """The (real) SemidiscreteTimeBlock carrying the integration window (a complex transient is
        fused into one such block over the stacked ``[Re; Im]`` state, so this needs no special case)."""
        return self._op

    @property
    def t0(self):
        """Start time of a transient problem (``None`` if steady)."""
        return self._time_block().t0 if self.is_transient else None

    @property
    def t1(self):
        """End time of a transient problem (``None`` if steady)."""
        return self._time_block().t1 if self.is_transient else None

    @property
    def dt(self):
        """Time step of a transient problem (``None`` if steady)."""
        return self._time_block().dt if self.is_transient else None

    @property
    def dofs(self) -> Optional[int]:
        """Total number of degrees of freedom (``None`` when not yet known)."""
        if self._mode == "linear" and self._b is not None:
            return int(jnp.asarray(self._b).reshape(-1).shape[0])
        if self._mode == "nonlinear":
            size = getattr(self._op, "size", None)
            if size is not None:
                return int(size)
        if self.is_transient:
            tb = self._time_block()
            if getattr(tb, "state0", None) is not None:
                return int(jnp.asarray(tb.state0).reshape(-1).shape[0])
            if getattr(tb, "M", None) is not None:
                return int(tb.M.shape[0])  # BCOO or dense — both expose .shape
        prob = self.problem
        return int(prob.num_total_dofs_all_vars) if prob is not None else None

    def __repr__(self) -> str:
        kind = (
            self._mode if self._mode != "transient" else ("transient-linear" if self.is_linear else "transient-nonlinear")
        )
        return f"FEM({kind}, dofs={self.dofs}, terms={self.classification})"


# ---------------------------------------------------------------------------
# periodic ties:  u(A) - u(B)  (same trial, two boundary regions)
# ---------------------------------------------------------------------------
def _periodic_tie_spec(constraint: Any, domain: Any) -> Optional[Tuple[str, str, Optional[int], Any]]:
    """Recognise a **periodic tie** ``u(A) - u(B)`` and return ``(main_tag, secondary_tag, comp,
    field_key)``; ``None`` for any non-tie constraint.

    The two regions are carried on the constraint's ``_periodic_tie`` attribute, stamped by the trace
    layer when it builds ``u(A) - u(B)`` (the only point where each side's region survives — the
    ``BinaryOp`` discards the per-side bound views). ``self`` (the left operand) is the eliminated
    secondary; ``other`` (right) is the retained main — the relation ``u(A)=u(B)`` is symmetric.
    """
    tie = getattr(constraint, "_periodic_tie", None)
    if tie is None:
        return None
    # The trace stamps `_periodic_tie` on *any* trial-trial combination with clashing coords. A valid
    # tie is `u(A) - u(B)` (plain periodic) or `u(A) - c*u(B)` with a constant scalar `c` (Bloch /
    # quasi-periodic, `c = e^{i k·L}`). Reject the rest loudly (e.g. `u(A)+u(B)` anti-periodic).
    bare = _bare(constraint)
    phase = _tie_phase(bare)
    if phase is None:
        raise ValueError(
            "jno.fem: a periodic tie must be `u(A) - u(B)` (periodic) or `u(A) - c*u(B)` with a constant "
            "scalar `c` (Bloch/quasi-periodic). Anti-periodic (`+`) or non-scalar relations are not supported."
        )
    secondary_tag, main_tag = tie
    breg = getattr(domain, "_boundary_regions", {})
    if not (isinstance(secondary_tag, str) and isinstance(main_tag, str)):
        return None
    if secondary_tag == main_tag or secondary_tag not in breg or main_tag not in breg:
        raise ValueError(
            f"jno.fem: a periodic tie `u(A) - u(B)` must connect two distinct boundary regions; "
            f"got {secondary_tag!r} and {main_tag!r} (known boundary tags: {sorted(breg)})."
        )
    return (main_tag, secondary_tag, None, _field_key_of(constraint), phase)


def _ref_interior_facet_dofs(
    ref_pts: np.ndarray, fv: np.ndarray, dim: int, tol: float = 1e-9, ncorner_override: int = 0
) -> List[int]:
    """Local DOF ids on the facet spanned by reference vertices ``fv`` (beyond the facet's own vertices),
    **ordered** to match the periodic interpolation convention: the interior nodes of each facet edge in
    cyclic order (each edge's nodes sorted by position), then the face-interior nodes (3D). For P1/P2 this
    reproduces the legacy facet layout exactly -- 2D ``[.. , mid_ab]``, 3D ``[.. , mid_ab, mid_bc, mid_ca]``
    -- which ``_periodic_facet_weights`` relies on; higher orders extend it (per-edge nodes by position)."""
    # Element vertex DOFs come first (a basix guarantee on every cell), but HOW MANY depends on the
    # cell: dim+1 for a simplex, 2^dim for a tensor-product cell. Taking dim+1 on a quadrilateral
    # would treat its fourth corner as a higher-order candidate and match it onto an edge.
    ncorner = int(ncorner_override) if ncorner_override else dim + 1
    cand = list(range(ncorner, len(ref_pts)))
    # The facet's own edges, walked cyclically. A 2-D facet is a single edge; a 3-D facet is a
    # triangle (3 edges) or -- on a hexahedron -- a QUADRILATERAL (4). `fv` arrives in perimeter
    # order, so the cycle is simply consecutive pairs.
    nfv = len(fv)
    if dim == 3 and nfv == 4:
        # A quadrilateral facet's vertices arrive in the cell's own vertex order, and basix numbers a
        # quadrilateral (0,0), (1,0), (0,1), (1,1): consecutive pairs then include both DIAGONALS and miss two
        # edges, and the two "edges from a" below span a sheared square. Face and edge nodes were dropped
        # that way (54 of 386 boundary nodes at Q4, some already at Q2), and a Dirichlet condition left them
        # free. Walk the perimeter instead: by angle about the centroid, in the facet's plane.
        fv = np.asarray(fv, dtype=float)
        c = fv.mean(axis=0)
        e1 = fv[0] - c
        nrm = np.cross(fv[1] - fv[0], fv[2] - fv[0])
        e2 = np.cross(nrm, e1)
        ang = np.arctan2((fv - c) @ e2 / np.linalg.norm(e2), (fv - c) @ e1 / np.linalg.norm(e1))
        fv = fv[np.argsort(ang, kind="stable")]
    edges = [(fv[0], fv[1])] if dim == 2 else [(fv[i], fv[(i + 1) % nfv]) for i in range(nfv)]
    ordered: List[int] = []
    used: set = set()
    for a, b in edges:
        ab = b - a
        l2 = float(np.dot(ab, ab))
        on_edge = []
        for d in cand:
            ap = ref_pts[d] - a
            t = float(np.dot(ap, ab) / l2)
            perp = ap - t * ab
            if float(np.dot(perp, perp)) < tol * tol * l2 and tol < t < 1.0 - tol:
                on_edge.append((t, d))
        for _t, d in sorted(on_edge):
            ordered.append(d)
            used.add(d)
    if dim == 3:  # face-interior nodes: on the facet plane, strictly inside it, not on one of its edges
        a = fv[0]
        # Two in-plane directions. For a triangle they are its two edges from `a`; for a quadrilateral
        # facet (perimeter order a, b, c, d) they are the two edges a->b and a->d, and the containment
        # test is the unit SQUARE rather than `s + t <= 1` -- a triangle test would reject half the
        # face, dropping its interior node.
        if nfv == 3:
            M = np.stack([fv[1] - a, fv[2] - a], axis=1)  # (3, 2)

            def _inside(s, t):
                return min(s, t, 1.0 - s - t) >= -tol
        else:
            M = np.stack([fv[1] - a, fv[-1] - a], axis=1)

            def _inside(s, t):
                return min(s, t, 1.0 - s, 1.0 - t) >= -tol

        for d in cand:
            if d in used:
                continue
            st, *_ = np.linalg.lstsq(M, ref_pts[d] - a, rcond=None)
            s, t = float(st[0]), float(st[1])
            if float(np.linalg.norm((a + M @ st) - ref_pts[d])) < tol and _inside(s, t):
                ordered.append(d)
    return ordered


def _boundary_facets(points: Any, cells: Any, dim: int, order: int, cell_type: Any = None) -> Optional[np.ndarray]:
    """Boundary facets of the **assembly** mesh as global node-id rows, including higher-order nodes.

    A facet is a cell edge (2D) / triangular face (3D) of the vertex sub-connectivity (the first
    ``dim+1`` columns -- basix orders vertices first) that appears in exactly **one** cell. For
    ``order >= 2`` each facet row also carries the P{order} nodes lying on that facet (edge-interior in
    2D; edge + face-interior in 3D), found from the reference element -- the local DOFs whose reference
    interpolation point lies on the corresponding reference facet. Vertices come first in each row (the
    leading ``dim`` columns stay the facet vertices -- a facet of a ``dim``-simplex has ``dim`` of them);
    the remaining columns are the higher-order facet nodes in arbitrary order (consumers use the node set
    or match by coordinate). Returns ``(n_facets, n_facet_dof)``, or ``None`` for an empty mesh."""
    points = np.asarray(points, dtype=float)
    cells = np.asarray(cells, dtype=int)
    if cells.ndim != 2 or cells.shape[0] == 0:
        return None
    n_cells = cells.shape[0]
    if cell_type in ("quad", "quadrilateral", "hexahedron", "hex"):
        # A tensor-product cell has 2^dim vertices, not dim+1, and its facets are not sub-simplices.
        # `cells` here is the ASSEMBLY connectivity, which is in basix vertex order for these cells,
        # so the facet table has to be basix's too -- taking `cells[:, :dim+1]` and triangle combos
        # silently built facets from three of a quad's four corners.
        import basix as _basix

        from .utils.solver.fem_lagrange import basix_cell

        _cell, _tdim = basix_cell(cell_type)
        combos = [tuple(f) for f in _basix.topology(_cell)[_tdim - 1]]
        verts = cells
    else:
        verts = cells[:, : dim + 1]
        # A facet of a `dim`-simplex has `dim` vertices: in 1D that is a single endpoint, so the combos
        # are the two 1-vertex sub-sets of an interval. (Higher-order facet nodes below are then vacuous —
        # a point carries none — which the `order < 2` early return already handles for P1 and the
        # reference-point search handles correctly for P{k}.)
        combos = (
            [(0,), (1,)]
            if dim == 1
            else ([(0, 1), (1, 2), (2, 0)] if dim == 2 else [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])
        )
    allf = np.concatenate([verts[:, list(c)] for c in combos], axis=0)  # combo-major: row = combo*n_cells + cell
    # Same packed-int64 key the assembler's facet table uses, for the same reason -- and from the
    # same helper, so the two cannot drift again. See :func:`fem_facets.pack_face_keys`.
    from .utils.solver.fem_facets import pack_face_keys

    canonical = np.sort(allf, axis=1)
    keys = pack_face_keys(canonical)
    if keys is not None:
        _uniq, idx, counts = np.unique(keys, return_index=True, return_counts=True)
    else:
        _uniq, idx, counts = np.unique(canonical, axis=0, return_index=True, return_counts=True)
    bidx = idx[counts == 1]  # allf row index of each boundary facet (a facet used by exactly one cell)
    if order < 2:
        return allf[bidx]
    from .utils.solver.fem_lagrange import lagrange_interp_points

    ref_pts = np.asarray(lagrange_interp_points(dim, order, cell_type))
    if cell_type in ("quad", "quadrilateral", "hexahedron", "hex"):
        import basix as _basix

        from .utils.solver.fem_lagrange import basix_cell

        ref_verts = np.asarray(_basix.geometry(basix_cell(cell_type)[0]))
    else:
        ref_verts = (
            np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
            if dim == 2
            else np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        )
    _nc = len(ref_verts)
    facet_dofs = [
        list(c) + _ref_interior_facet_dofs(ref_pts, ref_verts[list(c)], dim, ncorner_override=_nc) for c in combos
    ]
    # One gather over all boundary facets rather than a Python row per facet. Every facet of a
    # simplex carries the same DOF count, so the table is rectangular; the loop stays as the
    # fallback in case a reference element ever breaks that.
    if len({len(f) for f in facet_dofs}) == 1:
        table = np.asarray(facet_dofs, dtype=np.int64)
        return cells[(bidx % n_cells)[:, None], table[bidx // n_cells]]
    return np.asarray([cells[int(r) % n_cells, facet_dofs[int(r) // n_cells]] for r in bidx], dtype=int)


def _edges_on_tag(edge_vertices: np.ndarray, tag_vertex_ids: np.ndarray) -> np.ndarray:
    """Global edge ids whose BOTH canonical vertices lie on a boundary tag, ascending.

    A membership mask over the vertices, not a Python scan over the edges: the scan ran once per
    global edge per periodic tag, with two ``int()`` casts and two set lookups each, and a 3-D N1E
    mesh has millions of edges. Same edges, same order (``flatnonzero`` is ascending, as the
    comprehension was).
    """
    ev = np.asarray(edge_vertices, dtype=np.int64).reshape(-1, 2)
    ids = np.asarray(tag_vertex_ids, dtype=np.int64).reshape(-1)
    if ev.size == 0 or ids.size == 0:
        return np.zeros(0, dtype=int)
    on_tag = np.zeros(max(int(ev.max()), int(ids.max())) + 1, dtype=bool)
    on_tag[ids] = True
    return np.flatnonzero(on_tag[ev[:, 0]] & on_tag[ev[:, 1]]).astype(int)


def _tie_face_nodes(domain: Any, vpts: Any, tag: str) -> Optional[np.ndarray]:
    """Vertex ids of a periodic tie's face: :func:`_face_nodes`, and when the exclusive partition left the tag
    empty, the tag's predicate evaluated INCLUSIVELY over the vertices.

    ``domain.tag`` hands each boundary node to one tag only. A new name whose predicate selects the nodes of a
    built-in face (``d.tag("xr", lambda x, y, z: x > P - e)`` over a box's ``right``) therefore owns none of
    them, although the predicate says exactly where the face is."""
    f = _face_nodes(domain, vpts, None, tag)
    if f is not None and np.asarray(f).size:
        return f
    m = domain.tag_node_mask(tag, np.asarray(domain.mesh.points))
    if m is None:
        return f
    return np.flatnonzero(np.asarray(m, dtype=bool).reshape(-1)[: np.asarray(vpts).shape[0]])


def _no_vertices_error(domain: Any, tag: str, where: str) -> ValueError:
    """The error for a periodic tie face that selects no vertex, naming the tag that holds its nodes if any."""
    msg = f"jno.fem periodic ({where}): boundary tag {tag!r} has no mesh vertices."
    if tag not in (getattr(domain, "tag_indices", {}) or {}):
        msg += f" {tag!r} is not a tag of this domain (known: {sorted(getattr(domain, 'tag_indices', {}) or {})})."
    return ValueError(msg)


def _face_nodes(
    domain: Any, points: Any, bnodes: Optional[np.ndarray], tag: str, cells: Any = None
) -> Optional[np.ndarray]:
    """Global node ids on a periodic face, taken from the tag's **predicate** (the user's intent),
    evaluated over the **assembly** boundary nodes ``bnodes`` (so P2 midpoints and 3D face nodes are
    included). ``domain.tag`` partitions each boundary node into a single tag, so a corner shared by
    two faces lands in only one -- re-evaluating the predicate recovers it in every face it satisfies
    (multi-direction needs that), while a corner-excluding predicate still omits the Dirichlet
    corners. Tags without a stored predicate fall back to the (exclusive, P1-mesh) ``tag_indices``."""
    ti = getattr(domain, "tag_indices", {})
    pred = getattr(domain, "_tag_predicates", {}).get(tag)
    if pred is not None and bnodes is not None and len(bnodes):
        coords = np.asarray(points)[bnodes]
        mask = np.asarray(pred(*(coords[:, i] for i in range(coords.shape[1]))), dtype=bool).reshape(-1)
        if mask.any():
            sel = np.asarray(bnodes)[mask]
            # `d.tag(..., region=...)`: the predicate alone selects BOTH coincident sides of a
            # non-conforming interface, since they share coordinates. Without the ownership filter the
            # tie sees each face twice and the mortar segmentation covers a secondary facet twice over.
            owner = (getattr(domain, "_tag_regions", {}) or {}).get(tag)
            if owner is not None:
                # Own the nodes by CELL TOPOLOGY, inclusively. `tag_indices` is an EXCLUSIVE partition:
                # a node lying on both bodies is handed to one of them, so intersecting with it drops
                # that node from the other side's tag and the facet using it fails the subset test
                # below. Measured on an annular tie split into arcs, that punched a one-facet hole at
                # 16.7-20.0 degrees, and the arc arrived as two chains with four loose ends instead of
                # one -- which is the same partition-versus-topology error `_region_node_ids_from_cells`
                # was written for.
                own = None
                if cells is not None:
                    from .utils.solver.fem_utils import _cell_region_mask

                    _c = np.asarray(cells)
                    _m = np.asarray(_cell_region_mask(domain, owner)).reshape(-1)
                    if _m.shape[0] == _c.shape[0]:
                        own = unique_values(_c[_m > 0])
                if own is None and owner in ti:  # no assembly cells here: the partition is all there is
                    own = np.asarray(ti[owner], dtype=int).reshape(-1)
                if own is not None:
                    sel = np.intersect1d(sel, own)
            if len(sel):
                return sel
    return np.asarray(ti[tag], dtype=int).reshape(-1) if tag in ti else None


def _chain_facets(points: Any, ids: Any) -> Optional[np.ndarray]:
    """Flat-face P1 boundary edges (global node-id pairs) as a fallback when assembly cells are
    unavailable (e.g. the native 1D route): sort the face nodes along their tangent and pair
    consecutive ones. ``None`` for < 2 nodes (a 1D face is a single node -> node-to-node tie)."""
    ids = np.asarray(ids, dtype=int).reshape(-1)
    if ids.size < 2:
        return None
    pts = np.asarray(points)[ids]
    tdim = int(np.argmax(pts.max(axis=0) - pts.min(axis=0)))
    chain = ids[np.argsort(pts[:, tdim])]
    return np.column_stack([chain[:-1], chain[1:]])


def _assembly_cells(prob: Any) -> Tuple[Optional[np.ndarray], int]:
    """``(cells, element_order)`` of a problem object's assembly mesh, or ``(None, 1)`` (e.g. native 1D)."""
    meshes = getattr(prob, "mesh", None) if prob is not None else None
    if not meshes:
        return None, 1
    am = meshes[0]
    order = 2 if str(getattr(am, "ele_type", "")).upper() in _P2_ELEMENTS else 1
    return np.asarray(am.cells, dtype=int), order


def _build_periodic_reduction(
    domain: Any, ties: List[Any], points: Any, cells: Any, ele_order: int, vec: int, exclude_dofs: Any = None
) -> dict:
    """Build the prolongation ``P`` for the collected ties on the **assembly** mesh (``points`` +
    ``cells``; ``cells=None`` for the native 1D route falls back to flat-chain facets)."""
    from .utils.solver.fem_utils import build_periodic_prolongation

    points = np.asarray(points)

    # Multidirectional periodicity needs each face to carry its shared corners (a corner is a secondary in
    # several directions). A ``domain.tag`` predicate face includes corners by construction. An auto face
    # (from shape/emit) does too now that a face chain keeps both endpoints (``_chain_edges_to_loop``) --
    # accept it when the mesh confirms corners are shared: every pair of perpendicular periodic faces
    # must share a node. Otherwise (older partitioned tagging) reject rather than silently mis-solve.
    if len(ties) > 1:
        preds = getattr(domain, "_tag_predicates", {}) or {}
        if not all(t in preds for (m, s, *_i) in ties for t in (m, s)):
            ti = getattr(domain, "tag_indices", {}) or {}
            face_nodes = {}
            for m, s, *_ignore in ties:
                for t in (m, s):
                    if t in ti and t not in face_nodes:
                        face_nodes[t] = set(int(i) for i in np.asarray(ti[t]).reshape(-1))
            faces = [t for tie in ties for t in tie[:2]]
            shared = all(any((face_nodes.get(a, set()) & face_nodes.get(b, set())) for b in faces if b != a) for a in faces)
            if not (shared and len(face_nodes) == len(set(faces))):
                raise NotImplementedError(
                    "jno.fem: multidirectional periodicity needs each periodic face to include its shared "
                    "corners. Define the faces via `domain.tag(name, predicate)` so a corner lies on every "
                    "face it touches (an axis-aligned predicate like `lambda x, y: x < tol` includes corners)."
                )
    dim = int(getattr(domain, "dimension", points.shape[1]) or points.shape[1])
    # The facet table depends on the CELL, not the dimension. Without this the quad/hex branch of
    # `_boundary_facets` is never taken and a quadrilateral mesh is read with the triangle table:
    # measured on a 4x4 quad grid whose true boundary is 16 edges over 16 nodes, that returned 48
    # facets over 24 nodes, a quarter of which are interior. It went unnoticed because a structured
    # conforming mesh matches its periodic nodes by COORDINATE and never consults this table.
    try:
        from .utils.solver.fem_native import mesh_cell_type

        _ct = mesh_cell_type(domain, dim)
    except Exception:  # noqa: BLE001 - a domain with no volume block (1-D flat-chain route)
        _ct = None
    bfacets = _boundary_facets(points, cells, dim, ele_order, _ct) if cells is not None else None
    bnodes = unique_values(bfacets) if bfacets is not None and bfacets.size else None

    pairs = [(main, secondary) for (main, secondary, *_ignore) in ties]
    # Bloch phase per pair (``e^{i k·L}``); 1.0 = plain periodic (the ties may be 4-tuples pre-Bloch).
    phases = [complex(t[4]) if len(t) > 4 else 1.0 + 0.0j for t in ties]
    faces: dict = {}
    for main, secondary, *_ignore in ties:
        for tag in (main, secondary):
            if tag not in faces and (f := _face_nodes(domain, points, bnodes, tag, cells)) is not None:
                faces[tag] = f

    # Facet connectivity per tied face. The main side alone is enough for node-to-segment
    # collocation, but a *mortar* coupling integrates over the secondary face, so both sides are needed.
    facets: dict = {}
    if bfacets is not None and bfacets.size:
        # A facet belongs to a tag by its VERTICES, not by all of its nodes. `_face_nodes` resolves a
        # tag with no stored predicate -- which is every geometry-derived interface tag, `"a|b.a"` --
        # through `tag_indices`, a P1 node list. At P2/P3 the midside nodes are therefore absent, an
        # all-nodes subset test rejects EVERY facet, and the tie fails with "no main facet connectivity
        # was supplied for interpolation": a MORTAR coupling between two independently meshed bodies
        # was unreachable above order 1.
        # vertices per FACET, from the cell type -- not from `dim` alone: a hexahedron's facet is a
        # quad with FOUR vertices, and testing only three of them would admit facets that merely share
        # a corner triangle with the tag.
        _nv = 2 if dim == 2 else (4 if str(_ct or "").startswith(("hex", "quad")) else 3)
        for main, secondary, *_ignore in ties:
            for tag in (main, secondary):
                if tag in facets:
                    continue
                fn = set(np.asarray(faces.get(tag, np.empty(0, int))).tolist())
                keep = np.array([set(row[:_nv].tolist()).issubset(fn) for row in bfacets], dtype=bool)
                if keep.any():
                    facets[tag] = bfacets[keep]
                    # ...and the face's node set gains the higher-order nodes those facets carry, which
                    # is what the mortar integrates over. `union1d` so this can only ADD: at order 1 a
                    # facet IS its vertices, so the set is unchanged and P1 ties do not move.
                    faces[tag] = np.union1d(np.asarray(faces.get(tag, np.empty(0, int))), unique_values(facets[tag]))
    else:  # native 1D / no assembly cells -> flat-chain fallback
        facets = {
            t: ff
            for (m, s, *_ignore) in ties
            for t in (m, s)
            if (ff := _chain_facets(points, faces.get(t, ()))) is not None
        }

    return build_periodic_prolongation(
        points, pairs, faces, vec=vec, facets=facets, phases=phases, exclude_dofs=exclude_dofs
    )


def _build_periodic_reduction_n1e(domain: Any, ties: List[Any], offsets: Any) -> dict:
    """Periodic (Floquet/Bloch) reduction for a **Nédélec N1E** edge field — a DOF-level edge prolongation.
    Each DOF is one edge's tangential moment, so a tie matches boundary edges across the periodic faces (by
    midpoint) with an orientation sign and the Bloch phase. Uses the edge topology the non-nodal assembler
    stashed. Every field is the same N1E element, so one per-field ``P`` is built and block-concatenated."""
    from .utils.solver.fem_utils import build_periodic_prolongation_n1e

    topo = domain._fem_nonnodal_topology
    _fm = topo.get("field_dofmaps")
    if _fm is not None and not all(sp == "N1E" and dm is not None and dm.degree == 1 for sp, dm in _fm):
        # degree k, N2E / RT, or a MIXED system (N1E x Lagrange): one prolongation per field from its
        # own entity map. The edge-only builder below would size every block by the edge count.
        return _build_periodic_reduction_entities(domain, ties, offsets)
    n_edges = int(topo["n_edges"])
    vpts = np.asarray(topo["vertex_points"])
    ev = np.asarray(topo["edge_vertices"])
    emid = np.asarray(topo["edge_midpoints"])
    edir = np.asarray(topo["edge_dirs"])

    pairs = [(main, secondary) for (main, secondary, *_rest) in ties]
    phases = [(t[4] if len(t) > 4 and t[4] is not None else 1.0) for t in ties]  # Bloch phase (e^{iφ}) per tie
    etags: dict = {}
    for tag in {t for tie in ties for t in tie[:2]}:
        f = _tie_face_nodes(domain, vpts, tag)
        if f is None or np.asarray(f).size == 0:
            raise _no_vertices_error(domain, tag, "N1E")
        # a global edge is on the boundary tag iff BOTH its canonical vertices are on that tag
        etags[tag] = _edges_on_tag(ev, np.asarray(f, dtype=int).reshape(-1))

    red = build_periodic_prolongation_n1e(n_edges, emid, edir, etags, pairs, phases)
    n_fields = len(offsets) - 1
    blocks, off_full, off_red = [], [0], [0]
    for _ in range(n_fields):
        blocks.append({"P": red["P"], "kept": red["kept_nodes"], "vec": 1, "is_selection": red["is_selection"]})
        off_full.append(off_full[-1] + red["n_full"])
        off_red.append(off_red[-1] + red["n_red"])
    return _multifield_reduction(
        blocks, off_full, off_red, is_bloch=red["is_bloch"], tie_spec=_tie_vertex_spec(domain, ties, vpts)
    )


def _build_periodic_reduction_entities(domain: Any, ties: List[Any], offsets: Any) -> dict:
    """Periodic (Floquet/Bloch) reduction for non-nodal fields of ANY degree -- N1E/N2E/RT of degree k
    and the Lagrange / DG / P0 fields mixed with them -- one prolongation per FIELD from its own entity
    DOF map (:func:`fem_dofmap.periodic_prolongation`: tie by interpolation, so orientation and phase
    need no per-family rules). A field without facet DOFs (P0 / DG) is untouched by a tie."""
    import jax.experimental.sparse as jsparse

    from .utils.solver.fem_dofmap import build_dofmap, periodic_prolongation

    topo = domain._fem_nonnodal_topology
    vpts = np.asarray(topo["vertex_points"])
    cells = np.asarray(topo["cells"])
    n_verts = int(vpts.shape[0])
    field_maps = topo.get("field_dofmaps") or []
    spec = _tie_vertex_spec(domain, ties, vpts)
    n_fields = len(offsets) - 1
    blocks, off_full, off_red = [], [0], [0]
    is_bloch = False
    for i in range(n_fields):
        n_i = int(offsets[i + 1] - offsets[i])
        space, dm = field_maps[i] if i < len(field_maps) else ("?", None)
        if dm is None and space == "Lagrange":
            dm = build_dofmap(cells, "Lagrange", 1, n_verts=n_verts)
        if dm is None or space in ("P0", "DG"):
            if space not in ("P0", "DG"):
                raise NotImplementedError(f"jno.fem periodic: no DOF map for the {space} field {i}.")
            idx = np.arange(n_i)
            P = jsparse.BCOO((jnp.ones(n_i), jnp.asarray(np.stack([idx, idx], axis=1))), shape=(n_i, n_i))
            kept, bl = idx, False
        else:
            P, kept, bl = periodic_prolongation(dm, vpts, cells, spec)
        if int(P.shape[0]) != n_i:
            raise RuntimeError(f"jno.fem periodic: field {i} has {n_i} DOFs but its map has {int(P.shape[0])}.")
        is_bloch = is_bloch or bl
        blocks.append({"P": P, "kept": kept, "vec": 1, "is_selection": False})
        off_full.append(off_full[-1] + n_i)
        off_red.append(off_red[-1] + int(P.shape[1]))
    return _multifield_reduction(blocks, off_full, off_red, is_bloch=is_bloch, tie_spec=spec)


def _tie_vertex_spec(domain: Any, ties: List[Any], vpts: Any) -> list:
    """``[(main_vertex_mask, secondary_vertex_mask, phase)]`` for the periodic / Bloch ties: the vertex
    form :func:`fem_dofmap.periodic_prolongation` takes. Kept on the reduction (``tie_spec``) so a
    consumer on the same mesh (the AMS transfers) can tie ANOTHER space with the very same masks and phases."""
    n_verts = int(np.asarray(vpts).shape[0])
    masks = {}
    for tag in {t for tie in ties for t in tie[:2]}:
        # INCLUSIVE membership from the tag's predicate: a corner/edge vertex belongs to every face it
        # lies on (the exclusive `tag_indices` partition would drop it from all but one, and the chained
        # ties along periodic edges would then miss their partners).
        m = domain.tag_node_mask(tag, np.asarray(domain.mesh.points))
        if m is None:
            f = _face_nodes(domain, vpts, None, tag)
            m = np.zeros(n_verts, dtype=bool)
            if f is not None:
                m[np.asarray(f, dtype=int).reshape(-1)] = True
        m = np.asarray(m, dtype=bool).reshape(-1)[:n_verts]
        if not m.any():
            raise ValueError(f"jno.fem periodic: boundary tag {tag!r} has no mesh vertices.")
        masks[tag] = m
    return [(masks[t[0]], masks[t[1]], (t[4] if len(t) > 4 and t[4] is not None else 1.0)) for t in ties]


def _build_periodic_reduction_nonnodal(domain: Any, ties: List[Any], offsets: Any) -> dict:
    """Periodic reduction for **non-nodal C¹** fields (Morley) — a DOF-level prolongation the node-based
    builder can't produce. Uses the C¹ topology the non-nodal assembler stashed on the domain: value
    DOFs tie by vertex, edge normal-derivative DOFs tie by boundary edge with the geometric sign.
    Every field is the same Morley element (mixing is rejected at assembly), so one per-field ``P`` is
    built and block-concatenated. Raises loudly for families not yet supported."""
    from .utils.solver.fem_utils import build_periodic_prolongation_nonnodal

    topo = getattr(domain, "_fem_nonnodal_topology", None)
    if topo is None:
        raise NotImplementedError(
            "jno.fem: periodic ties on this non-nodal element are not supported — the assembler stashed "
            "no C¹ edge topology (only Morley/Argyris carry the edge-normal DOFs the periodic tie needs)."
        )
    if topo["family"] != "Morley":
        raise NotImplementedError(
            f"jno.fem: periodic ties are implemented for the **Morley** C¹ element; periodic "
            f"{topo['family']!r} (with extra per-vertex derivative DOFs whose periodic signs are not yet "
            "wired) is not supported. Use space='Morley', or open an issue."
        )
    n_verts, n_edges = int(topo["n_verts"]), int(topo["n_edges"])
    vpts = np.asarray(topo["vertex_points"])
    ev = np.asarray(topo["edge_vertices"])

    # A tie spec is ``(main, secondary, comp, field_key, phase)``. Unpack it TOLERANTLY, as the nodal and
    # N1E builders do: this one hard-unpacked exactly four and so broke outright the moment the Bloch
    # ``phase`` was appended — every periodic Morley problem raised "too many values to unpack".
    phases = [(t[4] if len(t) > 4 and t[4] is not None else 1.0) for t in ties]
    if any(abs(complex(p) - 1.0) > 1e-12 for p in phases):
        raise NotImplementedError(
            "jno.fem: a Bloch/quasi-periodic tie `u(A) - c*u(B)` is not supported on the Morley C¹ element "
            "— the C¹ prolongation carries real edge-normal orientation signs, and a complex phase would "
            "need a complex prolongation (P^H A P mixes Re and Im). Use a plain periodic tie `u(A) - u(B)`, "
            "or a nodal Lagrange / N1E space, both of which do carry the phase."
        )

    pairs = [(main, secondary) for (main, secondary, *_rest) in ties]
    vtags: dict = {}
    etags: dict = {}
    for tag in {t for (m, s, *_rest) in ties for t in (m, s)}:
        f = _tie_face_nodes(domain, vpts, tag)
        if f is None or np.asarray(f).size == 0:
            raise _no_vertices_error(domain, tag, "non-nodal C¹")
        vids = np.asarray(f, dtype=int).reshape(-1)
        vtags[tag] = vids
        # a global edge is on the boundary tag iff BOTH its canonical vertices are on that tag
        etags[tag] = _edges_on_tag(ev, vids)

    red = build_periodic_prolongation_nonnodal(
        n_verts,
        n_edges,
        vpts,
        np.asarray(topo["edge_midpoints"]),
        np.asarray(topo["edge_normals"]),
        vtags,
        etags,
        pairs,
    )
    n_fields = len(offsets) - 1
    blocks, off_full, off_red = [], [0], [0]
    for _ in range(n_fields):
        blocks.append({"P": red["P"], "kept": red["kept_nodes"], "vec": 1, "is_selection": red["is_selection"]})
        off_full.append(off_full[-1] + red["n_full"])
        off_red.append(off_red[-1] + red["n_red"])
    return _multifield_reduction(blocks, off_full, off_red)


def _hanging_constraints(domain: Any, points: Any, cells: Any, order: int) -> dict:
    """The hanging constraints for ONE field, in that field's own DOF space.

    Built here rather than taken from ``domain._fem_hanging_nodes`` because the constraint set depends
    on the element ORDER, which is only known once the form is assembled: the stashed set is the P1
    vertex answer, used for the mesh's boundary derivation. At order 2 the *set itself* differs, not
    only the weights -- see :func:`~jno.utils.solver.fem_refine.hanging_dofs`.
    """
    from .utils.solver.fem_refine import hanging_dofs

    cell_type = getattr(domain, "_fem_hanging_cell_type", "quad")
    order = int(order or 1)
    if order > 1 and cell_type != "quad":
        raise NotImplementedError(
            f"jno.fem: local (hanging-node) refinement supports order {order} on quadrilaterals, but this "
            "mesh is hexahedral. A hex's 2:1 interface also constrains DOFs lying on a FACE, which needs "
            "that face's order-2 (9-node) basis rather than the edge basis this builds. Use order=1 on a "
            "refined hex mesh, or refine uniformly (which stays conforming, so no constraint is needed)."
        )
    return hanging_dofs(
        np.asarray(points),
        np.asarray(cells),
        np.asarray(domain.mesh.points)[:, : int(domain.dimension)],
        np.asarray(getattr(domain, "_fem_hanging_cells")),
        cell_type,
        order,
    )


def _build_hanging_reduction_multifield(domain: Any, hang: dict, cells: Any, cell_type: str, offsets: Any) -> dict:
    """Hanging-node reduction for a coupled (multi-field) problem: one block per field.

    The same block structure :func:`_build_periodic_reduction_multifield` returns, and consumed by the
    same helpers -- a coupled system reduces block-wise (``P_i^T A[i,j] P_j``) with no block-diagonal P
    materialised. Every field lives on the one mesh, so they share the constraint SET; what differs is
    the component count per field, so each gets its own P built at its own ``vec``.

    A **complex** form arrives here too: jNO carries a complex field as two coupled real fields, so it
    is a two-field problem by the time the reduction is built, and the real and imaginary blocks are
    each constrained identically -- which is what the constraint means for a complex field.
    """
    from .utils.solver.fem_refine import hanging_prolongation

    offs = [int(o) for o in offsets]
    n_fields = len(offs) - 1
    sizes = [offs[i + 1] - offs[i] for i in range(n_fields)]
    pts_all = getattr(domain, "_fem_native_dof_points_all", None) or [np.asarray(domain.mesh.points)] * n_fields
    cells_all = getattr(domain, "_fem_native_assembly_cells_all", None) or [cells] * n_fields
    orders = getattr(domain, "_fem_native_field_orders", None) or [1] * n_fields

    blocks, off_full, off_red = [], [0], [0]
    for i in range(n_fields):
        pts_i = np.asarray(pts_all[i])
        vec_i = max(1, sizes[i] // int(pts_i.shape[0]))
        hang_i = _hanging_constraints(domain, pts_i, cells_all[i], int(orders[i]))
        red_i = hanging_prolongation(pts_i, cells, vec=vec_i, hang=hang_i, cell_type=cell_type)
        blocks.append(
            {"P": red_i["P"], "kept": red_i["kept_nodes"], "vec": red_i["vec"], "is_selection": red_i["is_selection"]}
        )
        off_full.append(off_full[-1] + int(red_i["P"].shape[0]))
        off_red.append(off_red[-1] + int(red_i["P"].shape[1]))
    return _multifield_reduction(blocks, off_full, off_red)


def _region_node_normals(domain: Any, points: Any, cells: Any, order: int, region: str) -> Dict[int, np.ndarray]:
    """Per-node outward normal on ``region``, as the **mass-consistent** vector ``N_i = ∫_Γ φ_i n ds``.

    Why not the geometric average of the incident facet normals: for a slip condition the quantity that
    must vanish is the *discrete flux* ``∫_Γ u_h·n_h ds``, and expanding ``u_h`` in the nodal basis makes
    that exactly ``Σ_i u_i · N_i``. Eliminating against ``N_i`` therefore drives the net flux through the
    surface to **machine zero at any mesh size and element order**, whereas an unweighted average leaves
    an O(h) leak — which on a straight-facet boundary is the same order as the error being removed, so
    the choice is the difference between fixing the leak and merely relocating it. (Engelman, Sani &
    Gresho, *Int. J. Numer. Methods Fluids* **2** (1982) 225-238, §3.)

    The direction is still only as good as the straight-facet geometry (O(h) pointwise); it is the
    *integral* that becomes exact. Both are reported by the caller's diagnostics rather than conflated.

    P2 caveat: a vertex shape function integrates to **zero** over a straight triangular facet
    (``∫λ(2λ-1) = 0``), so P2 vertices are genuinely flux-neutral and get ``N_i = 0``. They still need a
    direction to eliminate against, so they fall back to a facet average; the flux identity is
    unaffected because their weight in it is zero.

    That average is weighted by the angle each facet subtends **at the node**, not by facet area
    (Thürmer & Wüthrich, *J. Graphics Tools* **3**(1), 1998, §3). Area weighting depends on how the
    surface happens to be triangulated, and where a region stops on a plane the surface continues
    across -- a symmetry cut -- the dependence stops cancelling and biases the direction in-plane by a
    fixed fraction of the local slope. Angle weighting is triangulation-independent, so the cut costs
    nothing. In 1-D and 2-D an interior angle is not defined and the area weight is used as before.
    """
    from .utils.solver.fem_facets import build_facet_connectivity, compute_face_normals

    points = np.asarray(points, dtype=float)
    cells = np.asarray(cells)
    dim = int(points.shape[1])
    facets = _boundary_facets(points, cells, dim, int(order))
    if facets is None or facets.size == 0:
        return {}
    bnodes = unique_values(facets)
    sel = _face_nodes(domain, points, bnodes, region)
    if sel is None or len(sel) == 0:
        return {}
    in_region = np.zeros(int(points.shape[0]), dtype=bool)
    in_region[np.asarray(sel, dtype=int)] = True

    # Outward orientation comes from the topology (a boundary facet belongs to exactly one cell, so
    # "outward" is "away from that cell's opposite vertex") -- the same source the assembler uses.
    ctype = "tetrahedron" if dim == 3 else "triangle"  # compute_face_normals spells it out in full
    conn = build_facet_connectivity(cells, ctype)
    fn = np.asarray(compute_face_normals(points, conn, cells, ctype))
    oriented = {frozenset(int(v) for v in row): fn[k] for k, row in enumerate(np.asarray(conn.face_nodes))}

    mass = {}  # node -> Σ_f n_f ∫_f φ_i   (the flux-exact vector)
    area = {}  # node -> Σ_f A_f n_f       (last-resort direction for flux-neutral nodes)
    angw = {}  # node -> Σ_f θ_f n_f       (angle-weighted: triangulation-INDEPENDENT, see below)
    for row in facets:
        verts = [int(v) for v in row[:dim]]
        if not all(in_region[v] for v in verts):
            continue
        n_f = oriented.get(frozenset(verts))
        if n_f is None:
            continue
        P = points[verts]
        A = (
            0.5 * float(np.linalg.norm(np.cross(P[1] - P[0], P[2] - P[0])))
            if dim == 3
            else float(np.linalg.norm(P[1] - P[0]))
        )
        if A <= 0.0:
            continue
        extra = [int(v) for v in row[dim:]]
        if int(order) == 1:
            w = {v: A / len(verts) for v in verts}
        elif dim == 3:  # P2 triangle facet: ∫φ_vertex = 0, ∫φ_midside = A/3
            w = {v: 0.0 for v in verts}
            w.update({v: A / 3.0 for v in extra})
        else:  # P2 line facet: ∫φ_end = L/6, ∫φ_mid = 2L/3
            w = {v: A / 6.0 for v in verts}
            w.update({v: 2.0 * A / 3.0 for v in extra})
        for v, wv in w.items():
            mass[v] = mass.get(v, 0.0) + wv * n_f
        for v in verts + extra:
            area[v] = area.get(v, 0.0) + A * n_f
        if dim == 3:
            # The angle each facet subtends AT the corner. Area weighting is triangulation-dependent;
            # angle weighting is not (Thürmer & Wüthrich, *J. Graphics Tools* 3(1), 1998, §3).
            for a in range(3):
                e1 = P[(a + 1) % 3] - P[a]
                e2 = P[(a + 2) % 3] - P[a]
                l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
                if l1 <= 0.0 or l2 <= 0.0:
                    continue
                th = float(np.arccos(float(np.clip(float(np.dot(e1, e2)) / (l1 * l2), -1.0, 1.0))))
                angw[verts[a]] = angw.get(verts[a], 0.0) + th * n_f

    out: Dict[int, np.ndarray] = {}
    for v, N in mass.items():
        nrm = float(np.linalg.norm(N))
        if nrm > 1e-30:
            out[v] = np.asarray(N, dtype=float) / nrm
            continue
        # Flux-neutral node (a P2 vertex): it still needs a DIRECTION to eliminate against, and here
        # -- unlike the P1 case, where the area weight IS the flux-exact one -- that direction is free,
        # so it should be the best available estimate rather than the cheapest. Why the angle weight
        # is that estimate, in one concrete case: with a uniform Kuhn diagonal a vertex touches one
        # triangle of the quad on one side and two on the other, so the areas never balance around it.
        # The row above and the row below carry opposite imbalances and cancel -- until the patch is
        # one-sided, where the estimate collapses from a (1/2, 1/2) blend of the two neighbouring chord
        # normals to (1/3, 2/3). On a curved contact surface cut on its symmetry plane that tilted the
        # vertex normal by a constant 2.4e-3 in n_x/n_y, and the elimination wrote it straight into the
        # velocity it defines there. The subtended angles sum to 90 + 90 on that same one-sided patch,
        # exactly as they sum to 180 + 180 in the interior.
        fb = angw.get(v)
        if fb is None or float(np.linalg.norm(fb)) <= 1e-30:
            fb = area.get(v)  # 1-D/2-D facets, where an interior angle is not defined
        if fb is None or float(np.linalg.norm(fb)) <= 1e-30:
            continue
        out[v] = np.asarray(fb, dtype=float) / float(np.linalg.norm(fb))
    return out


def _build_slip_reduction(
    domain: Any, slip_bcs: List[Any], fem_obj: Any, cells: Any, ele_order: int, prescribed: Any = None, tv_dofs: Any = None
) -> dict:
    """Exact elimination of the slip conditions ``n·u = 0`` -> a prolongation in the periodic format.

    Each condition removes one velocity component per constrained node (partial-pivoted, see
    :func:`~jno.utils.solver.fem_utils.build_slip_prolongation`); every other field passes through as an
    identity block. Reusing the periodic reduction's dict shape means the reduce / solve / prolong /
    restrict path needs no new branch — ``fem.solve`` sees a reduced system exactly as it does for a tie.

    ``prescribed`` (``(dof, value)`` pairs, coupled numbering) and ``tv_dofs`` (time-varying prescribed
    DOFs) are the essential conditions of the same form. A prescribed component is never eliminated, and a
    condition that only restates prescribed values is dropped (see ``build_slip_prolongation``): where a slip
    wall meets a face that already fixes the normal component, eliminating it would leave that boundary
    condition no row to be imposed into.
    """
    from jax.experimental import sparse as jsparse

    from .utils.solver.fem_utils import build_slip_prolongation

    offsets = np.asarray(fem_obj.offsets, dtype=np.int64)
    n_fields = max(int(offsets.size) - 1, 1)
    pts_all = getattr(domain, "_fem_native_dof_points_all", None) or [fem_obj.points]
    cells_all = getattr(domain, "_fem_native_assembly_cells_all", None) or [cells]
    orders = getattr(domain, "_fem_native_field_orders", None) or [int(ele_order)]
    keys = list(getattr(domain, "_fem_native_field_keys", None) or [None])

    by_field: Dict[int, List[str]] = {}
    for spec in slip_bcs:
        fk, region, value_node = spec[0], spec[1], spec[2]
        # Only a literal zero right-hand side is admissible (see the raise below). Anything that is not
        # a plain constant is treated as non-zero -- conservative on purpose: silently accepting a
        # symbolic `g` would impose `n·u = 0` while the user wrote something else.
        if value_node is None:
            is_zero = True
        else:
            raw = getattr(value_node, "value", value_node)  # a constant right-hand side is a Literal
            try:
                is_zero = float(np.max(np.abs(np.asarray(raw, dtype=float)))) <= 1e-14
            except Exception:
                is_zero = False
        if not is_zero:
            raise NotImplementedError(
                f"jno.fem: an inhomogeneous slip condition `n·u = g` (g != 0) on region {region!r} is not "
                "supported. The exact elimination carries `u = P u~`, which can only represent the "
                "homogeneous constraint manifold; a non-zero g needs an affine offset. Impose it weakly "
                "instead: `c*(n·u - g)*(n·v)`."
            )
        idx = keys.index(fk) if fk in keys else 0
        by_field.setdefault(int(idx), []).append(str(region))

    blocks, off_full, off_red = [], [0], [0]
    runtime = None  # set when a slip surface moves with runtime coordinates (see `slip_runtime`)
    for i in range(n_fields):
        n_i = int(offsets[i + 1] - offsets[i]) if offsets.size > 1 else int(fem_obj.dofs)
        if i not in by_field:
            P = jsparse.BCOO(
                (
                    jnp.ones(n_i, dtype=jnp.float64),
                    jnp.asarray(np.stack([np.arange(n_i), np.arange(n_i)], axis=1)),
                ),
                shape=(n_i, n_i),
            )
            blocks.append({"P": P, "kept": np.arange(n_i, dtype=np.int64), "vec": 1, "is_selection": True})
            off_full.append(off_full[-1] + n_i)
            off_red.append(off_red[-1] + n_i)
            continue

        pts_i = np.asarray(pts_all[min(i, len(pts_all) - 1)])
        cells_i = np.asarray(cells_all[min(i, len(cells_all) - 1)])
        order_i = int(orders[min(i, len(orders) - 1)])
        n_pts = int(pts_i.shape[0])
        vec_i = max(n_i // max(n_pts, 1), 1)
        if vec_i < 2:
            raise NotImplementedError(
                "jno.fem: a slip condition `n·u = 0` is a linear functional of a VECTOR field's "
                f"components, but field {keys[i]!r} has {vec_i} component per node. Write `u(region) - g`."
            )
        merged: Dict[int, List[np.ndarray]] = {}
        for region in by_field[i]:
            got = _region_node_normals(domain, pts_i, cells_i, order_i, region)
            if not got:
                raise ValueError(
                    f"jno.fem: the slip region {region!r} matched no boundary facets on the assembly mesh, "
                    "so there is nothing to constrain. Check the region name and that it tags a boundary."
                )
            for node, nrm in got.items():
                merged.setdefault(int(node), []).append(np.asarray(nrm, dtype=float)[:vec_i])
        nodes = sorted(merged)
        node_dofs = np.asarray([[n * vec_i + c for c in range(vec_i)] for n in nodes], dtype=np.int64)
        coeff_blocks = [np.stack(merged[n], axis=0) for n in nodes]
        lo, hi = (int(offsets[i]), int(offsets[i + 1])) if offsets.size > 1 else (0, n_i)
        fixed_i = {int(d) - lo: _concrete_value(g) for d, g in (prescribed or ()) if lo <= int(d) < hi}
        fixed_i.update({int(d) - lo: None for d in (tv_dofs or ()) if lo <= int(d) < hi})
        pro = build_slip_prolongation(n_i, node_dofs, coeff_blocks, prescribed=fixed_i)
        from .utils.solver import slip_runtime as _srt

        if _srt.runtime_info(domain, pts_i, np.asarray(pts_i)[nodes]):
            if pro["dropped"]:
                raise NotImplementedError(
                    "jno.fem: a slip surface that moves with runtime coordinates meets a face whose essential "
                    "condition already fixes the normal component; the runtime prolongation tracks every "
                    "slip condition and cannot drop the redundant ones."
                )
            # The slip surface moves with runtime coordinates: keep P's STRUCTURE, rebuild its values per
            # solve (see `slip_runtime`). The plan's P at the build coordinates must equal the reference.
            if runtime is not None:
                raise NotImplementedError(
                    "jno.fem: runtime (trainable) coordinates move the slip surfaces of more than one field; "
                    "only one moving slip field is supported."
                )
            refs = [_region_node_normals(domain, pts_i, cells_i, order_i, rg) for rg in by_field[i]]
            plan = _srt.build_plan(
                domain, pts_i, cells_i, order_i, by_field[i], nodes, node_dofs, refs, pro["kept_nodes"], n_i, pro["n_red"]
            )
            I_rt, D_rt = _srt.plan_P(plan, None, xp=np)
            import scipy.sparse as _sp

            P_ref = pro["P"]
            A_ref = _sp.coo_matrix(
                (np.asarray(P_ref.data), (np.asarray(P_ref.indices)[:, 0], np.asarray(P_ref.indices)[:, 1])),
                shape=P_ref.shape,
            ).tocsr()
            A_new = _sp.coo_matrix((np.asarray(D_rt), (I_rt[:, 0], I_rt[:, 1])), shape=P_ref.shape).tocsr()
            if abs(A_ref - A_new).max() > 1e-10:
                raise AssertionError("jno.fem: the runtime slip prolongation does not reproduce the build-time one")
            pro["P"] = jsparse.BCOO((jnp.asarray(D_rt), jnp.asarray(I_rt)), shape=P_ref.shape)
            runtime = {"block": len(blocks), "plan": plan, "P_indices": I_rt}
        from .utils.logger import get_logger

        get_logger().info(
            f"jno.fem: slip `n·u = 0` on {'+'.join(by_field[i])} -> {len(nodes)} node(s), "
            f"{n_i - int(pro['n_red'])} DOF(s) eliminated exactly"
            + (
                f"; {len(pro['dropped'])} condition(s) already held by prescribed values, not eliminated."
                if pro["dropped"]
                else "."
            )
        )
        blocks.append({"P": pro["P"], "kept": pro["kept_nodes"], "vec": 1, "is_selection": False})
        off_full.append(off_full[-1] + n_i)
        off_red.append(off_red[-1] + int(pro["n_red"]))

    if len(blocks) == 1:
        b = blocks[0]
        out = {
            "P": b["P"],
            "P_node": b["P"],
            "kept_nodes": b["kept"],
            "n_full": int(off_full[-1]),
            "n_red": int(off_red[-1]),
            "vec": 1,
            "is_selection": False,
            "is_bloch": False,
            "coupling": "slip",
        }
        if runtime is not None:
            out["slip_runtime"] = runtime
        return out
    from .utils.solver.fem_utils import _blockdiag_bcoo

    off_full_a = np.asarray(off_full, dtype=np.int64)
    off_red_a = np.asarray(off_red, dtype=np.int64)
    return {
        "blocks": blocks,
        "off_full": off_full_a,
        "off_red": off_red_a,
        # Built once, HERE, while the block prolongations are still concrete. The reduction runs inside
        # the traced Newton body, where rebuilding it would yield non-concrete indices and quietly drop
        # PᵀJP onto the dense path -- which is fatal at 3-D sizes and shows up only as a much later
        # ConcretizationTypeError in the sparse LU.
        "P_blockdiag": _blockdiag_bcoo([b["P"] for b in blocks], off_full_a, off_red_a),
        "is_bloch": False,
        "coupling": "slip",
        **({"slip_runtime": runtime} if runtime is not None else {}),
    }


def _multifield_reduction(blocks, off_full, off_red, **extra) -> dict:
    """The multi-field periodic reduction dict, with its block-diagonal ``P`` built HERE, while the block
    prolongations are concrete. ``reduce_matrix_periodic`` runs inside the traced Newton body; without the
    cached ``P_blockdiag`` a non-selection block (an N1E tie, a Bloch phase) cannot be rebuilt there, and
    ``PᵀJP`` silently falls onto the dense ``n x n`` path -- the slip builder has cached it for that reason."""
    from .utils.solver.fem_utils import _blockdiag_bcoo

    out = {"blocks": blocks, "off_full": off_full, "off_red": off_red, "n_full": off_full[-1], "n_red": off_red[-1]}
    Pg = _blockdiag_bcoo([b["P"] for b in blocks], off_full, off_red) if len(blocks) > 1 else None
    if Pg is not None:
        out["P_blockdiag"] = Pg
    out.update(extra)
    return out


def _build_periodic_reduction_multifield(
    domain: Any, ties: List[Any], points: Any, cells: Any, ele_order: int, offsets: Any, exclude_dofs: Any = None
) -> dict:
    """Periodic reduction for a coupled (multi-field) problem: one block per field. Each field's
    ``P_i`` is built from its own DOF nodes / element order / vec and its own ties (matched by
    ``field_key``), so heterogeneous-order couplings (e.g. Taylor-Hood: P2 velocity + P1 pressure)
    are supported. The Galerkin reduction stays block-wise (``P_i^T M[i,j] P_j``) via the
    ``fem_utils`` helpers — no block-diagonal ``P`` is materialised — and when all fields share a
    mesh + order a single node-``P`` is built once and shared (the common case).

    ``exclude_dofs`` are the prescribed DOFs in the COUPLED numbering; each field's builder gets its own
    slice, shifted to that field's local numbering, so a prescribed DOF on a tied face keeps its own row
    exactly as on the single-field path. Without it every coupled problem with a Dirichlet value on a
    tied face -- a periodic channel with no-slip walls -- failed to build."""
    offs = [int(o) for o in offsets]
    n_fields = len(offs) - 1
    sizes = [offs[i + 1] - offs[i] for i in range(n_fields)]
    _ex = sorted({int(d) for d in (exclude_dofs or ())})
    excl = [[d - offs[i] for d in _ex if offs[i] <= d < offs[i + 1]] for i in range(n_fields)]

    pts_all = getattr(domain, "_fem_native_dof_points_all", None) or [points] * n_fields
    cells_all = getattr(domain, "_fem_native_assembly_cells_all", None) or [cells] * n_fields
    orders = getattr(domain, "_fem_native_field_orders", None) or [ele_order] * n_fields
    field_keys = getattr(domain, "_fem_native_field_keys", None)

    def _tie_field_index(t):
        """The offset-order field index a tie belongs to (its trial ``field_key``); ``None`` if the
        key is unknown (then the tie is applied to every field — single-field-direction fallback)."""
        fk = t[3]
        return field_keys.index(fk) if (field_keys is not None and fk in field_keys) else None

    # Fast path: all fields share the same DOF-block size + element order -> one node-P, shared.
    if len(set(sizes)) == 1 and len(set(orders)) == 1:
        n_nodes = int(np.asarray(pts_all[0]).shape[0])
        vec = max(1, sizes[0] // n_nodes)
        seen: set = set()
        uniq = [t for t in ties if (t[0], t[1]) not in seen and not seen.add((t[0], t[1]))]
        red = _build_periodic_reduction(domain, uniq, pts_all[0], cells_all[0], int(orders[0]), int(vec))
        blocks, off_full, off_red = [], [0], [0]
        for i in range(n_fields):
            # the shared P serves every field with nothing prescribed on it; one that has prescribed
            # DOFs gets its own, which differs only if one of them sits on a tied face
            red_i = (
                _build_periodic_reduction(
                    domain, uniq, pts_all[0], cells_all[0], int(orders[0]), int(vec), exclude_dofs=excl[i]
                )
                if excl[i]
                else red
            )
            blocks.append(
                {"P": red_i["P"], "kept": red_i["kept_nodes"], "vec": red_i["vec"], "is_selection": red_i["is_selection"]}
            )
            off_full.append(off_full[-1] + int(red_i["P"].shape[0]))
            off_red.append(off_red[-1] + int(red_i["P"].shape[1]))
        return _multifield_reduction(blocks, off_full, off_red)

    # Heterogeneous: a distinct P_i per field, from its own nodes/order/vec and its own ties.
    blocks, off_full, off_red = [], [0], [0]
    for i in range(n_fields):
        pts_i = np.asarray(pts_all[i])
        vec_i = max(1, sizes[i] // int(pts_i.shape[0]))
        ties_i = [t for t in ties if _tie_field_index(t) in (i, None)]
        if ties_i:
            red_i = _build_periodic_reduction(
                domain, ties_i, pts_i, cells_all[i], int(orders[i]), int(vec_i), exclude_dofs=excl[i]
            )
            P_i, kept_i, v_i, sel_i = red_i["P"], red_i["kept_nodes"], red_i["vec"], red_i["is_selection"]
        else:  # a field with no periodic tie -> sparse identity (a selection: one main per row)
            import jax.experimental.sparse as jsparse

            ni = int(sizes[i])
            di = jnp.arange(ni)
            P_i = jsparse.BCOO((jnp.ones(ni), jnp.stack([di, di], axis=1)), shape=(ni, ni))
            kept_i, v_i, sel_i = np.arange(int(pts_i.shape[0])), vec_i, True
        blocks.append({"P": P_i, "kept": kept_i, "vec": v_i, "is_selection": sel_i})
        off_full.append(off_full[-1] + int(P_i.shape[0]))
        off_red.append(off_red[-1] + int(P_i.shape[1]))
    return _multifield_reduction(blocks, off_full, off_red)


def _complex_recombine(n: int):
    """``x -> x[..., :n] + i·x[..., n:]`` — the real-equivalent 2n solution read back as complex.

    Applied last, after any periodic prolongation: ``P`` is real and linear, so prolong-then-split is
    identical to split-then-prolong, and doing it here keeps every solver, slot and preconditioner on
    the real block, complex-unaware."""

    def recombine(x):
        x = jnp.asarray(x)
        return x[..., :n] + 1j * x[..., n:]

    return recombine


def _fuse_complex_steady(fem_obj: "FEM") -> "FEM":
    """Fuse a steady complex ``(re, im)`` leg pair into ONE real ``2n`` system, in place.

    The same move :func:`_assemble_second_order_time` makes for ``u_tt`` and the complex-transient
    assembly makes for its time block: build ``[[A_r, -A_i], [A_i, A_r]] x = [b_r; b_i]`` over
    ``x = [x_r; x_i]`` at assembly, so the result is an ordinary ``"linear"`` system. Everything that
    already works for a real linear FEM — the ``linear=``/``precond=`` slots, ``x0=``, the periodic
    reduction, the matrix-free default — then applies to a complex problem with no complex-specific
    branch, and the recombination ``u = x[:n] + i·x[n:]`` happens once on the way out.

    The Re/Im legs are retained on ``_complex_legs`` because they are still the right representation
    for one consumer: a **complex-native** preconditioner (AMS) solves ``A_r + i·A_i`` directly rather
    than the real-equivalent block, and needs the legs to build it.

    **Bloch fuses too.** A quasi-periodic tie has a *complex* ``P``, so it cannot reduce the two real
    legs independently — but on the fused ``[Re; Im]`` state the same tie IS a *real* prolongation,
    ``B(P) = [[P_r, -P_i], [P_i, P_r]]`` (see :func:`_bloch_realify_periodic`), and the ordinary real
    congruence ``B(P)ᵀ A_blk B(P)`` equals the Hermitian reduction ``P^H A_c P`` exactly. So a Bloch
    problem takes the very same fused path — ``x0=``, the solver slots and the default sparse solve all
    apply — where it previously kept a dedicated complex block solve that silently discarded
    ``solve_fn=`` and the composed slots.
    """
    if fem_obj._mode != "complex":
        return fem_obj
    per = fem_obj._periodic
    from .trace import FemLinearSystem as _FLS

    op_r, op_i = fem_obj._op

    def _parts(leg):
        """``(A(args), b(args))`` for one leg — the static matrices, or re-formed at runtime args."""
        if isinstance(leg, _FLS):
            return (
                lambda a, _L=leg: _to_bcoo(_L.evaluate(a)[0]),
                lambda a, _L=leg: jnp.asarray(_L.evaluate(a)[1]).reshape(-1),
            )
        _A, _b = _to_bcoo(leg[0]), jnp.asarray(leg[1]).reshape(-1)
        return (lambda a, _A=_A: _A), (lambda a, _b=_b: _b)

    A_r_fn, b_r_fn = _parts(op_r)
    A_i_fn, b_i_fn = _parts(op_i)
    n = int(jnp.shape(b_r_fn(None))[0])
    rpe: dict = {}
    shapes: dict = {}  # runtime inputs without a parameter model (coordinates, coupled solutions): their shapes
    for leg in (op_r, op_i):
        if isinstance(leg, _FLS):
            rpe.update(getattr(leg, "runtime_parameter_exprs", None) or {})
            shapes.update((getattr(leg, "metadata", None) or {}).get("runtime_value_shapes") or {})

    blk = lambda a: _complex_block_bcoo(A_r_fn(a), A_i_fn(a), n)  # noqa: E731
    rhs = lambda a: jnp.concatenate([b_r_fn(a), b_i_fn(a)])  # noqa: E731
    if rpe:  # parametric (the complex inverse): the 2n operator/load re-form from the runtime args
        fused = _FLS(
            blk(None),
            rhs(None),
            operator_fn=blk,
            rhs_fn=rhs,
            runtime_parameter_exprs=rpe,
            metadata={"complex": True, **({"runtime_value_shapes": shapes} if shapes else {})},
        )
    else:
        fused = (blk(None), rhs(None))

    fem_obj._op = fused
    fem_obj._mode = "linear"
    fem_obj._complex_n = n
    fem_obj._complex_legs = (op_r, op_i)
    fem_obj._A, fem_obj._b = (fused.A, fused.b) if isinstance(fused, _FLS) else fused
    # the solve runs on the 2n block, so its periodic reduction is blkdiag(P, P) — except a Bloch tie,
    # whose complex P becomes the real-equivalent B(P) over the stacked [Re; Im] halves
    if per is None:
        fem_obj._periodic_2n = None
    elif per.get("is_bloch"):
        fem_obj._periodic_2n = _bloch_realify_periodic(per)
    else:
        fem_obj._periodic_2n = _duplicate_periodic(per)
    return fem_obj


def _concrete_value(g: Any) -> Any:
    """A prescribed value as a Python number, or ``None`` when it is not concrete (traced / array-valued)."""
    try:
        return complex(np.asarray(g).reshape(()))
    except Exception:  # noqa: BLE001 - traced or not a scalar: nothing to compare eagerly
        return None


def _prescribed_dofs(domain: Any) -> Tuple[list, list]:
    """``(constant (dof, value) pairs, time-varying dofs)`` for this assembly.

    Snapshotted from the domain because ``_fem_native_dirichlet_pairs`` lives on the SHARED domain and a
    later assembly overwrites it (``FEM.eigs`` snapshots-and-restores for the same reason). Both halves
    drive the same two things -- which DOFs a tie must not eliminate, and which reduced rows the
    congruence then has to have put back -- so they are read in one place rather than per call site.
    """
    pairs = list(getattr(domain, "_fem_native_dirichlet_pairs", None) or [])
    tv = [int(d) for e in (getattr(domain, "_fem_native_dirichlet_tv", None) or []) for d in np.asarray(e[0]).reshape(-1)]
    return pairs, tv


def _annotate_reduced_dirichlet(periodic: Any, pairs: list, tv: list) -> Any:
    """Record on ``periodic`` which prescribed rows the congruence ``PᵀAP`` destroys, and refuse the ones
    the restoration cannot express.

    ``pairs``/``tv`` are passed in rather than re-read from the domain, because the caller snapshotted
    them BEFORE building the reduction and the stash they came from is shared and overwritable.

    **Every** periodic reduction is annotated here, whatever mode built it. The transient path used to
    build its reduction through its own call and skip this, so a tied transient with a prescribed value
    on the interface marched a boundary condition that had silently stopped being imposed (measured on
    the mortar patch test: 4.2e-04, against 0.0 conforming) -- the same defect the steady path had, kept
    alive by a second construction site.
    """
    if periodic is None:
        return periodic
    from .utils.solver.fem_utils import reduced_dirichlet_pairs

    if not periodic.get("dirichlet_reduced"):
        red = reduced_dirichlet_pairs(periodic, pairs)
        if red:
            periodic["dirichlet_reduced"] = red
    # The restoration carries a CONSTANT value into the reduced row. A time-varying value is written by
    # the marcher into the FULL row every step, and `Pᵀ` destroys that row just the same -- with no
    # constant to put back. Refuse rather than march a condition that stopped being imposed.
    if tv and reduced_dirichlet_pairs(periodic, [(d, 0.0) for d in tv]):
        raise NotImplementedError(
            "jno.fem: a node carrying a TIME-VARYING essential value sits on a tied/periodic interface where "
            "the tie reduction destroys the row that holds it (a non-matching interface, or a single node "
            "whose tie partner is free, so the value is carried to its periodic image). The constant-value "
            "restoration cannot be used, because the held value changes every step. Make the interface "
            "conforming (`jno.shape.regions(..., conforming=True)`) and prescribe both sides of the tie, or "
            "move the time-varying condition off the tied face."
        )
    return periodic


def _duplicate_reduced_dirichlet(periodic: dict, n_red: int) -> list:
    """``dirichlet_reduced`` carried onto a 2n real-equivalent state, for the transforms below.

    Both stacked forms put the reduced space at ``r`` in the first leg and ``n_red + r`` in the second,
    so one prescribed row becomes two — and the second leg's value is ``0`` in **both** cases, for
    reasons that happen to coincide rather than by accident:

    * complex (``x = [x_r; x_i]``): the value is ``Im g``, and a prescribed value carried through the
      real assembly is real;
    * second order (``y = [u; v]``): the assembly imposes ``u[d] = g`` on the displacement rows and
      ``v[d] = 0`` on the velocity rows (``fem_1d._assemble_1d_multifield_second_order``), which is the
      right velocity for a constant ``g``.

    Writing it as ``(Re g, Im g)`` covers both without branching. Dropping it instead — which is what
    these transforms did — leaves the dict with no record that any row needs re-imposing, so
    :func:`impose_reduced_dirichlet` becomes a silent no-op on every complex and second-order tie.
    """
    pairs = periodic.get("dirichlet_reduced")
    if not pairs:
        return []
    out = []
    for r, g in pairs:
        gc = complex(g)
        out += [(int(r), float(gc.real)), (int(n_red) + int(r), float(gc.imag))]
    return out


def _duplicate_periodic(periodic: dict) -> dict:
    """``blkdiag(P, P)`` — the periodic reduction for a state that is TWO stacked copies of the field.

    Three assemblies produce that shape, and the reduction is identical for all of them:

    * second-order in time — ``y = [u; v]`` (displacement, velocity)
    * complex transient    — ``y = [u_r; u_i]``
    * complex steady       — ``x = [x_r; x_i]``, the real-equivalent block system

    Duplicating the field's periodic blocks into a lower and an upper block is exactly ``blkdiag(P, P)``,
    which is what preserves the real-equivalent structure: ``blkdiag(P,P)ᵀ [[A_r,-A_i],[A_i,A_r]]
    blkdiag(P,P)`` is again of that form, with each sub-block reduced by the same ``P``.

    **Real ``P`` only.** A Bloch tie's complex ``P`` mixes the two halves — ``blkdiag(P, P)`` would
    leak complex data into the real block (measured: a ``while_loop`` carry dtype crash deep in JAX on
    the transient march). That case is :func:`_bloch_realify_periodic`; taking it here is a bug."""
    if periodic.get("is_bloch"):
        raise NotImplementedError(
            "jno.fem internal: _duplicate_periodic received a Bloch (complex-phase) prolongation — "
            "blkdiag(P, P) with a complex P is not the real-equivalent reduction. Use "
            "_bloch_realify_periodic for the fused [Re; Im] state."
        )
    from .utils.solver.fem_utils import _periodic_blocks

    b, of, orr = _periodic_blocks(periodic)
    of, orr = np.asarray(of), np.asarray(orr)
    nf, nr = int(of[-1]), int(orr[-1])
    return {
        "blocks": list(b) + list(b),
        "off_full": np.concatenate([of[:-1], of + nf]),
        "off_red": np.concatenate([orr[:-1], orr + nr]),
        "dirichlet_reduced": _duplicate_reduced_dirichlet(periodic, nr),
    }


def _bloch_realify_periodic(periodic: dict) -> dict:
    """Real-equivalent form ``B(P)`` of a complex (Bloch) prolongation, for the fused ``[Re; Im]`` state.

    A quasi-periodic tie ``u(A) = c·u(B)`` with a complex phase ``c`` builds a complex ``P``
    (``u_full = P w``), so it cannot reduce the Re/Im legs independently. On the fused ``2n`` state
    ``x = [x_r; x_i]`` the SAME tie is the **real** prolongation

        ``B(P) = [[P_r, -P_i], [P_i, P_r]]``,      ``x = B(P) y``,  ``y = [w_r; w_i]``,

    and because ``B(M^H) = B(M)ᵀ`` and ``B(MN) = B(M)B(N)``, the ordinary real congruence
    ``B(P)ᵀ A_blk B(P)`` of the fused block **is** the Hermitian reduction ``P^H A_c P`` of the complex
    pencil — the one the Bloch space requires (Floquet FEM; the bilinear ``Pᵀ A P`` is *not* a Galerkin
    projection for a complex ``P`` and was measured 8.1 rel-L2 off on a manufactured Bloch mode).

    Returns an ordinary **real** single-block periodic dict over ``(2n, 2m)`` — downstream reduction,
    restriction and prolongation then need no complex branch and no ``conj=`` anywhere. Main rows
    carry weight 1 in each half; a secondary row ties to its main's Re and Im columns (arity 2), which the
    weighted-interpolation sparse remap already handles (``is_selection=False``)."""
    from .utils.solver.fem_utils import _periodic_blocks

    # Normalize BOTH dict shapes first. The blocked form is NOT synonymous with "coupled": the N1E
    # edge reduction emits one block per field and so uses it even for a SINGLE field. Gate on the
    # block COUNT, not on the key's presence — testing the key rejected an ordinary single-field
    # N1E Bloch problem.
    _blocks, _off_f, _off_r = _periodic_blocks(periodic)
    if len(_blocks) > 1:
        raise NotImplementedError(
            "jno.fem: a Bloch (complex-phase) tie on a coupled multifield problem is not supported — "
            "the coupled complex assembly it needs does not exist yet. Use a single field, or a plain "
            "periodic tie."
        )
    _b = _blocks[0]
    P = _b["P"]
    n, m = int(P.shape[0]), int(P.shape[1])
    if hasattr(P, "indices"):  # BCOO (nodal path) — split the concrete triplets, drop exact-zero legs
        idx = np.asarray(P.indices)
        dat = np.asarray(P.data)
        r, c = idx[:, 0], idx[:, 1]
        rows = [r, r + n]
        cols = [c, c + m]
        vals = [dat.real, dat.real]
        im_nz = dat.imag != 0.0
        if im_nz.any():
            ri, ci, wi = r[im_nz], c[im_nz], dat.imag[im_nz]
            rows += [ri, ri + n]
            cols += [ci + m, ci]
            vals += [-wi, wi]
        import jax.experimental.sparse as jsparse

        B = jsparse.BCOO(
            (
                jnp.asarray(np.concatenate(vals), dtype=jnp.float64),
                jnp.asarray(np.stack([np.concatenate(rows), np.concatenate(cols)], axis=1)),
            ),
            shape=(2 * n, 2 * m),
        )
    else:  # dense P (the N1E edge path)
        Pd = np.asarray(P)
        B = jnp.asarray(np.block([[Pd.real, -Pd.imag], [Pd.imag, Pd.real]]))
    kept = np.asarray(_b["kept"], dtype=np.int64)  # normalized above: both dict shapes expose "kept"
    vec = int(_b.get("vec", 1) or 1)
    if vec > 1:  # expand node-level kept to DOF-level before stacking the halves
        kept = (kept[:, None] * vec + np.arange(vec)[None, :]).reshape(-1)
    return {
        "P": B,
        "P_node": B,
        "kept_nodes": np.concatenate([kept, kept + n]),
        "n_full": 2 * n,
        "n_red": 2 * m,
        "vec": 1,  # kept_nodes is already DOF-level
        "is_selection": False,  # a secondary row ties to two mains (Re, Im) — the weighted remap path
        "is_bloch": False,  # B(P) is REAL: no conj, no complex branch downstream
        "dirichlet_reduced": _duplicate_reduced_dirichlet(periodic, m),
    }


def _reduce_transient_block_periodic(block: Any, periodic: dict) -> Any:
    """Reduce a native transient ``SemidiscreteTimeBlock`` by the periodic prolongation ``P`` and return a
    reduced block that carries ``P`` for prolongation (``u_full = P u_red``).

    Galerkin reduction is applied to every populated payload: ``M -> P^T M P``, a constant
    ``A -> P^T A P``, a runtime ``operator_fn(t, args) -> P^T A(t, args) P`` (so the reduction
    composes with re-assembly and stays differentiable in ``args``), the loads ``affine_bias`` and
    ``forcing_vector_fn(t, args) -> P^T(...)``, and the initial state is restricted to the main
    DOFs. A NONLINEAR block is reduced in the same spirit: ``mass`` / ``residual`` / ``jacobian`` are
    wrapped to act on the reduced state (prolong the input, reduce the output), so the integrator's
    matrix-free Newton then solves ``M_red(u_red⁺ - u_red)/dt + r_red(u_red⁺, t) = 0`` in the reduced
    space -- the reduced Jacobian ``P^T J P`` comes from autodiff through ``residual_red`` (mirrors the
    steady nonlinear periodic path)."""
    import dataclasses

    from .utils.solver.fem_utils import (
        _periodic_blocks,
        impose_reduced_dirichlet,
        prolong_periodic,
        reduce_matrix_periodic,
        reduce_vector_periodic,
        restrict_state_periodic,
        wrap_reduced_dirichlet_transient,
    )

    # A block whose state is TWO stacked copies of the field reduces by P on each half; see
    # :func:`_duplicate_periodic`. Both the second-order (``y=[u; v]``) and complex (``y=[u_r; u_i]``)
    # assemblies produce that shape, and every reduction below (M, A, operator_fn, forcing, state0)
    # then acts on the 2N system.
    _meta_in = getattr(block, "metadata", None) or {}
    # `residual`/`jacobian` are wrapped to PROLONG their input, so a derived field evaluated inside the
    # residual still sees full nodal values and composes here with no special case. A derived field on the
    # `every="step"` cadence does NOT: the stepper hands it the state it is marching, which on a reduced
    # block is the MAIN-DOF vector, and the rule would slice it with this form's full-space offsets --
    # reading the wrong entries, or a short vector, and reporting nothing. Measured: a 17-DOF reduced
    # state fed to a rule expecting 20 nodes returned a plausible field.
    _step_derived = [s["name"] for s in (_meta_in.get("derived_specs") or {}).values() if s["every"] == "step"]
    if _step_derived:
        raise NotImplementedError(
            f"jno.fem: periodic ties combined with a *transient* `jno.derived(..., every='step')` field "
            f"({_step_derived[0]}) are not supported -- the periodic transient block marches the reduced "
            "main-DOF state, which is not the nodal vector the rule reads. Use every='residual' (the "
            "default), which is evaluated inside the residual where the state is prolonged back to the "
            "full nodal space, and composes with periodic ties today."
        )
    _bloch = "blocks" not in periodic and bool(periodic.get("is_bloch"))
    if _bloch and not _meta_in.get("complex"):
        # A complex phase forces a complex-valued field; this march carries a REAL state (a plain or
        # second-order transient). Reducing with the complex P used to leak complex128 into the scan
        # carry and crash with a bare while_loop dtype error at evaluation time — name the cause.
        raise NotImplementedError(
            "jno.fem: a Bloch/quasi-periodic tie (`u(A) - c*u(B)` with a complex phase c) on a REAL "
            "transient march is not supported — the phase forces a complex-valued field, which this "
            "real time block cannot represent. Make the problem complex (a 1j coefficient, source or "
            "initial condition), or use a plain periodic tie (`u(A) - u(B)`)."
        )
    if _meta_in.get("second_order") or _meta_in.get("complex"):
        periodic = _bloch_realify_periodic(periodic) if _bloch else _duplicate_periodic(periodic)

    blocks, off_f, off_r = _periodic_blocks(periodic)
    n_full, n_red = int(off_f[-1]), int(off_r[-1])
    # The initial state takes each reduced DOF's value from its MAIN node. A second-order block starts
    # from a wall-consistent state (``u[d] = g``, ``v[d] = 0``, set by its assembler); where a prescribed
    # value was carried onto a free main DOF (a node held on the eliminated side of a tie), the main node
    # holds the initial condition instead, and the t=0 frame showed the held node off its value (measured:
    # 0 against a held 0.5) until the first step re-imposed it. Start from the value, as the untied block
    # does. A FIRST-order block keeps its own convention -- its t=0 frame is the initial condition itself,
    # on an untied wall too -- so it is left alone.
    state0_red = restrict_state_periodic(periodic, jnp.asarray(block.state0).reshape(-1))
    if _meta_in.get("second_order") and periodic.get("dirichlet_reduced"):
        _dr = periodic["dirichlet_reduced"]
        state0_red = state0_red.at[jnp.asarray([int(r) for r, _g in _dr], dtype=jnp.int32)].set(
            jnp.asarray([float(np.real(g)) for _r, g in _dr], dtype=state0_red.dtype)
        )
    meta = dict(getattr(block, "metadata", None) or {})
    meta.update(periodic=True, full_state_size=n_full, reduced_state_size=n_red)
    prol = blocks[0]["P"] if len(blocks) == 1 else periodic

    if block.is_nonlinear():
        _mass, _res, _jac = block.mass, block.residual, block.jacobian
        _mres, _mjac = getattr(block, "mass_residual", None), getattr(block, "mass_residual_jac", None)

        # A STATE-DEPENDENT mass (`c(u) u_t`, e.g. `u_t` inside a stabilised residual) has no mass matrix --
        # its action is the `mass_residual` -- so there is none to reduce, and wrapping None in a reducer
        # made the block look as if it had one.
        mass_red = None
        if _mass is not None:

            def mass_red(t, args=None, _p=periodic, _m=_mass):
                return reduce_matrix_periodic(_p, _m(t, args))

        # ...and the mass action itself is reduced like the residual (prolong in, Pᵀ out). It was left in the
        # FULL layout, so the step residual added a full-size mass action to a reduced spatial residual.
        mres_red = mjac_red = None
        if _mres is not None:

            def mres_red(u_red, t, args=None, _p=periodic, _m=_mres):
                return reduce_vector_periodic(_p, jnp.asarray(_m(prolong_periodic(_p, u_red), t, args)).reshape(-1))

        if _mjac is not None:

            def mjac_red(u_red, t, args=None, _p=periodic, _m=_mjac):
                return reduce_matrix_periodic(_p, _m(prolong_periodic(_p, u_red), t, args))

        def residual_red(u_red, t, args=None, _p=periodic, _r=_res):
            return reduce_vector_periodic(_p, jnp.asarray(_r(prolong_periodic(_p, u_red), t, args)).reshape(-1))

        jac_red = None
        if _jac is not None:

            def jac_red(u_red, t, args=None, _p=periodic, _j=_jac):
                return reduce_matrix_periodic(_p, _j(prolong_periodic(_p, u_red), t, args))

        # `Pᵀ` sums an eliminated DOF's equation into the rows it ties to, so a prescribed DOF that is a
        # tie target loses the row holding its value -- in the reduced residual exactly as in the reduced
        # matrix, and `PᵀMP` refills its (zeroed) mass row. Same pairs as every other reduced path; the
        # time-block helper exists because these callables take `(u, t, args)`, not the state alone.
        mass_red, residual_red, jac_red, mres_red, mjac_red = wrap_reduced_dirichlet_transient(
            periodic, mass_red, residual_red, jac_red, mres_red, mjac_red
        )

        return dataclasses.replace(
            block,
            mass=mass_red,
            residual=residual_red,
            jacobian=jac_red,
            mass_residual=mres_red,
            mass_residual_jac=mjac_red,
            state0=state0_red,
            prolongation=prol,
            metadata=meta,
        )

    op_red = None
    if block.operator_fn is not None:

        def op_red(t, args=None, _p=periodic, _op=block.operator_fn):
            return reduce_matrix_periodic(_p, _op(t, args))

    f_red = None
    if block.forcing_vector_fn is not None:

        def f_red(t, args=None, _p=periodic, _f=block.forcing_vector_fn):
            return reduce_vector_periodic(_p, jnp.asarray(_f(t, args)).reshape(-1))

    M_red = reduce_matrix_periodic(periodic, block.M)
    A_red = reduce_matrix_periodic(periodic, block.A) if block.A is not None else None
    c_red = (
        reduce_vector_periodic(periodic, jnp.asarray(block.affine_bias).reshape(-1))
        if block.affine_bias is not None
        else None
    )
    if periodic.get("dirichlet_reduced"):
        # The reduction destroyed the prescribed rows of BOTH operators: `PᵀAP` loses the unit row and
        # `PᵀMP` refills the mass row that was zeroed so the DOF carries no time derivative. Repair the
        # semidiscrete triple together -- the symmetric elimination of `A` lifts into `c`, so they cannot
        # be repaired separately.
        if A_red is None or c_red is None:
            raise NotImplementedError(
                "jno.fem: a prescribed DOF sits on a non-matching tied/periodic interface of a transient "
                "whose operator or load is rebuilt every step (a runtime-parametric march). The tie "
                "reduction destroys the row holding the prescribed value and the constant-payload repair "
                "does not reach a per-step operator. Make the interface conforming "
                "(`jno.shape.regions(..., conforming=True)`), or move the condition off the tied face."
            )
        M_red, A_red, c_red = impose_reduced_dirichlet(periodic, A_red, c_red, mass=M_red)
        if f_red is not None:
            # The load carries the prescribed value in `c`; the per-step forcing must stay zero on those
            # rows, and `Pᵀ` has just summed free-row source terms into them.
            _fmask = (
                jnp.ones((n_red,), dtype=jnp.asarray(c_red).dtype)
                .at[jnp.asarray([int(d) for d, _v in periodic["dirichlet_reduced"]], dtype=jnp.int32)]
                .set(0.0)
            )

            def f_red(t, args=None, _inner=f_red, _m=_fmask):  # noqa: F811
                return _m * jnp.asarray(_inner(t, args)).reshape(-1)

    return dataclasses.replace(
        block,
        M=M_red,
        A=A_red,
        operator_fn=op_red,
        affine_bias=c_red,
        forcing_vector_fn=f_red,
        state0=state0_red,
        prolongation=prol,
        metadata=meta,
    )


def _concrete(x):
    """``np.asarray(x)`` if ``x`` carries values, else ``None`` (it is a JAX tracer).

    Used to run the *checkable* basis validation only when there is something to check — under
    ``jax.grad``/``jit`` w.r.t. the basis there are no values, and forcing them would raise. The
    two tracer errors are caught by NAME rather than with a bare ``except``: anything else going
    wrong here (a ragged array, a bad dtype) is a real problem and must not be swallowed into a
    silent "skip the validation"."""
    try:
        return np.asarray(x)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return None


def _galerkin_reduction(basis: Any, n_dofs: int, *, ortho_tol: float = 1e-8) -> dict:
    """Wrap a user-supplied Galerkin basis ``U`` as a reduction dict, in the SAME shape the periodic
    tie machinery already consumes -- ``{"P", "kept_nodes", "vec", "is_selection"}``.

    That is the whole trick behind ``fem.solve(basis=U)``: a periodic prolongation and a reduced-order
    basis are the same object (a tall ``n_full x k`` map defining ``P^T A P`` / ``P^T b`` / ``u = P x``),
    so the reduction, the per-mode combinator and the multifield block handling are reused verbatim.

    Two things differ from a periodic ``P`` and are recorded here:

    * ``kept_nodes=None`` -- the columns are not a subset of the full DOFs, so a state is restricted by
      PROJECTION (``P^T u``) rather than by gathering. See :func:`restrict_state`.
    * ``is_selection=False`` -- passed explicitly rather than sniffed, both because a dense basis never
      is one and because sniffing inspects values, which fails when the basis is traced.
    """
    if isinstance(basis, (Placeholder, ModelCall)):
        raise NotImplementedError(
            "jno.fem: fem.solve(basis=...) takes a concrete array. A basis built from jno.np.parameter / "
            "jno.nn.wrap is a trace node, and threading it as a runtime parameter is not wired yet. "
            "A basis differentiated through jax.grad/jit DOES work -- pass the array itself."
        )
    U = jnp.asarray(basis)  # normalise numpy / list / jnp up front; a tracer passes through unchanged
    if U.ndim != 2:
        raise ValueError(f"jno.fem: fem.solve(basis=U) needs a 2-D (n_dofs, k) basis; got shape {tuple(U.shape)}.")
    n, k = int(U.shape[0]), int(U.shape[1])
    if n != int(n_dofs):
        raise ValueError(
            f"jno.fem: the basis has {n} rows but this problem has {n_dofs} DOFs. Its COLUMNS are the modes "
            f"(shape (n_dofs, k)) -- a snapshot matrix is usually (n_snapshots, n_dofs), so it needs "
            "transposing. Note jno.solve.svd(snapshots, k) returns the spatial modes as `Vt.T` for a "
            "(n_snapshots, n_dofs) input, and as `U` for the transpose."
        )
    if not 1 <= k <= n:
        raise ValueError(f"jno.fem: the basis must have 1 <= k <= n_dofs columns; got k={k} against {n} DOFs.")
    if not jnp.issubdtype(U.dtype, jnp.floating):
        # An INTEGER basis passes the orthonormality check (an identity slice is exactly orthonormal)
        # and then silently truncates the reduced solve to integers. A COMPLEX basis is worse: the
        # reduction here is ``UᵀAU``, not the Hermitian ``UᴴAU``, so it is the wrong projection AND it
        # returns a complex field for a real problem. Neither may pass quietly.
        raise ValueError(
            f"jno.fem: fem.solve(basis=U) needs a real floating-point basis; got dtype {U.dtype}. "
            "A complex basis would need the Hermitian reduction UᴴAU (not wired), and an integer one "
            "silently truncates the reduced solve."
        )

    Uc = _concrete(U)
    if Uc is not None:  # these are checkable only when the basis carries values (not under trace)
        if not np.all(np.isfinite(Uc)):
            raise ValueError(
                "jno.fem: fem.solve(basis=U) got a basis containing NaN or Inf. A non-finite column "
                "poisons the whole reduced system, so it is refused here rather than surfacing later as "
                "a NaN solution."
            )
        gram = Uc.T @ Uc
        off = float(np.max(np.abs(gram - np.eye(k))))
        if not np.isfinite(off) or off > ortho_tol:
            raise ValueError(
                f"jno.fem: fem.solve(basis=U) needs an ORTHONORMAL basis (max|UᵀU - I| = {off:.2e}). A "
                "non-orthonormal basis is still a valid Galerkin projection, but restricting an initial "
                "state would then need (UᵀU)⁻¹ and would be silently wrong here. Orthonormalise it "
                "(np.linalg.qr(U)[0], or take it straight from jno.solve.svd, whose factors already are)."
            )
    return {"P": U, "kept_nodes": None, "vec": 1, "is_selection": False}


def _check_bounds_under_reduction(fem_obj: Any, periodic: Any, kind: str) -> None:
    """Refuse a box ``u.bounds(lo, hi)`` that cannot be stated on a reduction's kept unknowns.

    A reduced solve root-finds on ``ũ`` with ``u = P ũ``, and the box is imposed there as the full box
    restricted to the kept DOFs (:meth:`FEM._resolve_bounds_in`). That bounds every eliminated DOF too
    exactly when ``P`` is a weight-1 selection -- each eliminated DOF IS one kept DOF -- and the bound
    is the same on both. Otherwise the restricted box would silently leave eliminated DOFs unbounded:

    * a weighted ``P`` (a non-matching mortar / collocated interface, a hanging node, a slip condition,
      an antiperiodic or Bloch phase): an eliminated value is a combination of kept ones, which a box
      on the kept ones does not bound (mortar weights can even be negative);
    * a box that differs across the tie: the tie makes the two DOFs one unknown, so it cannot hold
      both bounds, and which one wins would be an accident of which side is kept.

    A ``u.i(-1)`` bound is the previous step's field, which lies in the range of ``P`` and so is
    periodic by construction; it is resolved here at zero, which passes.
    """
    if periodic is None or not getattr(fem_obj, "_bound_specs", None):
        return
    from .utils.solver.fem_utils import _is_selection, _periodic_blocks, restrict_state_periodic

    blocks, off_f, off_r = _periodic_blocks(periodic)
    main = np.zeros(int(off_f[-1]), dtype=np.int64)
    for i, b in enumerate(blocks):
        P = b.get("P")
        weight_one = (
            P is not None
            and hasattr(P, "indices")
            and b.get("kept") is not None
            and _is_selection(P)
            and bool(np.all(np.asarray(P.data) == 1.0))
        )
        if not weight_one:
            raise NotImplementedError(
                f"jno.fem: `.bounds(lo, hi)` together with a {kind} whose elimination is WEIGHTED (a "
                "non-matching mortar or collocated interface, a hanging node, a slip condition, or an "
                "antiperiodic / Bloch phase). The box is imposed on the kept unknowns, and there it does "
                "not bound an eliminated value that is a combination of them. Make the tied interface "
                "conforming (`jno.shape.regions(..., conforming=True)`), or drop one of the two."
            )
        idx = np.asarray(P.indices)
        main[int(off_f[i]) + idx[:, 0]] = int(off_r[i]) + idx[:, 1]
    lo, hi = fem_obj._resolve_bounds(jnp.zeros((int(fem_obj.dofs),)))
    for side, full in (("lower", np.asarray(lo)), ("upper", np.asarray(hi))):
        kept = np.asarray(restrict_state_periodic(periodic, jnp.asarray(full)))
        disagree = ~np.isclose(full, kept[main], rtol=1e-12, atol=1e-12)
        if periodic.get("coupling") == "constant_tie":
            # A DOF tied to a constant with no bound of its own takes the constant's: u_s = U, so U's box
            # bounds it exactly. Only a bound declared on BOTH sides can conflict.
            disagree &= np.isfinite(full)
        bad = np.flatnonzero(disagree)
        if bad.size:
            d = int(bad[0])
            raise ValueError(
                f"jno.fem: the {side} bound of `.bounds(lo, hi)` differs across the {kind}: DOF {d} has "
                f"{full[d]:.6g}, but the DOF it is tied to has {kept[main[d]]:.6g} ({bad.size} DOF(s) "
                "disagree). The tie makes them ONE unknown, which cannot hold two bounds. Make the bound "
                "periodic too (the same value on both tied faces), or drop the tie."
            )


def reduce_op_periodic(op: Any, mode: str, periodic: dict) -> Any:
    """Apply the periodic Galerkin reduction ``P`` to a FEM operator, recursing into composite ops.

    One combinator over every :class:`FEM` ``_op`` representation, so a periodic tie composes with each
    feature without a per-combination branch:

    * ``"transient"`` -- eager reduction of the ``SemidiscreteTimeBlock`` (``P^T M P``, ``P^T A P``,
      runtime ``operator_fn``/``forcing_vector_fn``, restricted ``state0``) via
      :func:`_reduce_transient_block_periodic`.
    * ``"complex"`` (steady) -- ``op`` is a ``(re, im)`` tuple of real systems that share **one** FE
      space, hence **one** ``P``; each leg is reduced with the *same* ``periodic`` so the
      real-equivalent block ``[[A_r, -A_i], [A_i, A_r]]`` is preserved exactly. (A complex *transient*
      needs no case here: it is fused into a single 2n ``"transient"`` block at assembly, and
      :func:`_reduce_transient_block_periodic` duplicates ``P`` into ``blkdiag(P, P)`` for it.)
    * ``"linear"`` (a raw ``(A, b)``) and ``"nonlinear"`` (a residual operator) -- returned unchanged;
      these reduce lazily at solve time in :meth:`FEM.solve` (``P^T A P`` on the BCOO operator, or the
      ``P^T r(P·)`` residual wrap), which keeps the operator sparse and the residual matrix-free.
    """
    if mode == "complex":
        return tuple(reduce_op_periodic(leg, "linear", periodic) for leg in op)
    if mode == "transient":
        return _reduce_transient_block_periodic(op, periodic)
    return op


class Coupling:
    """INTERNAL: a **nonlocal** residual term, what ``jno.fem`` lowers a nonlocal term written as math to
    (``d.irradiation(T)``, see :mod:`jno.domain.radiation`; the equation of a constant unknown). Not public API:
    the user writes the term, never the residual function.

    ``residual_fn(u) -> (n_dofs,)`` is pure JAX and is ADDED to the assembled residual,
    ``R(u) = R_local(u) + sum_k coupling_k(u)``: a linear local form is promoted to a nonlinear residual operator,
    a nonlinear one gains the term. The contribution is zeroed on Dirichlet-pinned DOFs. ``field_key=`` makes it
    act on one field's DOF sub-block (it receives and returns that field's sub-vector; scalar P1 only).
    ``params=[...]`` names trainable parameters read only inside the residual, which then takes a second argument,
    the ``{name: value}`` dict. ``_support`` (the DOFs it reads and writes, exactly) gives it an assembled tangent
    block; ``_tangent_block`` (optional) forms that block itself instead of by JVPs."""

    def __init__(self, residual_fn: Callable, *, name: str = "coupling", field_key: Any = None, params=None):
        # residual_fn: (u_flat,) -> (n_dofs,), or (u_flat, {name: value}) -> (n_dofs,) when params are declared
        self.residual_fn = residual_fn
        self.name = str(name)
        self.field_key = field_key
        self.params = list(params or [])  # jno.np.parameter nodes used only inside this coupling
        # The DOFs (of its field block) this coupling reads and writes, when known EXACTLY -- set by
        # `enclosure.load`. With it, jno.fem assembles the coupling's Jacobian as a dense block on those
        # DOFs next to the sparse local tangent; without it the solve stays matrix-free (see _wrap_couplings).
        self._support = None
        # Optional exact tangent: `_tangent_block(u_field) -> (k, k)`, d residual[support] / d u[support] in the
        # field's own indexing (set with `_support`; used in place of the k JVPs, see _with_coupling_block).
        self._tangent_block = None

    def __repr__(self):
        return f"Coupling({self.name!r})"


#: Above this many bytes the dense coupling block of an assembled tangent is logged as a WARNING, not as
#: info: it is still built (there is no cap -- what fits depends on the machine), but the user should know.
_COUPLING_BLOCK_WARN_BYTES = 256 * 2**20


def _coupling_support(couplings, slices):
    """The global DOFs every coupling reads and writes, sorted -- or None when one did not declare its support."""
    parts = []
    for c, (lo, _hi) in zip(couplings, slices):
        sup = getattr(c, "_support", None)
        if sup is None:
            return None
        parts.append(lo + np.asarray(sup, dtype=np.int64).reshape(-1))
    return unique_values(np.concatenate(parts)) if parts else None


def _analytic_blocks(couplings, slices, pick=lambda args: args):
    """``[(lo, hi, dofs, block_fn)]`` for :func:`_with_coupling_block` when EVERY coupling states its own tangent
    block (``_tangent_block`` and ``_support``), else None (the block then comes from JVPs). ``block_fn(u_slice,
    args)`` calls the coupling's block, with its runtime parameters ``pick(args)`` (the ``{name: value}`` dict) when
    it declared ``params``."""
    out = []
    for c, (lo, hi) in zip(couplings, slices):
        fn = getattr(c, "_tangent_block", None)
        if fn is None or getattr(c, "_support", None) is None:
            return None
        call = (lambda us, args, f=fn: f(us, pick(args) or {})) if c.params else (lambda us, args, f=fn: f(us))
        out.append((lo, hi, np.asarray(c._support), call))
    return out


def _with_coupling_block(local_jacobian, coupling_residual, support, n, names, log, analytic=None, pinned=None):
    """``J(u, args) = J_local(u, args) + B(u, args)``: the assembled local tangent plus the couplings' Jacobian
    as a dense ``k x k`` block on their declared ``support`` (k DOFs), in ONE BCOO.

    ``B`` comes from forward-mode AD of the coupling residual restricted to the support: k JVPs per call,
    exact, and differentiable like everything else. When every coupling supplies its own tangent block
    (``analytic``: ``[(lo, hi, dofs, block_fn)]``, ``block_fn(u[lo:hi], args)`` the block on its ``dofs`` of the
    field slice ``[lo:hi]``, as ``Coupling._tangent_block`` gives it -- the radiation term does; see
    :func:`_analytic_blocks`), those are summed instead: no JVPs, and
    the rows in ``pinned`` are zeroed as the residual's are. It is exact only because the support is: every coupling
    reads and writes nothing outside it (``enclosure.load`` declares the nodes its gathers read and its
    scatter writes). Entries that coincide with the local tangent's are summed by the solvers
    (``sum_duplicates``), so the two need not be merged here."""
    S = np.asarray(support, dtype=np.int64)
    k = int(S.size)
    nbytes = 8 * k * k
    msg = (
        f"jno.fem: the coupling(s) {names} get an assembled tangent: a dense {k} x {k} block on the DOFs they "
        f"couple ({nbytes / 2**20:.1f} MB) next to the sparse local tangent, "
        + ("recomputed analytically per Newton step." if analytic else f"recomputed by {k} JVPs per Newton step.")
    )
    if nbytes > _COUPLING_BLOCK_WARN_BYTES:
        log.warning(msg + " It is large; if it does not fit, the allocation will fail where it is built.")
    else:
        log.info(msg)
    S_j = jnp.asarray(S, dtype=jnp.int32)
    block_idx = np.stack([np.repeat(S, k), np.tile(S, k)], axis=1)  # row-major, matching B.reshape(-1)
    # each analytic block's rows/columns within the support
    blocks = [(lo, hi, jnp.asarray(np.searchsorted(S, lo + np.asarray(dofs))), fn) for lo, hi, dofs, fn in analytic or ()]

    def jacobian(u, args=None):
        import jax.experimental.sparse as jsparse

        u = jnp.asarray(u).reshape(-1)
        J_loc = local_jacobian(u, args)
        if blocks:
            B = jnp.zeros((k, k), dtype=u.dtype)
            for lo, hi, pos, block_fn in blocks:
                B = B.at[pos[:, None], pos[None, :]].add(block_fn(u[lo:hi], args))
            if pinned is not None:
                B = jnp.where(jnp.isin(S_j, pinned)[:, None], 0.0, B)
        else:
            B = jax.jacfwd(lambda us: coupling_residual(u.at[S_j].set(us), args)[S_j])(u[S_j])  # B[i, j] = dc_Si/du_Sj
        data = jnp.concatenate([J_loc.data, B.reshape(-1).astype(J_loc.data.dtype)])
        idx = jnp.concatenate([J_loc.indices, jnp.asarray(block_idx, dtype=J_loc.indices.dtype)])
        return jsparse.BCOO((data, idx), shape=(n, n))

    return jacobian


def _check_movable_bc_nodes(domain: Any, dirichlet_raw: Any, boundary_terms: Any) -> None:
    """Warn when a boundary condition is anchored to nodes the optimiser is allowed to MOVE.

    A region named by a spatial predicate is resolved to node IDS once, here, and those ids carry
    the condition for the rest of the run. That is the right thing on a static mesh. Combine it with
    ``Variable.trainable()`` on the coordinates and it becomes a trap: the nodes drift, the ids stay
    bound, and the condition silently stops describing the geometry its predicate names. Nothing
    fails -- the solve is well posed at every step -- so the only way to notice is to re-solve the
    saved mesh independently and find a different answer.

    Measured on a 3-D bracket whose relocation predicate accidentally promoted 175 boundary nodes:
    the bolt clamp went from 146 nodes to 106 still on the hole wall, and the reported compliance
    was 4.6412 against 5.2876 from an independent solve of the same mesh and density -- a 13.9 %
    error that grew with every iteration and was invisible from inside the run.

    Only BOUNDARY nodes are reported. A Dirichlet or Neumann condition lives on boundary facets, so
    a movable interior node satisfying the predicate carries nothing and is not a conflict; counting
    it produces phantom warnings (measured: 6-8 per snapshot on a mesh whose supports were provably
    invariant).

    Set ``domain._allow_moving_bc = True`` to silence it -- shape optimisation that deliberately
    drives a loaded or supported surface is legitimate, and should say so explicitly.
    """
    specs = getattr(domain, "_trainable_coords", None)
    if not specs or getattr(domain, "_allow_moving_bc", False):
        return
    movable: set = set()
    for sp in specs:
        movable.update(int(i) for i in np.asarray(sp["ids"]).reshape(-1))
    if not movable:
        return
    preds = getattr(domain, "_tag_predicates", {}) or {}
    regions = {r for (_fk, r, *_rest) in (dirichlet_raw or [])}
    regions |= set(boundary_terms or {})
    regions = sorted(r for r in regions if preds.get(r) is not None)
    if not regions:
        return

    try:
        cells = np.asarray(domain._cells_p1())
        pts = np.asarray(domain.mesh.points)
    except Exception:  # no P1 view / no mesh -- nothing to check against
        return
    dim = int(getattr(domain, "dimension", 0) or 0)
    nv = cells.shape[1] if cells.ndim == 2 else 0
    if (dim, nv) == (2, 3):
        combos = ((0, 1), (1, 2), (2, 0))
    elif (dim, nv) == (3, 4):
        combos = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    else:
        return  # only simplices: a facet of a quad/hex is not a column subset, do not guess
    facets = np.sort(np.stack([cells[:, list(c)] for c in combos], axis=1), axis=-1)
    facets = facets.reshape(-1, len(combos[0]))
    _uniq, _cnt = np.unique(facets, axis=0, return_counts=True)
    bnodes = unique_values(_uniq[_cnt == 1])
    if bnodes.size == 0:
        return
    coords = pts[bnodes]
    hits = {}
    for r in regions:
        cols = [coords[:, i] for i in range(min(dim, coords.shape[1]))]
        try:
            mask = np.asarray(preds[r](*cols), dtype=bool).reshape(-1)
        except TypeError:
            mask = np.asarray(preds[r](*cols[:2]), dtype=bool).reshape(-1)
        except Exception:
            continue  # a predicate this resolver cannot evaluate is not evidence of a conflict
        if mask.shape[0] != bnodes.shape[0]:
            continue
        overlap = movable.intersection(int(i) for i in bnodes[mask])
        if overlap:
            hits[r] = (len(overlap), int(mask.sum()))
    if not hits:
        return
    detail = ", ".join(f"{r!r}: {n} of {tot} nodes" for r, (n, tot) in hits.items())
    msg = (
        f"jno.fem: a boundary condition is anchored to nodes that Variable.trainable() lets the "
        f"optimiser MOVE ({detail}). The region is resolved to node ids once, now, so those ids keep "
        f"the condition even after they drift away from the geometry the predicate describes -- and "
        f"nothing will fail: the reported objective simply stops being the objective of the mesh you "
        f"save. Exclude the BC-carrying surface from the trainable region (leave a margin, so no free "
        f"node can drift INTO it either), or set domain._allow_moving_bc = True if moving it is the "
        f"point."
    )
    log = getattr(domain, "log", None)
    if log is not None and hasattr(log, "warning"):
        log.warning(msg)
    else:  # pragma: no cover - domains always carry a logger in practice
        import warnings

        warnings.warn(msg, stacklevel=2)


def _wrap_couplings(domain: Any, fem_obj: "FEM", couplings: List["Coupling"]) -> "FEM":
    """Fold nonlocal :class:`Coupling` terms into ``fem_obj``'s residual: ``R(u) = R_local(u) + sum_k c_k(u)``,
    zeroed on the Dirichlet-pinned DOFs. A *linear* local form is promoted to a nonlinear residual operator
    (so ``fem.solve()`` uses ``newton_krylov``); a *nonlinear* one gains the extra term. A coupling with a
    ``field_key`` acts on that field's DOF sub-block (multifield, e.g. radiation on T in a heat+flow system);
    without one it acts on the whole vector (single field). For a **transient** form the coupling enters each
    implicit step: a nonlinear time block gains the term in its residual, a linear one is promoted to a
    nonlinear (backward-Euler) block -- so e.g. enclosure radiation over a heating cycle solves in-residual.
    On a step-history form (``.i(k)`` / ``.evolves`` over ``domain(tau=...)``) the coupling enters every
    load step's residual: the wrapped operator keeps the history layout and state readout that make
    ``fem.solve()`` march, and passes the step's load-path time through to the local residual."""
    if fem_obj._mode not in ("linear", "nonlinear", "transient"):
        raise NotImplementedError(f"jno.fem: nonlocal Coupling terms are not supported for mode {fem_obj._mode!r}.")
    n = int(fem_obj.dofs)
    # EVERY constrained row, not only the constant-valued ones: a row whose held value moves with τ / t
    # (`u(right) - (0.5 + tau)`) or rides the runtime args (`u(left) - g`, a net profile) has no constant
    # pair either, and a contribution left on it is added to its `u - g` -- measured: a coupling of 0.1
    # held such a wall at 0.4 where 0.5 was prescribed. The operator's own declaration joins in for the
    # paths that do not stash on the domain (1-D).
    _d = _essential_dof_ids(domain, fem_obj._op)
    d_dofs = jnp.asarray(_d, dtype=jnp.int32) if _d.size else None

    # Resolve each coupling's target DOF slice. A `field_key` selects one field's block [off_k:off_{k+1}]
    # (authoritative order: domain._fem_native_field_keys; boundaries: fem_obj.offsets) -- the coupling then
    # sees and returns *that field's* sub-vector, so the same residual (e.g. gap.field/load on the scalar T
    # nodes) works whether T stands alone or is one field of a coupled system. No field_key -> whole vector.
    offsets = fem_obj.offsets
    field_keys = getattr(domain, "_fem_native_field_keys", None)

    def _slice_for(c):
        if c.field_key is None or not offsets or not field_keys:
            return 0, n
        if c.field_key not in field_keys:
            raise ValueError(f"jno.fem: Coupling field_key {c.field_key!r} is not among the fields {list(field_keys)}.")
        k = field_keys.index(c.field_key)
        return int(offsets[k]), int(offsets[k + 1])

    slices = [_slice_for(c) for c in couplings]

    def coupling_residual(u, args=None):  # sum of the per-coupling contributions, zeroed on pinned rows
        u = jnp.asarray(u).reshape(-1)
        total = jnp.zeros((n,), dtype=u.dtype)
        for c, (lo, hi) in zip(couplings, slices):
            u_c = u[lo:hi]  # the targeted field's sub-block (whole vector when no field_key)
            # a coupling that declared `params=[...]` reads them from the threaded {name: value} dict
            contrib = c.residual_fn(u_c, args or {}) if c.params else c.residual_fn(u_c)
            total = total.at[lo:hi].add(jnp.asarray(contrib, dtype=u.dtype).reshape(-1))
        return total if d_dofs is None else total.at[d_dofs].set(0.0)

    # Merge parameters declared on the couplings into the operator's runtime params so they appear in the
    # solve's runtime args (and thus as trainable inputs of the fem.solve() FunctionCall) -- the trace walk
    # that finds weak-form params never sees an opaque coupling function. `_collect_runtime_parameter_exprs`
    # keys by name and raises on a name reused for a different parameter, so a param shared with the weak
    # form is deduped.
    from .utils.solver.parametric_helpers import _collect_runtime_parameter_exprs

    def _merge_coupling_params(base):
        out = dict(base or {})
        for c in couplings:
            for p in c.params:
                _collect_runtime_parameter_exprs(p, out)
        return out

    if fem_obj._mode == "transient":
        # Inject the coupling into the implicit time step. The step prefers the nonlinear payload
        # (M(t)(u_next-u)/dt + R(u_next,t,args)=0, matrix-free Newton-Krylov), so a nonlinear block just
        # gains the term; a linear block (M u_dot + A u = c + f) is promoted to that nonlinear (backward-
        # Euler) form with R(u,t,args) = A(t,args) u - c - f(t,args) + coupling. Periodic transient runs in
        # a reduced DOF space the coupling cannot address, so it is refused.
        block = fem_obj._op
        if getattr(block, "prolongation", None) is not None:
            raise NotImplementedError("jno.fem: transient Coupling is not supported together with periodic ties.")
        block.runtime_parameter_exprs = _merge_coupling_params(getattr(block, "runtime_parameter_exprs", {}))
        if block.is_nonlinear():
            _base = block.residual

            def _t_residual(u, t, args=None, _b=_base):
                return jnp.asarray(_b(u, t, args)).reshape(-1) + coupling_residual(u, args)

            block.residual = _t_residual
            # The step tangent gains the coupling's block too, as on a steady form: left as the local tangent
            # alone, the per-step Newton ran on a Jacobian without the coupling and diverged (an enclosure-
            # radiation march grew its residual to NaN in the first step from a steady start). Without a
            # declared support there is no assembled block, so the step goes matrix-free.
            _jloc = getattr(block, "jacobian", None)
            if _jloc is not None:
                support = _coupling_support(couplings, slices)
                if support is None:
                    block.jacobian = None
                else:
                    _an = _analytic_blocks(couplings, slices, lambda ta: ta[1])  # the step's args are (t, args)
                    from .utils.logger import get_logger

                    _jw = _with_coupling_block(
                        lambda u, ta, _j=_jloc: _j(u, ta[0], ta[1]),
                        lambda u, ta: coupling_residual(u, ta[1]),
                        support, n, [c.name for c in couplings], get_logger(),
                        _an, d_dofs,
                    )  # fmt: skip

                    def _t_jacobian(u, t, args=None, _jw=_jw):
                        return _jw(u, (t, args))

                    block.jacobian = _t_jacobian
        else:  # promote the linear payload -> nonlinear so the coupling enters the backward-Euler step
            _M, _A, _opfn = block.M, block.A, block.operator_fn
            _fvfn, _cbias = block.forcing_vector_fn, block.affine_bias

            def _operand(x):
                return x if hasattr(x, "todense") else jnp.asarray(x)

            def _t_mass(t, args=None, _m=_M):
                return _m

            def _t_residual(u, t, args=None):
                u = jnp.asarray(u).reshape(-1)
                A = _operand(_opfn(t, args or {}) if _opfn is not None else _A)
                c = 0.0 if _cbias is None else jnp.asarray(_cbias, u.dtype).reshape(-1)
                f = 0.0 if _fvfn is None else jnp.asarray(_fvfn(t, args or {}), u.dtype).reshape(-1)
                return (A @ u) - c - f + coupling_residual(u, args)

            block.mass, block.residual = _t_mass, _t_residual
        return fem_obj

    op = fem_obj._op
    rpe = _merge_coupling_params(getattr(op, "runtime_parameter_exprs", {}))
    # An ASSEMBLED tangent for the coupled residual, when every coupling declared exactly which DOFs it
    # touches: the local tangent plus a dense block on those DOFs. Without it the solve stays matrix-free
    # (Newton-Krylov), and `newton(direct=True)` materialises the whole Jacobian densely instead.
    support = _coupling_support(couplings, slices)
    _names = [c.name for c in couplings]
    # every coupling that can state its own tangent block does (no JVPs); one that cannot sends all to autodiff
    _analytic = _analytic_blocks(couplings, slices)
    from .utils.logger import get_logger

    _log = get_logger()
    if fem_obj._mode == "linear":
        # local residual R_local(u, args) = A(args) u - b(args)
        def residual(u, args=None, _op=op):
            u = jnp.asarray(u).reshape(-1)
            if isinstance(_op, FemLinearSystem):
                A, b = _op.evaluate(args)
            else:  # raw (A, b) tuple (non-parametric)
                A, b = _op
            return (A @ u) - jnp.asarray(b).reshape(-1) + coupling_residual(u, args)

        def local_jacobian(u, args=None, _op=op):
            return _op.evaluate(args)[0] if isinstance(_op, FemLinearSystem) else _op[0]

        jac = None
        _A = op.A if isinstance(op, FemLinearSystem) else op[0]  # None: formed per call by a parametric operator_fn
        if support is not None and (_A is None or hasattr(_A, "indices")):
            jac = _with_coupling_block(local_jacobian, coupling_residual, support, n, _names, _log, _analytic, d_dofs)
        fem_obj._op = FemResidualOperator(residual, jacobian_fn=jac, size=n, runtime_parameter_exprs=rpe)
        # The promoted operator states its essential rows like every other residual operator does, so an
        # extrapolating driver (`staggered(over_relax>1)`) leaves them on their prescribed values.
        fem_obj._op.dirichlet_dofs = d_dofs
        fem_obj._mode = "nonlinear"
        fem_obj._A = fem_obj._b = None
    else:  # already a nonlinear residual operator -> add the coupling
        base_residual = op.residual

        # `*rest` carries the load-path time: a step-history form's residual is `R(u, args, tau)`, called
        # so by the `domain(tau=...)` march. A keyword default here swallowed it -- tau landed in `_base`.
        def residual(u, args=None, *rest, _base=base_residual):
            return jnp.asarray(_base(u, args, *rest)).reshape(-1) + coupling_residual(u, args)

        base_jac = getattr(op, "jacobian", None)
        jac = None
        if support is not None and base_jac is not None:
            jac = _with_coupling_block(base_jac, coupling_residual, support, n, _names, _log, _analytic, d_dofs)
        wrapped = FemResidualOperator(
            residual, jacobian_fn=jac, size=n, runtime_parameter_exprs=rpe, metadata=getattr(op, "metadata", None)
        )
        # Everything else the assembler hung on the operator describes the SAME problem and must survive
        # the wrap: the step-history layout and state readout that make `fem.solve()` march a
        # `domain(tau=...)` grid (dropped, the march never started and the first residual raised on an
        # unbuffered `u.i(-1)`), the load-path fields, the derived-field rules, the contact search and
        # the Dirichlet DOF set. Only what the wrap changes is not copied: the residual; the tangent,
        # which gains the coupling block above when the couplings declared their support and is dropped
        # otherwise (the solve then goes matrix-free); and the runtime parameters, now merged with the
        # coupling's.
        for _k, _v in vars(op).items():
            if _k not in ("residual", "jacobian", "runtime_parameter_exprs"):
                setattr(wrapped, _k, _v)
        if d_dofs is not None:
            wrapped.dirichlet_dofs = d_dofs  # the full set the coupling is zeroed on (see above)
        fem_obj._op = wrapped
    return fem_obj


# ---------------------------------------------------------------------------
# the driver
# ---------------------------------------------------------------------------
def _host_assembly_scope():
    """Assembly runs on the HOST unless the caller has said otherwise.

    The element loop allocates temporaries far larger than the matrix it produces, so on a GPU it
    exhausts the card at roughly a third of the size the finished operator occupies happily -- a
    527k-DOF mixed N1E x Lagrange operator is 0.77 GB and fits easily, while assembling it on an 8 GB
    card dies. Host RAM is the plentiful resource (~6 GB per million DOFs); the device's job is the
    solve, and ``jax.device_put`` across backends is traceable with ``jax.grad`` differentiating
    through it, so nothing about the split costs differentiability.

    It is also no slower for a one-shot build: assembling a 43k-DOF Poisson takes 4.02 s on the host
    against 4.98 s on the device, and the mixed N1E form 9.28 s against 11.00 s. The device wins only
    on REPEATED assembly of a heavy form once compilation has amortised (5.60 s vs 3.69 s), which is
    what the override is for -- an out-of-memory failure is fatal, a slower Newton loop is not.

    Deliberately not a ``jno.fem`` argument. ``jax.default_device`` is JAX's own way of saying where
    work goes, so an explicit one wins and this default applies only when none was expressed.
    """
    if jax.config.jax_default_device is not None:
        return contextlib.nullcontext()  # the caller expressed a preference; it wins
    if jax.default_backend() == "cpu":
        return contextlib.nullcontext()  # nothing to move away from
    from .utils.solver.placement import _host_devices

    hosts = _host_devices()  # empty under JAX_PLATFORMS=cuda: assemble on the device then
    return jax.default_device(hosts[0]) if hosts else contextlib.nullcontext()


def _refuse_point_indexing(constraints: Any) -> None:
    """Refuse ``expr[i]`` on a derived FE expression, naming ``expr[..., i]``.

    A subscript indexes the leading axis, as in NumPy. On an expression built from FE symbols (``grad(u, X)``,
    ``u * k``) that axis is the quadrature points at assembly, so ``grad(u, [x, y])[0]`` is not the x-derivative:
    it used to reach the assembler and die there on a raw broadcast error. The symbols themselves (``u[i]``,
    ``v[i]``, ``u(region)[i]``, bound views) read an integer subscript as a component and are not affected."""
    for c in constraints:
        for node in _walk(_bare(c)):
            key = getattr(node, "getitem_key", None)
            if key is None or getattr(node, "_name", None) != "getitem" or any(k is Ellipsis for k in key):
                continue
            base = node.args[0] if getattr(node, "args", None) else None
            if base is None or isinstance(base, (TrialFunction, TestFunction)):
                continue
            if any(isinstance(n, (TrialFunction, TestFunction)) for n in _walk(base)):
                raise ValueError(
                    f"jno.fem: `expr[{', '.join(map(repr, key))}]` on an expression built from FE symbols indexes "
                    "its POINT axis (the quadrature points), not a component. For component i write "
                    "`expr[..., i]`, e.g. `grad(u, [x, y])[..., 0]` for the x-derivative."
                )


#: Domains whose `_fem_tied_constants` hand-over was set by the build in progress; `fem()` clears them on
#: exit so a build that raised before assembling cannot leak a constant into a later, unrelated assembly.
_TIED_CONSTANT_DOMAINS: List[Any] = []


def _essential_dof_ids(domain: Any, op: Any) -> np.ndarray:
    """Every DOF carrying an essential condition, sorted: constant-valued, time-varying and args-driven rows,
    plus the ones the operator declares itself (the paths that do not stash on the domain, 1-D)."""
    d = [int(p[0]) for p in (getattr(domain, "_fem_native_dirichlet_pairs", None) or [])]
    for dofs, _node, _coords in getattr(domain, "_fem_native_dirichlet_tv", None) or []:
        d.extend(int(i) for i in np.asarray(dofs).reshape(-1))
    d.extend(int(i) for i in getattr(domain, "_fem_native_dirichlet_args_dofs", None) or [])
    op_d = getattr(op, "dirichlet_dofs", None)
    if op_d is not None:
        d.extend(int(i) for i in np.asarray(op_d).reshape(-1))
    return np.asarray(unique_values(np.asarray(d, dtype=np.int64)), dtype=np.int64) if d else np.zeros(0, np.int64)


# docstring-from: jno._fem._fem_impl
def fem(
    constraints: Any,
    *,
    quad_degree: int | None = None,
    chunk: Any = None,
    quadrature: str | None = None,
    matrix_free: bool = False,
    _dd_overlap: bool = False,
) -> FEM:
    """Assemble a flat list of traced residuals into an :class:`FEM`: the finite-element front door.

    The term list is the whole problem: weak terms (those containing a test function), essential
    conditions ``u(region) - g``, initial conditions, ties and pins. Linear or nonlinear, steady or
    transient is read off the terms, not configured::

        u = d.unknown(); v = u.test()
        grad = lambda w: jno.np.jacobian(w, [x, y])
        fem = jno.fem([jno.np.inner(grad(u), grad(v)) - f * v,   # -Δu = f, weak form
                       u(xb, yb) - 0.0])                          # u = 0 on the boundary
        sol = fem.solve()                                         # differentiable

    Args:
        constraints: A residual expression or list of them. Weak terms (containing the test function)
            and essential conditions (``u(region) - g``) are auto-classified.
        quad_degree: Quadrature degree. Omitted (the default), it is ``2 x order`` of the field -- what
            integrates its mass term exactly (6 for a Hermite beam, 12 for Argyris, ...). Given, it is
            used as written, also below that: a form with only gradients of a P1 field is exact at
            degree 0, at a quarter of the points in 3-D. A degree below the default is reported once
            with what it integrates inexactly. The element type is derived from the domain's dimension
            and the trial's ``order``.
        chunk: Cells per chunk in the element assembly loop. ``None`` (the default) sizes it from the
            device — see below; ``False`` runs one ``vmap`` over every cell (the old behaviour); a
            positive int pins the cell count. A single ``vmap`` over every cell materialises the whole
            batched intermediate at once, and on a 3-D mesh that intermediate — not the assembled
            operator — is what sets the memory ceiling. Chunking capped the peak of a 3-D nonlinear
            solve at 509 MiB where it had been 2324 MiB, for roughly 15% more assembly time. The default
            needs no tuning: a chunk may use ~0.15% of device memory, so the same problem that must be
            split on an 8 GB card runs unsplit — and therefore at full speed — on an 80 GB one. Pin it
            when you know better than the heuristic: a very large per-cell block, an unusual device, or
            to reproduce the unchunked behaviour exactly. This lives on ``jno.fem`` rather than on
            ``fem.solve`` because it is an assembly-time decision: the steady-linear operator is built
            here, before any solve. Setting it on a problem whose assembler has no element loop (1-D,
            non-nodal) is an error rather than a silent no-op.

        quadrature: ``"gll"`` integrates every term of a quadrilateral or hexahedral Lagrange field of degree
            ``k`` with the Gauss-Lobatto-Legendre rule at its own nodes (``k + 1`` points per axis, exact to
            degree ``2k - 1``): the spectral-element rule, under which the mass matrix is diagonal (exact
            lumping) and the stiffness of an affine cell stays exact. ``None`` (the default) is the Gauss rule
            of ``quad_degree``. See docs/methods/spectral.md.
        matrix_free: ``True`` applies a steady linear operator through its element residual and never stores
            it: ``fem.operator`` is ``(A, b)`` with ``A`` a matvec (``A @ v``, ``A.diag()``, ``A.T``), solved by
            Jacobi-preconditioned BiCGStab or the Krylov slot you pass (``linear=jno.solve.cg()``). On a
            quadrilateral or hexahedral field of degree ``k >= 3`` the apply is sum-factorised, ``O(k^(d+1))``
            per cell, and the memory is the mesh: the stored matrix of a Q5 hexahedral Poisson holds 322
            entries per DOF. A direct solver or a matrix-based preconditioner has nothing to factor and
            raises. A nonlinear form is solved by Newton-Krylov: each step applies the tangent as a JVP of the
            residual and preconditions it with the tangent's diagonal (sum-factorised too), so no tangent is
            ever assembled; ``jno.solve.newton(direct=True)`` assembles it anyway on a steady form. A transient
            form with constant boundary values marches on every time scheme with the mass stored as its
            diagonal (GLL) or applied, a nonlinear one by a Newton-Krylov solve per implicit step. Not for
            periodic ties or complex fields.

    Returns:
        FEM: the assembled problem; call :meth:`FEM.solve`, :meth:`FEM.eigs` or read ``fem.operator``.
    """
    if quadrature not in (None, "gll"):
        raise ValueError(f"jno.fem(quadrature={quadrature!r}): use None (Gauss) or 'gll' (Gauss-Lobatto-Legendre).")
    # This wrapper only scopes `chunk=` over the assembly: the element-chunk policy has to be in force while
    # the assembler builds its closures (it is captured there, not read when they later run), and threading a
    # parameter through every `assemble_fem_native` call site to say the same thing would be churn.
    from .utils.solver import fem_utils as _fn  # the chunk policy's home; both assemblers read it

    prev, prev_consumed = _fn._CHUNK_OVERRIDE[0], _fn._CHUNK_CONSUMED[0]
    prev_quad, prev_reported = _fn._QUAD_EXPLICIT[0], set(_fn._QUAD_REPORTED)
    prev_rule, prev_mf = _fn._QUAD_RULE[0], _fn._MATRIX_FREE[0]
    _fn._QUAD_RULE[0] = quadrature
    _fn._MATRIX_FREE[0] = bool(matrix_free)
    _fn._CHUNK_OVERRIDE[0] = _fn.normalize_chunk(chunk)
    from ._strong_form import _refuse_inside

    _refuse_inside(constraints if isinstance(constraints, (list, tuple)) else [constraints], "jno.fem")
    _fn._CHUNK_CONSUMED[0] = False
    _fn._QUAD_EXPLICIT[0] = quad_degree is not None
    _fn._QUAD_REPORTED.clear()
    lowered = _lower_unknowns(list(constraints) if isinstance(constraints, tuple) else constraints)
    from .utils.solver.nodal_trial import NetworkTrialResidual, split_network_trial

    split = split_network_trial(lowered)
    if split is not None:  # u = net(rho).field in the unknown's place: assemble with the FE trial, return its residual
        inner = fem(split["constraints"], quad_degree=quad_degree, chunk=chunk, _dd_overlap=_dd_overlap)
        if inner.mode != "linear":
            raise NotImplementedError(
                f"jno.fem: a network field trial (u = net(rho).field.bind(...)) needs a form linear in u; this one "
                f"assembles as {inner.mode!r}. Nonlinear forms are not supported on this route yet."
            )
        from .utils.logger import get_logger

        out = NetworkTrialResidual(inner, split["network"], split["data"])
        get_logger().info(f"jno.fem: network field trial, the loss is the FE residual of its output ({out!r})")
        return out
    try:
        with _host_assembly_scope():
            from .domain.equations import lower_complex_terms, lower_initial_values, lower_integral_equations
            from .domain.mapping import lower_mapped_regions
            from .domain.radiation import lower_radiation_terms

            # `d.unknown()` fields became their trial symbols above: every lowering below sees TrialFunctions
            _terms = lowered
            from .utils.solver.mass_redistribution import check_markers

            check_markers(_terms)  # a `.redistribute(tag)` off an inertia term would be silently ignored
            _terms, _initial_used = lower_initial_values(lower_complex_terms(_terms))
            _terms = lower_integral_equations(_terms)
            out = _fem_impl(
                _lower_unknowns(lower_mapped_regions(lower_radiation_terms(_terms))),
                quad_degree=quad_degree,
                _dd_overlap=_dd_overlap,
            )
        out._attach_watch = _attach_watch(constraints)
        out._initial_used = _initial_used  # the initial states baked into a transient form (initialize)
        out._rebuild_kwargs = {"quad_degree": quad_degree, "chunk": chunk, "_dd_overlap": _dd_overlap}
        if chunk is not None and not _fn._CHUNK_CONSUMED[0]:
            # Refuse rather than ignore: the 1-D and non-nodal assemblers have their own element
            # loops and none of them chunk, so an explicit request there would quietly do nothing.
            raise ValueError(
                "jno.fem: chunk= was given, but this problem routes to an assembler with no chunked "
                "element loop -- the 1-D assembler is the remaining one. Drop chunk= to use the "
                "default, which is a harmless no-op there."
            )
        return out
    finally:
        _fn._CHUNK_OVERRIDE[0], _fn._CHUNK_CONSUMED[0] = prev, prev_consumed
        _fn._QUAD_EXPLICIT[0] = prev_quad
        _fn._QUAD_RULE[0] = prev_rule
        _fn._MATRIX_FREE[0] = prev_mf
        _fn._QUAD_REPORTED.clear()
        _fn._QUAD_REPORTED.update(prev_reported)
        while _TIED_CONSTANT_DOMAINS:
            _TIED_CONSTANT_DOMAINS.pop().__dict__.pop("_fem_tied_constants", None)


def _is_volume_region(domain, name: str) -> bool:
    """Is ``name`` a ``shape.regions`` BODY — a cell set carrying volume cells?

    ``_source_regions`` only ever holds the *polygon* domain's regions (``polygon_domain`` writes it);
    a ``shape.regions(...)`` domain is built through the gmsh emitter and never appears there. Keying
    the sub-region pin on that dict alone therefore rejected ``v(flap) - 0`` on exactly the domains the
    tie machinery exists for, while ``_region_node_ids_from_cells`` was already able to resolve such a
    region's nodes from cell topology -- the resolution existed and the gate would not let it be
    reached.

    A cell set stores ``[volume_cells, facets]``, so a body has entries in the first and a boundary tag
    in the second. That distinction is what separates a legitimate volumetric pin from a term whose
    test function was forgotten, which is what this gate is really for.
    """
    cs = getattr(getattr(domain, "built_mesh", None), "cell_sets", None) or {}
    ent = cs.get(name)
    if ent is None or not len(ent):
        return False
    return bool(np.asarray(ent[0]).reshape(-1).size)


def _fem_impl(
    constraints: Any,
    *,
    quad_degree: int | None = None,
    _dd_overlap: bool = False,
) -> FEM:
    """Assemble a flat list of traced residuals into an :class:`FEM`: the finite-element front door.

    The term list is the whole problem: weak terms (those containing a test function), essential
    conditions ``u(region) - g``, initial conditions, ties and pins. Linear or nonlinear, steady or
    transient is read off the terms, not configured::

        u = d.unknown(); v = u.test()
        grad = lambda w: jno.np.jacobian(w, [x, y])
        fem = jno.fem([jno.np.inner(grad(u), grad(v)) - f * v,   # -Δu = f, weak form
                       u(xb, yb) - 0.0])                          # u = 0 on the boundary
        sol = fem.solve()                                         # differentiable

    Args:
        constraints: A residual expression or list of them. Weak terms (containing the test function)
            and essential conditions (``u(region) - g``) are auto-classified.
        quad_degree: Quadrature degree. Omitted (the default), it is ``2 x order`` of the field -- what
            integrates its mass term exactly (6 for a Hermite beam, 12 for Argyris, ...). Given, it is
            used as written, also below that: a form with only gradients of a P1 field is exact at
            degree 0, at a quarter of the points in 3-D. A degree below the default is reported once
            with what it integrates inexactly. The element type is derived from the domain's dimension
            and the trial's ``order``.
        chunk: Cells per chunk in the element assembly loop. ``None`` (the default) sizes it from the
            device — see below; ``False`` runs one ``vmap`` over every cell (the old behaviour); a
            positive int pins the cell count. A single ``vmap`` over every cell materialises the whole
            batched intermediate at once, and on a 3-D mesh that intermediate — not the assembled
            operator — is what sets the memory ceiling. Chunking capped the peak of a 3-D nonlinear
            solve at 509 MiB where it had been 2324 MiB, for roughly 15% more assembly time. The default
            needs no tuning: a chunk may use ~0.15% of device memory, so the same problem that must be
            split on an 8 GB card runs unsplit — and therefore at full speed — on an 80 GB one. Pin it
            when you know better than the heuristic: a very large per-cell block, an unusual device, or
            to reproduce the unchunked behaviour exactly. This lives on ``jno.fem`` rather than on
            ``fem.solve`` because it is an assembly-time decision: the steady-linear operator is built
            here, before any solve. Setting it on a problem whose assembler has no element loop (1-D,
            non-nodal) is an error rather than a silent no-op.

        quadrature: ``"gll"`` integrates every term of a quadrilateral or hexahedral Lagrange field of degree
            ``k`` with the Gauss-Lobatto-Legendre rule at its own nodes (``k + 1`` points per axis, exact to
            degree ``2k - 1``): the spectral-element rule, under which the mass matrix is diagonal (exact
            lumping) and the stiffness of an affine cell stays exact. ``None`` (the default) is the Gauss rule
            of ``quad_degree``. See docs/methods/spectral.md.
        matrix_free: ``True`` applies a steady linear operator through its element residual and never stores
            it: ``fem.operator`` is ``(A, b)`` with ``A`` a matvec (``A @ v``, ``A.diag()``, ``A.T``), solved by
            Jacobi-preconditioned BiCGStab or the Krylov slot you pass (``linear=jno.solve.cg()``). On a
            quadrilateral or hexahedral field of degree ``k >= 3`` the apply is sum-factorised, ``O(k^(d+1))``
            per cell, and the memory is the mesh: the stored matrix of a Q5 hexahedral Poisson holds 322
            entries per DOF. A direct solver or a matrix-based preconditioner has nothing to factor and
            raises. A nonlinear form is solved by Newton-Krylov: each step applies the tangent as a JVP of the
            residual and preconditions it with the tangent's diagonal (sum-factorised too), so no tangent is
            ever assembled; ``jno.solve.newton(direct=True)`` assembles it anyway on a steady form. A transient
            form with constant boundary values marches on every time scheme with the mass stored as its
            diagonal (GLL) or applied, a nonlinear one by a Newton-Krylov solve per implicit step. Not for
            periodic ties or complex fields.

    Returns:
        FEM: the assembled problem; call :meth:`FEM.solve`, :meth:`FEM.eigs` or read ``fem.operator``.
    """
    from .utils.solver.fem_route import neumann
    from .utils.solver.weak_form import (
        LoweredChannelTerm,
        LoweredWeakForm,
        _apply_sign,
        _contains_temporal_derivative,
        _split_additive_terms,
    )

    if not isinstance(constraints, (list, tuple)):
        constraints = [constraints]
    if len(constraints) == 0:
        raise ValueError("jno.fem: no constraints provided.")

    # Keep the user's original constraint list + build options so the adaptive driver
    # (``FEM.solve(adapt=...)``) can re-assemble the *same* problem after the domain is
    # remeshed in place -- the constraints reference the domain (not a mesh snapshot),
    # so re-tracing them picks up the refined mesh automatically.
    _orig_constraints = list(constraints)
    _refuse_point_indexing(constraints)
    _orig_fem_kwargs = {"quad_degree": quad_degree}  # as GIVEN: a rebuild must keep "not given" (None)
    from .utils.solver.fem_utils import quad_floor

    if quad_degree is None:
        quad_degree = 2  # raised per field below to what its mass term needs (`quad_floor`)

    # Gauge pins (`p.pin()`) remove a field's constant null space. Each lowers to a single-node
    # Dirichlet `p(node) - value`. A GaugePin is a bare marker, not a walkable expression, so it must
    # not reach `_discover_domain` (which walks coordinate Variables) or the `_region_and_support`
    # classifier: the markers are set aside here and lowered right after the periodic ties are split
    # off (below), still before classification -- which vertex a pin may use depends on the ties.
    _mean_gauge_fields: List[Any] = []
    _gauge_pins = [c for c in constraints if isinstance(c, GaugePin)]
    if _gauge_pins:
        # `mean=True` keeps the node pin (it is what makes the system non-singular) and additionally
        # re-levels the field after the solve; only the constant the pin leaves behind is replaced.
        _mean_gauge_fields = [pin.field for pin in _gauge_pins if getattr(pin, "mean", False)]
        constraints = [c for c in constraints if not isinstance(c, GaugePin)]

    # Nonlocal coupling terms (radiation, integral/non-reflecting BCs, ...) are not local weak forms and
    # not walkable trace expressions: a plain pure-JAX residual function ``f(u) -> (n_dofs,)``. A bare
    # Python function/lambda/partial in the list is taken as one (weak-form and Dirichlet terms are trace
    # nodes, never plain callables), so no wrapper is needed; an explicit ``Coupling`` is still accepted.
    # Separate them up front (before domain discovery / classification) and fold them into the residual
    # after assembly (see _wrap_couplings / _finalize).
    couplings: List[Coupling] = []
    _rest: List[Any] = []
    for c in constraints:
        if isinstance(c, Coupling):  # made by a lowering (d.irradiation, an integral equation), never by the user
            couplings.append(c)
        else:
            _rest.append(c)
    constraints = _rest

    # A function in the term list is not a term: a nonlocal term is written as math (d.irradiation(T) for
    # radiation, (expr * dV).integrate() - P for an integral equation) and lowered by jno.fem itself.
    for c in constraints:
        if callable(c) and not isinstance(c, Placeholder) and not _is_view(c):  # a bound view is callable too
            raise TypeError(
                f"jno.fem: got a callable {type(c).__name__!s} in the term list. Terms are written as math, not as "
                "residual functions: radiation is d.eps(T) * (SIGMA * T**4 - d.irradiation(T)) * v * dS, an integral "
                "equation (expr * dV).integrate() - P."
            )

    domain = _discover_domain(constraints)

    # Nédélec (N1E) periodic ties need a CONFORMING periodic mesh — the per-edge DOFs must line up
    # one-to-one across the tied faces, which gmsh's default unstructured mesh does not guarantee. Infer
    # this from the constraint list: when periodic ties are present on an N1E field, re-mesh the (shape-
    # backed) domain once with gmsh setPeriodic on the tied face pairs. No `periodic=` arg — driven purely
    # by the periodic conditions the user already authored. (Nodal fields tie by interpolation and need no
    # re-mesh, so this is gated on N1E.)
    if _trial_spaces(constraints) & {"N1E", "N2E", "RT"} and hasattr(domain, "_remesh_periodic"):
        _pairs = [(s[0], s[1]) for c in constraints if (s := _periodic_tie_spec(c, domain)) is not None]
        if _pairs:
            domain._remesh_periodic(_pairs)

    # Periodic ties `u(A) - u(B)` are enforced by algebraic reduction (a prolongation P that
    # eliminates the secondary-face DOFs), not by assembly. Separate them out *before* the weak/Dirichlet
    # classification (`_region_and_support` would otherwise reject a residual that spans two regions).
    periodic_ties: List[Any] = []
    core_constraints: List[Any] = []
    for c in constraints:
        spec = _periodic_tie_spec(c, domain)
        (periodic_ties.append(spec) if spec is not None else core_constraints.append(c))
    constraints = core_constraints
    # a face operator (`jno.np.sqrtm(L)`) reads the Bloch phase of the ties across its face
    domain._faceop_ties = list(periodic_ties)
    # Ties of a field to a constant unknown (`u(region) - U`) reduce the system by a prolongation like a
    # periodic tie; a constant's own essential value (`U - g`) is a one-DOF Dirichlet row. Both are peeled
    # off before classification -- neither names a region the classifier could read.
    const_ties: List[Any] = []
    const_pins: List[Any] = []
    _rest: List[Any] = []
    for c in constraints:
        spec = _constant_tie_spec(c, domain)
        if spec is not None:
            const_ties.append(spec)
            continue
        pin = _constant_pin_spec(c)
        if pin is not None:
            const_pins.append(pin)
            continue
        _rest.append(c)
    constraints = _rest
    # A constant that appears ONLY in a tie or a pin has no weak term to be found in; the assembler takes it
    # from here (read once, by the next native assembly -- see `assemble_fem_native`).
    domain._fem_tied_constants = [t[3] for t in const_ties] + [p[0] for p in const_pins]
    _TIED_CONSTANT_DOMAINS.append(domain)  # `fem()` clears the hand-over however this build ends
    if const_ties and periodic_ties:
        raise NotImplementedError(
            "jno.fem: a tie to a constant (`u(region) - U`) together with a periodic tie composes two "
            "prolongations; that composition is not implemented."
        )
    if periodic_ties and not constraints:
        raise ValueError("jno.fem: only periodic ties were given — add the PDE weak form (and any other conditions).")
    # Gauge pins lower to a one-node Dirichlet at a vertex off every tied face (see `_lower_gauge_pin`).
    constraints = constraints + [_lower_gauge_pin(p, periodic_ties) for p in _gauge_pins]

    # Essential normal-flux BCs `u·n - g` (H(div) RT) pin boundary-edge DOFs at assembly; like periodic
    # ties they must be separated before classification (the Cartesian Dirichlet parser would reject them).
    flux_bcs: List[Any] = []
    slip_bcs: List[Any] = []
    _core: List[Any] = []
    for c in constraints:
        spec = _normal_flux_spec(c, domain) or _tangential_bc_spec(c, domain)  # RT u·n / N1E u×n (incl. 3-D PEC)
        if spec is not None and not (_trial_spaces([c]) - {"Lagrange"}):
            # Same spelling, different mechanism per family. `flux_bcs` is consumed ONLY by
            # `assemble_fem_nonnodal` (the RT/N1curl edge-DOF path); a nodal field has no edge DOF to
            # pin, and until this branch existed such a constraint was claimed by the spec and then
            # dropped on the floor — the boundary was left unconstrained and the solve returned a
            # plausible wrong answer. On a nodal Lagrange field it is instead a slip / no-penetration
            # condition, imposed EXACTLY by eliminating one component per constrained node.
            slip_bcs.append(spec)
            continue
        (flux_bcs.append(spec) if spec is not None else _core.append(c))
    constraints = _core

    # Essential rotation BCs `u.dn(region) - h` (∂u/∂n on a C¹/Morley plate field) pin the boundary
    # normal-derivative DOFs at assembly; separated before classification like the normal-flux BC.
    rotation_bcs: List[Any] = []
    _core_r: List[Any] = []
    for c in constraints:
        spec = _rotation_bc_spec(c, domain)
        (rotation_bcs.append(spec) if spec is not None else _core_r.append(c))
    constraints = _core_r

    # Internal-state EVOLUTION terms (`state.evolves(formula)`): pulled out BEFORE weak-form/Dirichlet
    # classification and field/space inference. A StateUpdate carries no test function and is NOT an
    # equation — but its formula references the trial (and its own past `state.i(-1)`), which would
    # otherwise mis-route it to the Dirichlet branch and mis-count its state field as a coupled unknown.
    # The `.i(k)` reads inside each formula are still walked by ``history_variables`` (in the assembler)
    # so they allocate the right per-quadrature-point buffer depth.
    _evolution = state_updates(constraints)  # {history_key: StateUpdate}
    constraints = [c for c in constraints if not isinstance(_bare(c), StateUpdate)]

    # BOX CONSTRAINTS (`u.bounds(lo, hi)`): pulled out here for the same reason — the term carries no
    # test function and is not an equation, so the weak-form classifier would not claim it and the
    # Dirichlet branch would read its bound as an essential value. What it states is the feasible SET,
    # which the solve enforces through the KKT conditions of the resulting variational inequality.
    _bounds = bound_constraints(constraints)  # {field_key: BoundConstraint}
    constraints = [c for c in constraints if not isinstance(_bare(c), BoundConstraint)]

    # GEOMETRY terms (`yb.d(tb) - v`): how a mesh *coordinate* moves, stated as a residual like any other
    # equation. Pulled out here for the same reason as the evolution bucket — the term carries no test
    # function, so the weak-form classifier would not claim it, and the Dirichlet branch would try to read
    # a coordinate as a field. Nothing about this is boundary-specific: `domain.variable` resolves an
    # interior region, a boundary or a `where=` predicate identically, and the term is per-axis.
    _geometry, _rest = [], []
    for c in constraints:
        (_geometry if mesh_velocity(c) is not None else _rest).append(c)
    constraints, _mesh_velocity_node = _rewrite_mesh_velocity(_rest, _geometry, domain)
    if _geometry and not hasattr(domain, "_fem_want_dynamic_topology"):
        # A geometry term SAYS the mesh moves, and a moving mesh is the only situation in which the
        # connectivity can change under a fixed node set. Asking the user to also say
        # `.dynamic_topology()` is asking them to repeat themselves, so the default is inferred here --
        # the last point before `assemble_fem_native` bakes the cell array into the program.
        #
        # It is a free default, which is why it can be one. Measured on a geometry-term march, 41
        # frames: `relocate` (connectivity never changes) 1.6 s -> 1.0 s, `remesh(alpha=1.2, every=1)`
        # (reconnecting every step) 3.5 s -> 0.9 s. Runtime connectivity is a gather through an index
        # array the moved vertices already travel on, so there is nothing to pay for.
        #
        # `d.dynamic_topology(False)` still wins: an explicit call sets the attribute, so `hasattr`
        # is True and this leaves it alone. The auto marker lets a non-affine mesh -- which this path
        # cannot thread -- DOWNGRADE silently rather than raise at someone who never asked.
        domain._fem_want_dynamic_topology = True
        domain._fem_auto_dynamic_topology = True
    if rotation_bcs and not (_trial_spaces(constraints) - _NATIVE_SPACES):
        raise NotImplementedError(
            "jno.fem: a rotation BC `u.dn(region) - h` is a 4th-order plate essential BC — it requires a field "
            "on the Argyris or Morley element (`space='Argyris'`/`'Morley'`), not C⁰ Lagrange (which has no "
            "normal-derivative DOF)."
        )

    # A network ModelCall in the constraints plays one of two roles, decided at the SET level:
    #   * VPINN — the network *replaces* the trial (``u = net(x, y)`` written into the weak form):
    #     no weak (test-carrying) constraint contains a TrialFunction. jno.fem test-projects the
    #     weak form onto the FE test space -> a trainable residual loss, not an FE system.
    #   * neural COEFFICIENT — the network multiplies a genuine trial (``net(x,y)*u.dx*v.dx``):
    #     some weak constraint carries the TrialFunction. The system is assembled as usual and the
    #     kernel re-evaluates the network at the quadrature points (trainable via the runtime args).
    _has_network = any(_contains_network_call(c) for c in constraints)
    _weak_has_real_trial = any(_contains(c, TestFunction) and _contains(c, TrialFunction) for c in constraints)
    is_vpinn = _has_network and not _weak_has_real_trial
    has_neural_coeff = _has_network and not is_vpinn
    _check_symmetric_field_scope(domain, constraints, periodic_ties, is_vpinn)
    _check_constant_field_scope(domain, constraints, is_vpinn)

    if has_neural_coeff:
        # A network in a trial-only (essential) constraint is a trainable *essential value*, NOT an
        # integrand coefficient: a *Dirichlet value* ``u(∂Ω) - net(x)`` (an unknown boundary profile) or an
        # *initial condition* ``u(initial) - net(x)`` (an unknown starting state, recovered from a
        # trajectory). Both are supported as a *bare* net, native Lagrange single-field — the parametric
        # path evaluates ``net(coords)`` from the runtime args each solve (a Dirichlet lift / the state0).
        # Everything else -- a compound value ``1+net(x)``, non-nodal or multifield -- is rejected.
        _net_trial_only = [
            c
            for c in constraints
            if _contains(c, TrialFunction) and not _contains(c, TestFunction) and _contains_network_call(c)
        ]
        for c in _net_trial_only:
            support, _rg = _region_and_support(c, domain)
            _comp, _val, _vnode = _dirichlet_spec(_bare(c))
            if support == "initial":
                continue  # any expression: the initial state is re-formed from the runtime args (`state0_fn`)
            if support != "boundary" or not _is_bare_neural_value_node(_vnode):
                raise NotImplementedError(
                    "jno.fem: a network in an essential (trial-only) constraint must be a *bare* net(x) value "
                    "on a boundary region (a Dirichlet profile), or any expression in an initial condition "
                    "on the 'initial' region — a compound Dirichlet value (e.g. 1 + net(x)) is not supported."
                )
        if _net_trial_only:
            if _trial_spaces(constraints) - _NATIVE_SPACES:
                raise NotImplementedError("jno.fem: a net-valued essential value is supported on Lagrange elements only.")
            if len(_field_keys(constraints)) > 1:
                raise NotImplementedError("jno.fem: a net-valued essential value is single-field only.")
        # Non-nodal: the scalar C¹ families (Argyris/Morley/Hermite) thread the network at the quad points
        # like their P1 field parameter. The vector edge families (RT/Nédélec) accept a *scalar coordinate*
        # net(x) coefficient (a spatially-varying permeability/permittivity multiplying a vector term), but
        # a *solution-dependent* net(u) there would feed the vector-valued trial into the network, which is
        # undefined — reject only that.
        _nonnodal_spaces = _trial_spaces(constraints) - {"Lagrange", "Argyris", "Morley", "Hermite"}
        if _nonnodal_spaces:
            from .utils.solver.weak_form import _is_obviously_nonlinear_in_unknown as _nlin_nn

            if any(_contains_network_call(c) and _nlin_nn(domain, _bare(c)) for c in constraints):
                raise NotImplementedError(
                    "jno.fem: a solution-dependent neural coefficient net(u) on the vector edge families "
                    f"(RT/Nédélec, {sorted(_nonnodal_spaces)}) is not supported — a vector-valued trial input to the "
                    "network is undefined. A scalar coordinate net(x) coefficient is supported."
                )

    multifield = len(_field_keys(constraints)) > 1
    # Single field only -- a coupled form carries a per-field vec, resolved from each field's own
    # value_shape downstream. There is no override: the trial's `value_shape` IS the vector size, the
    # same way the domain's dimension and the trial's order fix the element type.
    vec = None if multifield else _infer_vec(constraints)

    # Evolution terms ride the real, steady, native-Lagrange path — single field or coupled. The history
    # buffers are indexed by CELL, never by field, and the state readout gathers the concatenation of every
    # field's cell DOFs, so a coupled form needs no per-field state machinery: a damage field reading the
    # displacement field's energy history is the same march as one-field plasticity. Reject the
    # structurally-incompatible routes up front — fail loud, never a silently dropped update.
    # (transient / complex are rejected below, once the IR reveals them.)
    # A periodic tie composes: the march solves each step in the tie's reduced space and the readout
    # evaluates the evolution formula on the prolonged (tie-satisfying) solution.
    if _evolution and (
        is_vpinn or getattr(domain, "dimension", None) == 1 or (_trial_spaces(constraints) - _NATIVE_SPACES)
    ):
        raise NotImplementedError(
            "jno.fem: `state.evolves(...)` evolution terms are supported on the real, steady, "
            "native-Lagrange path only (the load-path march over `domain(tau=...)`), single-field or "
            "coupled. Not yet: VPINN, 1D, or non-nodal (Argyris/Morley/edge) elements."
        )

    # The transient route reduces M/A from the assembly context at *assembly* time, so its P must be
    # built and injected before the time block is assembled (see the single-field transient branch below).
    # This holder carries that P so `_finalize` reuses it rather than rebuilding.
    periodic_holder: List[Any] = []

    def _finalize_core(fem_obj: "FEM") -> "FEM":
        """Attach the periodic reduction (if any): linear & nonlinear via ``FEM.solve``, transient via
        the time route's existing context-driven reduction. Single-field, vector, and coupled
        multi-field are all reduced block-wise (P_i^T M[i,j] P_j); complex / runtime-parametric remain out."""
        fem_obj._term_source = (domain, volume_terms)
        fem_obj._constraints = _orig_constraints
        fem_obj._constant_closed_keys = {t[3].field_key for t in const_ties} | {pn[0].field_key for pn in const_pins}
        fem_obj._fem_kwargs = _orig_fem_kwargs
        fem_obj._geometry = list(_geometry)  # `coord.d(t) - v` terms: the mesh-motion driver reads these
        fem_obj._mesh_velocity = _mesh_velocity_node  # `coord.d(t)` in a weak form; the driver feeds it
        # Field-key snapshots for FEM.block_index: the assembler's list is offsets-ordered (and
        # must be captured NOW — a later assembly on the same domain overwrites the attribute);
        # the constraint-walk order is the fallback for paths that don't run the native assembler.
        fem_obj._block_field_keys = list(getattr(domain, "_fem_native_field_keys", None) or ())
        fem_obj._trial_field_keys = _field_keys(_orig_constraints)
        # Free (pre-Dirichlet) residual factory behind FEM.eval — same capture-now reason as above.
        fem_obj._term_residual_factory = getattr(domain, "_fem_native_term_residual", None)
        fem_obj._has_facet_tables = bool(getattr(domain, "_fem_native_has_facet_tables", False))
        fem_obj._term_functional_factory = getattr(domain, "_fem_native_term_functional", None)
        fem_obj._element_triplets_factory = getattr(domain, "_fem_native_element_triplets", None)
        fem_obj._step_triplets_factory = getattr(domain, "_fem_native_step_triplets", None)
        fem_obj._structure_factory = getattr(domain, "_fem_native_structure", None)
        fem_obj._block_value_shapes = list(getattr(domain, "_fem_native_field_shapes", None) or ())
        fem_obj._block_vecs = list(getattr(domain, "_fem_native_field_vecs", None) or ())
        fem_obj._block_constant = list(getattr(domain, "_fem_native_field_constant", None) or ())
        # Same snapshot treatment for the DOF coordinates behind .points / .field_points — an
        # auxiliary assembly (jno.precond.form) would otherwise clobber them mid-solve.
        fem_obj._native_dof_points = getattr(domain, "_fem_native_dof_points", None)
        _all = getattr(domain, "_fem_native_dof_points_all", None)
        fem_obj._native_dof_points_all = list(_all) if _all is not None else None
        # ...and the per-field assembly cells (local DOF order) and orders: a coupling reads a high-order field's
        # interface edges from them (jno/_coupling/participant.py, `FEMHighOrderParticipant`)
        _cells_all = getattr(domain, "_fem_native_assembly_cells_all", None)
        fem_obj._native_cells_all = list(_cells_all) if _cells_all is not None else None
        fem_obj._native_field_orders = list(getattr(domain, "_fem_native_field_orders", None) or ())
        fem_obj._native_cell_type = getattr(domain, "_fem_native_cell_type", None)
        # Box constraints, resolved to DOF-space vectors lazily at solve time (they need the assembled
        # field layout, which only exists now). Kept raw here so a `u.i(-1)` bound can read the warm start.
        fem_obj._bound_specs = dict(_bounds)
        if _bounds and fem_obj._mode not in ("nonlinear",):
            raise NotImplementedError(
                "jno.fem: `u.bounds(lo, hi)` is wired on the steady residual path (real, 2D/3D "
                f"native-Lagrange, single-field or coupled); this form assembled as '{fem_obj._mode}'. A "
                "bound states a feasible set enforced through the KKT conditions of a variational "
                "inequality, which needs a residual to test — not a transient stepper or a complex "
                "real-equivalent block."
            )
        # A `jno.derived` rule is opaque to the trace walk for the same reason a Coupling's residual is --
        # it is a plain function, not an expression -- so a `jno.np.parameter` declared with `params=[...]`
        # has to be merged into the operator's runtime parameters by hand, or it would never reach the
        # solve's args and the rule would read a missing key. Mirrors `_merge_coupling_params` below.
        from .trace import derived_fields_in

        # ...unwrapping the views the term list holds: `frozen_fields_in` walks trace nodes, not views.
        _derived_params = [p for c in core_constraints for f in derived_fields_in(getattr(c, "_expr", c)) for p in f.params]
        if _derived_params:
            from .utils.solver.parametric_helpers import _collect_runtime_parameter_exprs

            _tgt = fem_obj._op
            _rpe = dict(getattr(_tgt, "runtime_parameter_exprs", {}) or {})
            for _p in _derived_params:
                _collect_runtime_parameter_exprs(_p, _rpe)
            _tgt.runtime_parameter_exprs = _rpe

        if couplings and periodic_ties and fem_obj.is_transient:
            # The native periodic *transient* block reduces eagerly into a main-DOF space; the coupling
            # residual is written in the full nodal space, so the two cannot be composed on that path yet.
            raise NotImplementedError(
                "jno.fem: periodic ties combined with a *transient* nonlocal Coupling are not yet supported."
            )
        if couplings:
            # Fold the coupling into the residual FIRST -- a steady local form is promoted to a nonlinear
            # FemResidualOperator. The periodic reduction below then wraps the *coupled* residual through
            # the nonlinear Pᵀr(P·) solve path, so a periodic tie + Coupling compose with no extra branch.
            fem_obj = _wrap_couplings(domain, fem_obj, couplings)
        _hanging = getattr(domain, "_fem_hanging_nodes", None)
        if _hanging:
            # A locally refined mesh: the hanging nodes are constrained to the coarse edge they sit on,
            # which is the same elimination a periodic tie performs -- so it rides the SAME `_periodic`
            # reduction and reaches `reduce_matrix_periodic` / `B(P)` with no branch of its own.
            from .utils.solver.fem_refine import hanging_prolongation

            if periodic_ties or slip_bcs or const_ties:
                _other = "a periodic or tied interface" if (periodic_ties or const_ties) else "a slip condition `n·u = 0`"
                raise NotImplementedError(
                    f"jno.fem: a locally refined (hanging-node) mesh combined with {_other} composes two "
                    "prolongations, and their order changes the answer. Refine away from those faces, or "
                    "use a conforming mesh. (Refused rather than ignored: this branch returns, so the "
                    "second condition would otherwise be dropped in silence.)"
                )
            _cells_h = np.asarray(getattr(domain, "_fem_hanging_cells"))
            _ct_h = getattr(domain, "_fem_hanging_cell_type", "quad")
            # the assembled connectivity and element order for THIS form -- the constraint set depends on
            # the order, so it cannot be taken from the domain's stashed (P1) answer
            _prob_h = getattr(fem_obj, "problem", None)
            if _prob_h is not None:
                _cells_a, _order_a = _assembly_cells(_prob_h)
            else:
                _cells_a = getattr(domain, "_fem_native_assembly_cells", None)
                _order_a = int(getattr(domain, "_fem_native_assembly_order", 1))
            if multifield:
                # One block per field, exactly as the periodic reduction does. Every field lives on the
                # same mesh, so they share the constraint SET, but each has its own component count --
                # so each needs its own P and the blocks are concatenated. Handing a single field's P to
                # a coupled system reached JAX as a bare shape error ("contracting dimensions ... (41,)
                # and (82,)") naming neither the fields nor the refinement.
                _hp = _build_hanging_reduction_multifield(domain, _hanging, _cells_h, _ct_h, fem_obj.offsets)
            else:
                _pts_h = np.asarray(fem_obj.points)
                _hp = hanging_prolongation(
                    _pts_h,
                    _cells_h,
                    vec=vec or 1,
                    hang=_hanging_constraints(domain, _pts_h, _cells_a, _order_a),
                    cell_type=_ct_h,
                )
            # Reduce the OPERATOR, not just record P: `reduce_op_periodic` is what turns the assembled
            # block into P^T A P. Setting `_periodic` alone leaves the raw non-conforming system in
            # place, and it still solves -- measured, -Lap u = 1 on a 4x4 grid with four cells refined
            # returned a centre value of 0.0194 against 0.0737, with the constraint reported as built.
            fem_obj._op = reduce_op_periodic(fem_obj._op, fem_obj._mode, _hp)
            fem_obj._periodic = _hp
            _check_bounds_under_reduction(fem_obj, _hp, "hanging-node constraint")
            return _fuse_complex_steady(fem_obj)
        if const_ties:
            if fem_obj._mode not in ("linear", "nonlinear"):
                raise NotImplementedError(
                    f"jno.fem: a tie to a constant (`u(region) - U`) is wired on steady linear and nonlinear "
                    f"forms; this one assembled as {fem_obj._mode!r}."
                )
            _dpairs_c, _tvdofs_c = _prescribed_dofs(domain)
            _slip_c = None
            if slip_bcs:
                # The constant scope is the native assembler, which stashed its cells (see the slip branch below).
                _slip_c = _build_slip_reduction(
                    domain,
                    slip_bcs,
                    fem_obj,
                    getattr(domain, "_fem_native_assembly_cells", None),
                    int(getattr(domain, "_fem_native_assembly_order", 1)),
                    prescribed=_dpairs_c,
                    tv_dofs=_tvdofs_c,
                )
            periodic = _build_constant_tie_reduction(
                fem_obj, const_ties, [d for d, _g in _dpairs_c] + _tvdofs_c, slip=_slip_c
            )
            periodic = _annotate_reduced_dirichlet(periodic, _dpairs_c, _tvdofs_c)
            fem_obj._op = reduce_op_periodic(fem_obj._op, fem_obj._mode, periodic)
            fem_obj._periodic = periodic
            _check_bounds_under_reduction(fem_obj, periodic, "tie to a constant")
            return _fuse_complex_steady(fem_obj)
        if not periodic_ties and not slip_bcs:
            return _fuse_complex_steady(fem_obj)
        if slip_bcs and periodic_ties:
            raise NotImplementedError(
                "jno.fem: a slip condition `n·u = 0` together with a periodic tie is not supported. Both "
                "reduce the system by a prolongation, and composing the two (P_tie · P_slip) is not "
                "implemented — a node on both a tied face and a slip wall would be eliminated twice. "
                "Impose one of them weakly instead: `c*(n·u)*(n·v)`."
            )
        # Single-field transient was already reduced by the dedicated native branch -> reuse its P.
        if periodic_holder:
            fem_obj._periodic = periodic_holder[0]
            return _fuse_complex_steady(fem_obj)
        # Build the reduction (single-field / vector, or coupled multifield). (1D has no assembly cells
        # -> flat-chain facets via points only.)
        prob = getattr(fem_obj, "problem", None)
        if prob is not None:
            cells, ele_order = _assembly_cells(prob)
        else:
            # Native path: no problem object -- read the assembly cells the native assembler stashed
            # (``None`` for the native 1D route, which falls back to flat-chain facets on points).
            cells = getattr(domain, "_fem_native_assembly_cells", None)
            ele_order = int(getattr(domain, "_fem_native_assembly_order", 1))
        _nonnodal_topo = getattr(domain, "_fem_nonnodal_topology", None)
        # Prescribed DOFs, snapshotted before any later assembly can overwrite the domain's stash.
        # Empty unless this form has essential conditions; drives both the elimination exclusion and
        # the post-reduction row restoration below.
        _dpairs, _tvdofs = _prescribed_dofs(domain)
        if slip_bcs:
            # Exact slip elimination. Built in the periodic dict shape so the whole reduce / solve /
            # prolong / restrict path below is reused with no new branch.
            periodic = _build_slip_reduction(
                domain, slip_bcs, fem_obj, cells, ele_order, prescribed=_dpairs, tv_dofs=_tvdofs
            )
        elif _nonnodal_topo is not None and _nonnodal_topo.get("family") in ("N1E", "N2E", "RT"):
            # Nédélec N1E (H(curl) edge): DOF-level edge prolongation (Floquet/Bloch, with orientation sign)
            periodic = _build_periodic_reduction_n1e(domain, periodic_ties, fem_obj.offsets)
        elif _nonnodal_topo is not None:
            # non-nodal C¹ (Morley): DOF-level reduction (value + signed edge-derivative ties)
            periodic = _build_periodic_reduction_nonnodal(domain, periodic_ties, fem_obj.offsets)
        elif multifield:
            periodic = _build_periodic_reduction_multifield(
                domain,
                periodic_ties,
                fem_obj.points,
                cells,
                ele_order,
                fem_obj.offsets,
                exclude_dofs=[int(d) for d, _g in _dpairs] + _tvdofs,
            )
        else:
            # A prescribed DOF must not be eliminated by the tie, and a prescribed DOF that the tie
            # SUMS INTO must have its row re-imposed after the reduction. Both need the Dirichlet DOFs,
            # snapshotted here: `_fem_native_dirichlet_pairs` lives on the shared domain and a later
            # assembly overwrites it (see FEM.eigs, which snapshots-and-restores for the same reason).
            periodic = _build_periodic_reduction(
                domain,
                periodic_ties,
                fem_obj.points,
                cells,
                ele_order,
                vec or 1,
                exclude_dofs=[int(d) for d, _g in _dpairs] + _tvdofs,
            )
        periodic = _annotate_reduced_dirichlet(periodic, _dpairs, _tvdofs)
        from .utils.solver import slip_runtime as _srt

        if _srt.is_runtime(periodic):
            if fem_obj._mode != "nonlinear":
                raise NotImplementedError(
                    f"jno.fem: this slip surface moves with runtime (trainable) coordinates, which is supported "
                    f"on the steady NONLINEAR path only (its prolongation is rebuilt per solve there); this "
                    f"problem is {fem_obj._mode!r}. Rebuild jno.fem on the moved mesh, or keep the slip "
                    "surface's vertices out of the trainable region."
                )
            # From here on the build-time P must not be used: every consumer binds the solve's coordinates.
            periodic = _srt.install_sentinels(periodic)
        if periodic.get("is_bloch") and fem_obj._mode in ("linear", "nonlinear"):
            # A REAL form with a Bloch tie: the complex phase makes the field complex anyway, and the
            # real path would reduce with the bilinear Pᵀ A P — which for a complex P is NOT a Galerkin
            # projection (measured: rel-L2 8.1 off the Hermitian answer on a manufactured Bloch mode,
            # with the tie itself satisfied exactly, so nothing looked wrong). Promote the operator to
            # a complex pair with a ZERO imaginary leg; the fusion below then reduces the real 2n block
            # by B(P), which equals the Hermitian P^H A P exactly.
            if fem_obj._mode == "nonlinear":
                raise NotImplementedError(
                    "jno.fem: a Bloch/quasi-periodic tie on a NONLINEAR form is not supported — the "
                    "complex phase makes the field complex, and a complex nonlinear form is not wired "
                    "(complex forms assemble as linear real-equivalent blocks). Use a plain periodic "
                    "tie, or linearize the form."
                )
            import jax.experimental.sparse as jsparse

            from .trace import FemLinearSystem as _FLS_bloch

            _op_r = fem_obj._op
            _A0, _b0 = (_op_r.A, _op_r.b) if isinstance(_op_r, _FLS_bloch) else _op_r
            _Az = (
                jsparse.BCOO((jnp.zeros_like(_A0.data), _A0.indices), shape=_A0.shape)
                if hasattr(_A0, "indices")
                else jnp.zeros_like(jnp.asarray(_A0))
            )
            fem_obj._op = (_op_r, (_Az, jnp.zeros_like(jnp.asarray(_b0).reshape(-1))))
            fem_obj._mode = "complex"
        # One op-level reduction combinator handles every representation: a transient block is reduced
        # now (P^T M P, ...) — including a fused complex transient, whose stacked [Re; Im] state reduces by
        # blkdiag(P, P) (B(P) for a Bloch tie) — and a steady complex (re, im) tuple passes through
        # unchanged (it reduces inside the fused 2n solve); steady linear (A, b) and nonlinear residual
        # ops are returned unchanged and reduce lazily in FEM.solve.
        fem_obj._op = reduce_op_periodic(fem_obj._op, fem_obj._mode, periodic)
        fem_obj._periodic = periodic
        _check_bounds_under_reduction(
            fem_obj, periodic, "slip condition `n·u = 0`" if periodic.get("coupling") == "slip" else "periodic tie"
        )
        return _fuse_complex_steady(fem_obj)

    def _finalize(fem_obj: "FEM") -> "FEM":
        """``_finalize_core`` plus the zero-mean gauges, attached last on purpose.

        Building a gauge assembles an auxiliary volume load through the public entry, and that
        overwrites the domain's ``_fem_native_*`` attributes -- which the periodic / hanging-node
        branches of ``_finalize_core`` still read. Running strictly after it keeps those reads on
        the values they were assembled with.
        """
        out = _finalize_core(fem_obj)
        _refuse_frozen_ic_trainables(out, ic_residuals)
        if _mean_gauge_fields:
            out._mean_gauges = _build_mean_gauge_ops(out, _mean_gauge_fields)
        # Structural, so it is known here for every mode -- and being known at BUILD time is what
        # lets the warning fire even when the solve is later wrapped in jit, where the residual
        # guard cannot.
        _saddle_pos = _saddle_block_positions(out, domain, volume_terms)
        out._saddle_blocks = tuple(nm for _i, nm in _saddle_pos)
        out._saddle_block_indices = tuple(i for i, _nm in _saddle_pos)
        # A field whose every term is region-restricted has DOFs on the rest of the mesh that sit in no
        # equation. Caught at BUILD, naming the field and the region -- the alternative is a generic
        # "may be singular/ill-posed" from the matrix-free solver, or silent garbage from a direct one.
        # `_block_field_keys` is the assembler's own field order and is what `offsets` indexes;
        # `_field_keys` walks the trace and can order them differently (measured: a Taylor-Hood form
        # whose momentum term mentions `v` first still assembles `p` as block 0). Using the walk order
        # would compare one field's regions against another field's points.
        _bkeys = list(getattr(out, "_block_field_keys", None) or _field_keys(_orig_constraints))
        _starved = _starved_dofs(out, domain, _row_reach, _bkeys)
        if _starved:
            _nm = _field_names(_orig_constraints)
            _keys = _bkeys
            _lines = []
            for _i, _regions, _n in _starved:
                _rs = ", ".join(repr(str(r)) for r in _regions)
                _lines.append(
                    f"  field {_nm.get(_keys[_i], '?')!r} (block {_i}): {_n} DOFs, "
                    f"every term reaching it is restricted to {_rs}"
                )
            # Recorded, NOT raised here. A `jno.fem` whose terms cover one region is a legitimate
            # INTERMEDIATE: `jno.core([femL, fdmR, ...])` and `jno.dd.couple` build exactly that, one
            # sub-problem per subdomain, and the DOFs outside each one are governed by its partner
            # through the coupling. Raising at build time made those unbuildable and broke five
            # domain-decomposition tests that pass on main. Structural singularity only matters for a
            # system somebody SOLVES on its own, so the check moved to `FEM.solve` -- which the
            # decomposition never calls (it drives `prob._op` directly).
            out._starved_message = (
                "jno.fem: these DOFs appear in no term and carry no prescribed value, so the system is "
                "structurally singular:\n" + "\n".join(_lines) + "\n"
                "Give the field a term over the region it is missing from -- for a field that carries no "
                "physics there, a cheap `eps * u * phi` on that region is enough. A Dirichlet pin on the "
                "region is a different model, not a cheaper spelling of the same one: it prescribes the "
                "field there rather than letting the physics set it. (It does now COVER the region -- a "
                "region's Dirichlet nodes resolve from mesh topology; the earlier warning here, that a "
                "pin reached only 32 of 33 nodes through a proximity test, described behaviour that has "
                "since been fixed.) This checks only that every DOF is REACHED by some term -- it does "
                "not detect a missing gauge or an unrestrained rigid-body mode. If this form is one "
                "subdomain of a coupling, it is not an error: build it, and let `jno.core` / "
                "`jno.dd.couple` solve it together with its partner."
            )
        # The one line that says whether jNO understood the problem: the mode it fixed, the dof
        # count, and how EVERY term was classified. All of it already existed on the object -- it was
        # only ever visible to someone who typed `fem` in a REPL, so a script showed gmsh progress
        # and nothing about its own physics.
        from .utils.logger import get_logger

        get_logger().info(str(out))
        return out

    volume_terms: List[Any] = []
    boundary_terms: dict[str, List[Any]] = {}
    dirichlet_values: dict[str, Any] = {}
    # All-component vs per-component Dirichlet is tracked per (field, region), not per region:
    # in a multi-field problem a vector field's per-component BC and a scalar field's
    # all-component BC may legitimately share a wall. (The actual coupled BCs come from the
    # field-keyed `dirichlet_raw` below; `dirichlet_values` only feeds the single-field path.)
    dirichlet_style: dict[tuple, str] = {}  # (field_key, region) -> "all" | "per_component"
    dirichlet_raw: List[Any] = []  # (field_key, region, comp, value) for the multi-field path
    ic_residuals: List[Any] = []
    classification: List[str] = []

    # Classify every constraint against its ORIGINAL coordinate tags before touching
    # any of them. `_retag_coords_for_quadrature` mutates the shared coordinate
    # Variables in place, so classifying up front prevents one constraint's retag from
    # leaking into another's region detection — e.g. two surface terms on the same
    # region (a Neumann load + a Robin term) that share the bound boundary coordinates.
    # Point loads (a test function called at point coordinates) are not region terms: they are taken
    # out here, before classification, and assembled by the native path through the shape functions
    # of the elements that hold the points.
    point_terms, constraints = _split_point_terms(list(constraints))
    classified = [
        (c, _contains(c, TestFunction), _contains(c, TrialFunction), *_region_and_support(c, domain)) for c in constraints
    ]
    # Whose rows each term populates, captured HERE because `_retag_coords_for_quadrature` below
    # rewrites the coordinate tags in place and the region is unrecoverable afterwards.
    _row_reach = _term_row_reach(classified)

    for c, has_test, has_trial, support, region in classified:
        if support == "initial":
            # initial condition: a trial-only residual `u(initial) - u0` on the t0 slice
            if has_test:
                raise ValueError("jno.fem: an initial-condition residual on 'initial' must not contain the test function.")
            ic_residuals.append(_bare(c))
            classification.append("initial")
        elif has_test:
            _retag_coords_for_quadrature(c, support, region)
            bare = _clean_weak_summands(_bare(c), support)
            if bare is None:  # the whole term is a structural zero (`0 * v`): nothing to assemble
                continue
            if support == "volume":
                if region != "volume" and not _dd_overlap:
                    # Sub-domain term: multiply by the region's per-cell indicator so it integrates over
                    # that region's cells only. Stays a plain volume term (whole-mesh quadrature); the
                    # RegionMask zeroes the integrand outside the region (resolved in the assembly kernel).
                    # ``_dd_overlap`` skips this: a region-local matrix can't couple in an overlapping-Schwarz
                    # step (its artificial boundary reaches no neighbour cells), so the overlap driver rebuilds
                    # the FEM WHOLE-MESH while keeping the ``volume@{region}`` label below (still detectable).
                    bare = RegionMask(region) * bare
                volume_terms.append(bare)
                classification.append("volume" if region == "volume" else f"volume@{region}")
            else:
                boundary_terms.setdefault(region, []).append(bare)
                classification.append(f"surface@{region}")
        elif has_trial:
            # A trial-only residual is a Dirichlet pin `u(region) - g`. It lives on a boundary region,
            # the 'initial' region (IC), OR a **named interior sub-region** (`domain.region(name, poly)`,
            # keyed in `_source_regions`) — pinning that region's whole node set, a volumetric hard
            # constraint used by subdomain / domain-decomposition solves. The default whole-domain
            # `volume` is still rejected (that signals a forgotten test function).
            # A `domain.tag` point set that is not a boundary region (a corner node, a band of interior
            # nodes) classifies as a volume term on that tag too; it pins its node set the same way.
            is_subregion_pin = support == "volume" and (
                region in (getattr(domain, "_source_regions", {}) or {})
                or region in (getattr(domain, "_tag_predicates", {}) or {})
                or _is_volume_region(domain, region)
            )
            if support != "boundary" and not is_subregion_pin:
                raise ValueError(
                    "jno.fem: a residual with the trial but no test function must live on a boundary "
                    "region (Dirichlet), the 'initial' region (IC), a named interior sub-region "
                    "(domain.region(...)), or a shape.regions body. Got the whole-domain volume — did "
                    "you forget the test function?"
                )
            comp, value, value_node = _dirichlet_spec(_bare(c))
            fk = _field_key_of(c)
            dirichlet_raw.append((fk, region, comp, value, value_node))
            style_key = (fk, region)
            if comp is None:  # all components: u(region) - g
                if dirichlet_style.get(style_key) == "per_component":
                    raise ValueError(
                        f"jno.fem: the same field on region {region!r} mixes all-component "
                        f"(u({region})-g) and per-component (u({region})[i]-g) Dirichlet."
                    )
                dirichlet_style[style_key] = "all"
                dirichlet_values[region] = value
                classification.append(f"dirichlet@{region}")
            else:  # one component (roller/symmetry): u(region)[i] - g
                _n_comp = _field_num_components(c)
                if not 0 <= comp < _n_comp:
                    raise ValueError(
                        f"jno.fem: Dirichlet component index {comp} is out of range for a field with "
                        f"{_n_comp} component(s)."
                    )
                if dirichlet_style.get(style_key) == "all":
                    raise ValueError(
                        f"jno.fem: the same field on region {region!r} mixes all-component "
                        f"(u({region})-g) and per-component (u({region})[i]-g) Dirichlet."
                    )
                dirichlet_style[style_key] = "per_component"
                current = dirichlet_values.get(region)
                current = dict(current) if isinstance(current, dict) else {}
                _key = _component_key(comp, c)
                current[_key] = value
                dirichlet_values[region] = current
                classification.append(f"dirichlet@{region}[{_key}]")
        else:
            raise ValueError("jno.fem: a residual contains neither the trial nor the test function.")

    # Slip conditions were peeled off before this loop, so they carry no entry yet. APPEND them (never
    # insert): `classification` is zipped positionally against `_constraints` elsewhere, and the peeled
    # terms are absent from that list — trailing entries stay clear of the pairing while still making
    # the condition visible in `fem.classification`, which is how a user confirms it was recognised at
    # all (the failure this whole feature exists to prevent was a condition that showed up nowhere).
    classification.extend(f"slip@{spec[1]}" for spec in slip_bcs)

    _check_movable_bc_nodes(domain, dirichlet_raw, boundary_terms)
    for U, ucomp, value_node in const_pins:
        # One DOF: the native assembler resolves any region of a constant field to its single node.
        _vn = _bare(value_node)
        dirichlet_raw.append((U.field_key, "__constant__", ucomp, _value_from_node(_vn), _vn))
        classification.append(f"dirichlet@{U.name}" + ("" if ucomp is None else f"[{ucomp}]"))
    classification.extend(f"tie@{region}->{U.name}" for _fk, region, _c, U, _uc in const_ties)
    _plan = getattr(domain, "_shape_plan", None)
    if _plan is not None and getattr(_plan, "_node", None) is not None:
        from .geometry import parametric as _par

        _wires = _par.unfollowed(_plan) if _par.has_params(_plan._node) else []
        if _wires:
            raise NotImplementedError(
                f"jno.fem: the line region(s) {_wires} have `jno.np.parameter`s in their vertices or "
                "radius. The mesh follows a design by stretching along x, y and z between face planes, "
                "which does not move a tube along its own path, so this FEM would integrate over the "
                "wire at its reference position whatever the design. Keep the parametric wire out of "
                "the meshed domain (a jno.peec line on its own, its heat as point loads), or give it "
                "numbers."
            )

    if is_vpinn and multifield:
        # Single-field is a real boundary, not a guard: the network-trial lowering wraps ONE primary
        # unknown (`detect_primary_state_field` / `wrap_primary_state`), and carrying several would
        # mean threading a field identity through that wrapping. The IR already reserves the slot for
        # it -- `LoweredChannelTerm.variable_id`, filterable in `select`/`sum_coeffs` -- but the
        # extractor assigns 0 everywhere and the consumer only reads field 0.
        #
        # Say what to do instead, because there IS a route: a coupled system whose fields share a test
        # space IS one vector field, and a vector VPINN works. Verified on
        # `-Lap a = fa + b, -Lap b = fb`: written as `u = (a, b)` it trains, against an FEM solve of
        # the identical form (tests/test_vpinn_integration.py::TestVpinnCoupledAsVector).
        raise NotImplementedError(
            "jno.fem: a VPINN (network trial) is single-field -- the lowering wraps one primary "
            "unknown. Write the coupled system as ONE VECTOR field instead: `d.unknown.vector(n)` "
            "with an n-output network, inter-field coupling as component terms "
            "(`u[1] * v[0]`) and per-component sources (`f0 * v[0] + f1 * v[1]`). That is the same "
            "system and it trains. Fields needing DIFFERENT test spaces (a Taylor-Hood pair, say) "
            "have no route yet."
        )

    # ---- second-order in time (`u_tt`): reduce to a first-order augmented (u, v=u_t) block ----
    # A weak term carrying a SECOND temporal derivative is lowered to the equivalent first-order
    # system in y=[u, v] (v=u_t) and integrated by the energy-conserving trapezoidal rule -- the
    # canonical wave / elastodynamics path the first-order route cannot express. Intercept here,
    # before the 1D / non-nodal / multifield branches, with explicit fail-loud scope guards.
    from .utils.solver.solver_helper import max_temporal_derivative_order as _max_temporal_order

    # Lagrange u_tt -> the native augmented [u, v] block here. A NON-NODAL (Argyris/Hermite) u_tt is NOT
    # intercepted: it falls through to the non-nodal branch below, which builds the same augmented block from
    # its own push-forward assembly / pins / IC-projection (so the C¹ element gets dynamic plates too).
    # 1D u_tt falls through to the native 1D branch (its assembler builds the augmented [u, v] block);
    # only the 2D/3D nodal-Lagrange route is intercepted here (a non-nodal / 1D u_tt has its own path).
    _second_order = any(_max_temporal_order(_bare(c)) >= 2 for c in constraints)
    if _second_order and getattr(domain, "dimension", None) != 1 and not (_trial_spaces(constraints) - _NATIVE_SPACES):
        _so_bares = (
            list(volume_terms) + [e for exprs in boundary_terms.values() for e in exprs] + [_bare(c) for c in ic_residuals]
        )
        if _bares_have_complex_coeff(_so_bares):
            # The augmented real [u; v] assembly casts complex coefficients to float — it silently
            # DROPPED the imaginary part (measured: is_complex False, a bare numpy ComplexWarning the
            # only trace). Raise instead; the 1D and non-nodal complex branches already do.
            raise NotImplementedError(
                "jno.fem: a COMPLEX coefficient on a second-order-in-time (u_tt) form is not wired — "
                "the augmented real [u; v] block would silently drop the imaginary part. Keep the "
                "u_tt coefficients real, or write the problem first-order in time (a complex "
                "transient IS supported and fuses into the real 2n block)."
            )
        if multifield and periodic_ties:
            raise NotImplementedError(
                "jno.fem: periodic ties on a coupled second-order-in-time form are not supported yet."
            )
        if couplings:
            # This route returns its augmented block without passing through `_finalize`, where a
            # Coupling is folded in -- so the coupling was DROPPED, silently: a `1e6 * u` coupling left
            # the trajectory bit-identical to the uncoupled one.
            raise NotImplementedError(
                "jno.fem: a nonlocal term (d.irradiation) on a second-order-in-time (u_tt) form is not wired -- "
                "the augmented [u; v] block has no slot for it, and it would be dropped. Write the problem "
                "first order in time with an explicit velocity field (a first-order transient takes the "
                "term), or express the term locally in the weak form."
            )
        # Coupled second-order-in-time is the SAME augmented formula with the coupled M2/C/K blocks —
        # one assembler serves both, so damping, a nonlinear spatial operator and driven boundaries
        # apply to the coupled case with no second copy of the path.
        _so = _assemble_second_order_time(
            domain,
            volume_terms,
            boundary_terms,
            dirichlet_values,
            dirichlet_raw,
            ic_residuals,
            classification,
            order=1 if multifield else _infer_order(constraints),
            vec=vec or 1,
            quad_degree=quad_degree,
            multifield=multifield,
        )
        _so._term_source = (domain, volume_terms)
        if periodic_ties:
            # Bloch / phononic in the time domain: reduce the augmented [u, v] block by the field
            # prolongation P (duplicated per block inside _reduce_transient_block_periodic).
            #
            # Prescribed DOFs go through the SAME exclude/restore the first-order routes use. Without it a
            # wall value on a tied face was lost silently wherever the two sides of the tie disagree about
            # it: `PᵀAP` sums the eliminated DOF's row into its partner's, so a value held on one side only
            # (or a non-periodic one, g = x on a wall meeting the tie) was averaged or overwritten --
            # measured 0.5 and 1.0 off the prescribed value on a u_tt membrane, while the same data written
            # without the corner conflict held it exactly.
            _tdp, _ttv = _prescribed_dofs(domain)
            _cells = getattr(domain, "_fem_native_assembly_cells", None)
            _eo = int(getattr(domain, "_fem_native_assembly_order", 1))
            _periodic = _build_periodic_reduction(
                domain,
                periodic_ties,
                _so.points,
                _cells,
                _eo,
                vec or 1,
                exclude_dofs=[int(d) for d, _g in _tdp] + _ttv,
            )
            _periodic = _annotate_reduced_dirichlet(_periodic, _tdp, _ttv)
            _so._op = reduce_op_periodic(_so._op, "transient", _periodic)
            _so._periodic = _periodic
        return _so

    # ---- non-nodal element families (RT / Nedelec / Argyris): native push-forward assembler ----
    # These families need a basis push-forward, so -- like the 1D path -- assemble natively and reuse
    # the shared integrand evaluator (which carries space-guarded branches for the physical basis).
    _nonnodal_families = _trial_spaces(constraints) - _NATIVE_SPACES
    # `u.across(main)` (a two-face boundary coupling) is assembled by the non-nodal path's general
    # boundary-integrand machinery, which also carries Lagrange fields -- so a Lagrange-only form that
    # reads it (a 2-D A_z eddy problem with a thin-conductor two-port) is routed there too.
    # A face operator `jno.np.sqrtm(L)(trace)` (`faceop_*`, a dense block over one face) is assembled there too.
    _reads_across = any(
        isinstance(n, Variable) and str(getattr(n, "tag", "")).startswith(("across_", "faceop_"))
        for c in constraints
        for n in _walk(_bare(c))
    )
    if _reads_across and not _nonnodal_families:
        _nonnodal_families = {"Lagrange (across)"}
    # A term on a body's faces INSIDE the mesh (`d.tag(..., region=body)`) likewise: the nodal assemblers
    # walk boundary facets only, so such a term -- a load in particular -- would be dropped without a word.
    _iface = set(getattr(domain, "_interior_face_tags", ()) or ())
    if _iface and not _nonnodal_families and any(r in _iface for r in boundary_terms):
        _nonnodal_families = {"Lagrange (interior faces)"}
    # A 1D Hermite field is NOT routed here: its element is the classical cubic beam, which the 1D
    # assembler builds directly (no push-forward — a straight interval has a constant Jacobian).
    _hermite_1d = getattr(domain, "dimension", None) == 1 and _nonnodal_families == {"Hermite"}
    _cd = getattr(getattr(domain, "mesh", None), "cells_dict", None) or {}
    if _nonnodal_families and ("quad" in _cd or "hexahedron" in _cd):
        # The non-nodal (push-forward) assembler is built on simplices; on a tensor-product mesh it failed with a bare
        # KeyError 'triangle'. Name what routed the form there instead.
        _why = (
            f"a term on a tag inside the mesh ({', '.join(sorted(r for r in boundary_terms if r in _iface))}: d.tag(..., region=...) "
            "over an interface)"
            if _nonnodal_families == {"Lagrange (interior faces)"}
            else f"the element famil{'y' if len(_nonnodal_families) == 1 else 'ies'} {sorted(_nonnodal_families)}"
        )
        raise NotImplementedError(
            f"jno.fem: {_why} is assembled by the non-nodal path, which works on triangles and tetrahedra only; this mesh "
            "has quadrilaterals or hexahedra. Mesh with triangles (no .quad()), or write the condition on the domain "
            "boundary."
        )
    if _nonnodal_families and not _hermite_1d:
        # The push-forward assembler is built on triangles/tets, so a non-nodal family on a LINE mesh
        # died with a bare ``KeyError: 'triangle'`` from the topology lookup — a cryptic failure for a
        # perfectly reasonable request. Name the dimension mismatch instead. Hermite is the exception:
        # its 1D counterpart is the classical cubic beam element, assembled by the 1D path below.
        # (RT/N1curl are vector H(div)/H(curl) spaces and Argyris/Morley are triangle elements.)
        if getattr(domain, "dimension", None) == 1 and _nonnodal_families != {"Hermite"}:
            _no1d = sorted(_nonnodal_families - {"Hermite"})
            raise NotImplementedError(
                f"jno.fem: the non-nodal element famil{'y' if len(_no1d) == 1 else 'ies'} {_no1d} "
                f"{'is' if len(_no1d) == 1 else 'are'} defined on triangles/tets and "
                "has no 1D counterpart — a 1D line domain supports Lagrange (any order) and Hermite "
                "(the C1 cubic beam element). Use a 2D/3D domain, or space='Lagrange'/'Hermite' in 1D."
            )
        from .utils.solver.fem_nonnodal import assemble_fem_nonnodal

        # ---- complex non-nodal (RT/Nédélec/Argyris): the Re/Im coefficient split, assembled by the
        # non-nodal push-forward assembler. The basis is real, so ``Re(c·T) = Re(c)·T``: wrapping each
        # term in ``.real``/``.imag`` gives two ordinary real systems A_r/A_i, fused at finalize into
        # the real 2n block ``[[A_r,-A_i],[A_i,A_r]]`` and recombined to a complex
        # ``u`` — needed for time-harmonic Maxwell (complex ε, the ``i k₀`` impedance BC). A runtime
        # parameter is allowed (the complex *inverse*): each ``.real``/``.imag`` leg carries the parameter,
        # so ``assemble_fem_nonnodal`` returns parametric ``FemLinearSystem`` legs and the fused solve
        # builds a differentiable trace node — exactly like the nodal complex inverse. Without this split the
        # plain real assembler would SILENTLY cast the imaginary part away, so the compositions that are still
        # unwired (transient / nonlinear / neural-coefficient) raise rather than mislead. ----
        _nn_bares = volume_terms + [e for exprs in boundary_terms.values() for e in exprs]
        if _bares_have_complex_coeff(_nn_bares):
            from .utils.solver.weak_form import _contains_temporal_derivative as _ctd_nn
            from .utils.solver.weak_form import _is_obviously_nonlinear_in_unknown as _nlin_nn

            if any(_ctd_nn(b) for b in _nn_bares):
                raise NotImplementedError(
                    "jno.fem: a complex non-nodal (RT/Nédélec/Argyris) *transient* form is not wired — only "
                    "the steady linear complex form is. (The real assembler would silently drop the imaginary "
                    "part, so this raises instead.)"
                )
            if has_neural_coeff:
                raise NotImplementedError(
                    "jno.fem: a *neural-coefficient* complex non-nodal (RT/Nédélec/Argyris) form is not wired "
                    "yet — the runtime-parameter complex non-nodal inverse IS (below). (Raises rather than "
                    "silently dropping the imaginary part.)"
                )
            if any(_nlin_nn(domain, b) for b in _nn_bares):
                raise NotImplementedError(
                    "jno.fem: a complex non-nodal *nonlinear* form is not wired — complex forms assemble as "
                    "linear real-equivalent blocks. (Raises rather than silently dropping the imaginary part.)"
                )
            # --- ONE complex assembly when the complex data provably stays on the volume path ---
            # The basis is real and only the coefficient is complex, so a single data pass with a
            # real linearisation point yields the complex operator directly; the Re/Im legs every
            # downstream consumer reads are derived from it. The historic split below runs the FULL
            # assembler twice -- measured on a 275k-tet mixed N1E x Lagrange build, the second leg
            # alone was +1.3 GB of peak. The gate fails CLOSED: parametric forms (runtime
            # parameters, trainable coordinates), a complex literal in a BOUNDARY term
            # (impedance / incident), and flux/rotation BCs keep the two-leg split until each is
            # verified complex-clean on this path.
            _cx_bd = any(_bares_have_complex_coeff(exprs) for exprs in boundary_terms.values())
            from .utils.solver.parametric_helpers import _collect_runtime_parameter_exprs as _rt_collect

            _rt_nn: dict = {}
            for _b in _nn_bares:
                _rt_collect(_b, _rt_nn)
            # A REAL-valued flux/rotation entry is the ordinary essential trace pin (the PEC
            # ``n x u = 0`` classifies here) and shares the dtype-generic pin machinery; only a
            # complex VALUE would touch unverified ground (e.g. the host-assembled RT load).
            _cx_fluxlike = any(
                (isinstance(_e[-1], complex) and _e[-1].imag != 0) or _node_has_complex_literal(_e[-1])
                for _e in tuple(flux_bcs) + tuple(rotation_bcs)
            )
            _single = _COMPLEX_SINGLE_ASSEMBLY and not (
                _cx_bd or _cx_fluxlike or _rt_nn or (getattr(domain, "_trainable_coords", None) or [])
            )
            if _single:
                domain._fem_problem = None
                op_c, _mode_c, offsets = assemble_fem_nonnodal(
                    domain,
                    volume_terms,
                    boundary_terms,
                    dirichlet_raw,
                    [],
                    flux_bcs=flux_bcs,
                    rotation_bcs=rotation_bcs,
                    quad_degree=quad_degree,
                )
                if _mode_c == "linear" and isinstance(op_c, tuple):
                    from jax.experimental import sparse as _jsp

                    from .utils.solver.fem_utils import compress_eager as _ce

                    A_c, b_c = op_c
                    b_c = jnp.asarray(b_c)
                    if not (jnp.iscomplexobj(A_c.data) and jnp.iscomplexobj(b_c)):
                        raise RuntimeError(
                            "jno.fem internal: the single-pass complex assembly returned a REAL system "
                            "for a form with a complex coefficient -- the imaginary part was silently "
                            "cast away somewhere in the element path. Refusing to build a half-cast "
                            "operator; set jno._fem._COMPLEX_SINGLE_ASSEMBLY = False to use the "
                            "two-leg split while this is reported."
                        )
                    _fl = dict(
                        indices_sorted=bool(getattr(A_c, "indices_sorted", False)),
                        unique_indices=bool(getattr(A_c, "unique_indices", False)),
                    )
                    # compress_eager drops each leg's explicit zeros (a term whose Re or Im part
                    # vanishes keeps its slots in the shared complex pattern), reproducing the leg
                    # sizes the split produced; the indices array is shared until then.
                    op_r = (_ce(_jsp.BCOO((A_c.data.real, A_c.indices), shape=A_c.shape, **_fl)), b_c.real)
                    op_i = (_ce(_jsp.BCOO((A_c.data.imag, A_c.indices), shape=A_c.shape, **_fl)), b_c.imag)
                    return _finalize(
                        FEM(
                            domain=domain,
                            op=(op_r, op_i),
                            classification=classification,
                            mode="complex",
                            offsets=offsets,
                        )
                    )
                # an unexpected shape (the gate mis-judged): the two-leg split below stays correct

            real_bd = {tag: [e.real for e in exprs] for tag, exprs in boundary_terms.items()}
            imag_bd = {tag: [e.imag for e in exprs] for tag, exprs in boundary_terms.items()}
            domain._fem_problem = None
            op_r, _mr, offsets = assemble_fem_nonnodal(
                domain,
                [b.real for b in volume_terms],
                real_bd,
                dirichlet_raw,
                [],
                flux_bcs=flux_bcs,
                rotation_bcs=rotation_bcs,
                quad_degree=quad_degree,
            )
            op_i, _mi, _oi = assemble_fem_nonnodal(
                domain,
                [b.imag for b in volume_terms],
                imag_bd,
                dirichlet_raw,
                [],
                flux_bcs=flux_bcs,
                rotation_bcs=rotation_bcs,
                quad_degree=quad_degree,
            )
            return _finalize(
                FEM(domain=domain, op=(op_r, op_i), classification=classification, mode="complex", offsets=offsets)
            )

        op, mode, offsets = assemble_fem_nonnodal(
            domain,
            volume_terms,
            boundary_terms,
            dirichlet_raw,
            ic_residuals,
            flux_bcs=flux_bcs,
            rotation_bcs=rotation_bcs,
            quad_degree=quad_degree,
        )
        return _finalize(FEM(domain=domain, op=op, classification=classification, mode=mode, offsets=offsets))

    # ---- 1D (segment): a 1D line domain is assembled by the native 1D path ----
    # The native 1D assembler reuses the same integrand evaluator and returns the
    # same (op, mode) the FEM container expects; it needs no problem-object
    # scaffolding (coordinate vars resolve from the per-element quadrature points).
    # A VPINN form is the exception: its trial is a NETWORK, not an FE field, so there is no linear
    # system to assemble — it test-projects onto the FE test space further down, on the native
    # fem_context (which now builds on an interval too).
    if getattr(domain, "dimension", None) == 1 and not is_vpinn:
        from .utils.solver.fem_1d import assemble_fem_1d, assemble_fem_1d_multifield

        if getattr(domain, "_trainable_coords", None):
            raise NotImplementedError(
                "jno.fem: the 1-D assembler does not read coordinate parameters (`x.trainable()`), so it "
                "would solve the reference mesh whatever the design. Moving a 1-D mesh is not supported yet."
            )

        _order_1d = _infer_order(constraints)
        # ---- complex 1D: the same real-equivalent split the 2D/3D and non-nodal paths use ----
        # Every other `_is_complex_form` dispatch sits BELOW this branch, so before this a `1j` on a
        # line domain reached the real assembler: the stiffness came out complex128 while the load
        # scatter dropped its imaginary part (a numpy ComplexWarning, no jNO error), and the solve then
        # died inside jax's spsolve on a dtype mismatch. Assemble the Re and Im legs separately and let
        # `_fuse_complex_steady` build the real 2n block — which also carries the parametric legs, so a
        # 1D complex *inverse* rides the same path.
        _cx_bd = any(_bares_have_complex_coeff(exprs) for exprs in boundary_terms.values())
        from .utils.solver.fem_1d import complex_dirichlet_regions

        if not (_bares_have_complex_coeff(volume_terms) or _cx_bd) and (
            _cx_real := complex_dirichlet_regions(domain, dirichlet_values)
        ):
            # A complex essential value on a REAL 1-D form reached `float(g)` in the Dirichlet assembly and
            # failed with a bare TypeError; 2-D/3-D refuse it by name, so does 1-D now.
            raise NotImplementedError(
                f"jno.fem: a COMPLEX essential value on region(s) {sorted(set(_cx_real))} of a real 1D form is "
                "not supported -- the Dirichlet rows hold real values. Use a real essential value and carry the "
                "complex part in the operator or the source (a `1j` there makes the form complex)."
            )
        if _bares_have_complex_coeff(volume_terms) or _cx_bd:
            from .utils.solver.weak_form import _contains_temporal_derivative as _ctd_1d
            from .utils.solver.weak_form import _is_obviously_nonlinear_in_unknown as _nlin_1d

            _cx_all = list(volume_terms) + [t for ts in boundary_terms.values() for t in ts]
            # Each guard below refuses a path where the real assembler would silently drop the
            # imaginary part rather than fail — the same reason the non-nodal complex branch raises.
            if multifield:
                raise NotImplementedError(
                    "jno.fem: a complex COUPLED 1D system is not wired — the 1D block assembler has no "
                    "Re/Im split. Use a single complex field, or a 2D/3D domain for the coupled case."
                )
            if ic_residuals or any(_ctd_1d(b) for b in _cx_all):
                raise NotImplementedError(
                    "jno.fem: a complex *transient* 1D form is not wired — only the steady linear complex "
                    "form is. (The real assembler would silently drop the imaginary part, so this raises.)"
                )
            if any(_nlin_1d(domain, b) for b in _cx_all):
                raise NotImplementedError(
                    "jno.fem: a complex *nonlinear* 1D form is not wired — complex forms assemble as "
                    "linear real-equivalent blocks. (Raises rather than dropping the imaginary part.)"
                )
            # Both legs share one Dirichlet row set, which imposes `Re u = g, Im u = 0` — right for a
            # real g, inexpressible for a complex one (see `complex_dirichlet_regions`). 2D/3D takes
            # the same shared-row route and refuses it the same way (verified: both raise on
            # `u(xb, yb) - (0.5+0.25j)`); this comment used to say 2D/3D silently dropped Im(g),
            # which is no longer true. The restriction is on the essential VALUE only — the operator
            # and the source stay complex, and the solution has an imaginary part everywhere.
            if _cx_dbc := complex_dirichlet_regions(domain, dirichlet_values):
                raise NotImplementedError(
                    f"jno.fem: a COMPLEX essential value on region(s) {sorted(set(_cx_dbc))} of a 1D complex "
                    "form is not supported — the Re/Im legs share one Dirichlet row set, which can impose "
                    "Re u = g with Im u = 0 but not a prescribed Im u. Use a real essential value and carry "
                    "the complex part in the operator or the source."
                )
            _cx_quad = quad_floor(quad_degree, 2 * _order_1d, f"a P{_order_1d} mass term")
            _cx_legs = [
                assemble_fem_1d(
                    domain,
                    [getattr(b, _part) for b in volume_terms],
                    {tag: [getattr(e, _part) for e in exprs] for tag, exprs in boundary_terms.items()},
                    dirichlet_values,
                    [],
                    vec=vec,
                    quad_degree=_cx_quad,
                    order=_order_1d,
                )[0]
                for _part in ("real", "imag")
            ]
            return _finalize(
                FEM(domain=domain, op=tuple(_cx_legs), classification=classification, mode="complex", offsets=None)
            )

        if multifield:  # coupled 1D -> native block assembly
            # `u_tt` on a coupled system builds the augmented [u_all; v_all] block, which reports its
            # own offsets (displacement blocks then velocity blocks) — hence no override below.
            op, mode, offs_1d = assemble_fem_1d_multifield(
                domain,
                volume_terms,
                boundary_terms,
                dirichlet_raw,
                ic_residuals,
                quad_degree=quad_degree,
                second_order=_second_order,
            )
        else:
            offs_1d = None
            op, mode = assemble_fem_1d(
                domain,
                volume_terms,
                boundary_terms,
                dirichlet_values,
                ic_residuals,
                vec=vec,
                # a P2 mass term is degree 4, so the rule must be raised with the order (mirrors the
                # 2D/3D path); too few Gauss points would under-integrate the mass silently. The
                # Hermite beam's stiffness ∫w''v'' is degree 2 in xi but its mass ∫wv is degree 6, so
                # it needs the same rule a P3 Lagrange field would.
                quad_degree=quad_floor(
                    quad_degree,
                    6 if _hermite_1d else 2 * _order_1d,
                    "a Hermite beam's mass term" if _hermite_1d else f"a P{_order_1d} mass term",
                ),
                order=_order_1d,
                space="Hermite" if _hermite_1d else "Lagrange",
                rotation_bcs=rotation_bcs,
            )
        # a second-order SINGLE-FIELD 1D block carries the augmented state y=[u; v] (size 2N) -> field
        # offsets [0, N, 2N]. The coupled route already returned its own augmented layout.
        if _second_order and mode == "transient" and not multifield:
            _nh = int(np.asarray(op.state0).shape[0]) // 2
            offs_1d = [0, _nh, 2 * _nh]
        return _finalize(FEM(domain=domain, op=op, classification=classification, mode=mode, offsets=offs_1d))

    order = _infer_order(constraints)
    quad_degree = quad_floor(quad_degree, 2 * order, f"a P{order} mass term")

    # ---- coupled / mixed multi-field -> block (multi-variable) assembly ----
    if multifield:
        return _finalize(
            _assemble_multifield(
                domain,
                volume_terms,
                boundary_terms,
                dirichlet_raw,
                ic_residuals,
                classification,
                quad_degree=quad_degree,
                evolution=_evolution,
                bounded=bool(_bounds),
            )
        )

    # ---- single field: element defaults to the field order (P1->TRI3/TET4,
    # P2->TRI6/TET10); a higher-order field bumps the quadrature for exactness. ----
    element_type = _element_for(domain.dimension, order)
    quad_degree = quad_floor(
        quad_degree, 2 * order, f"a P{order} mass term"
    )  # factory uses 2*degree+1; bump to the field's order

    # ---- build IR with explicit regions, then detect transient vs steady. This is done so the
    # native path can route from the IR alone: split each weak constraint into additive sub-terms
    # (one LoweredChannelTerm each), matching lower_weak_form's granularity --
    # required so the transient route can separate the mass term (u_t * phi) from the spatial operator. ----
    terms: List[LoweredChannelTerm] = []

    def _emit_terms(bare: Any, support: str, region_id: str) -> None:
        for sign, sub in _split_additive_terms(domain, bare):
            terms.append(
                LoweredChannelTerm(
                    sign=sign,
                    support=support,
                    region_id=region_id,
                    channel="raw",
                    coeff=_apply_sign(domain, sign, sub),
                    variable_id=0,
                    value_shape=(),
                    original_expr=sub,
                )
            )

    for bare in volume_terms:
        _emit_terms(bare, "volume", "volume")
    for tag, exprs in boundary_terms.items():
        for bare in exprs:
            _emit_terms(bare, "boundary", tag)

    if not terms:
        raise ValueError("jno.fem: no weak-form (test-function) terms found to assemble.")

    ir = LoweredWeakForm(domain=domain, terms=terms)
    weak_bares = volume_terms + [e for exprs in boundary_terms.values() for e in exprs]
    is_transient = any(_contains_temporal_derivative(b) for b in weak_bares)

    # Evolution + real-transient (`u.t`) or complex is the last structural rejection (needs the IR): the
    # load path is the *pseudo-time* march (`domain(tau=...)`, no `u.t`), and the return map is real.
    if _evolution and (is_transient or _is_complex_form(domain, ir)):
        raise NotImplementedError(
            "jno.fem: `state.evolves(...)` cannot combine with a real time derivative (`u.t`) or a complex "
            "form — the load path is the *pseudo-time* march over `domain(tau=...)`, not a `u.t` transient, "
            "and the constitutive update is real. Drop `u.t`/complex, or drive time through the `tau` grid."
        )

    # ---- native Lagrange (single field): the standard fast path. Covers 2D triangle and 3D tet (incl.
    # Neumann/Robin surfaces), steady and transient, runtime-parametric or not, with constant or
    # time-varying g(x, t) Dirichlet data and a time-dependent source. complex / VPINN / transient-periodic
    # fall through to the specialized branches below. ----
    from .utils.solver.parametric_helpers import _contains_runtime_parameter as _crp

    # Native periodic is wired for the STEADY single-field case that ``_finalize`` reduces -- scalar or
    # vector, both non-parametric (reduced eagerly at solve) and runtime-parametric (reduced per-call
    # inside FemLinearSystem.solve, after A(θ) is re-formed). A vector tie needs no new weight math: the
    # mortar rows are node-pair weights (`_mortar_rows_2d/3d`) and `prolongation_from_ties` expands them
    # by `kron(P_node, I_vec)`, which `_finalize` already asks for with `vec or 1`. Only the TRANSIENT
    # route pre-builds its reduction in its own branch, so it still falls through here.
    _native_periodic_ok = not periodic_ties or not is_transient
    if point_terms:
        # v1 of point loads: the steady, real, native Lagrange path. Anywhere else they are refused
        # rather than dropped -- the other routes have no place to put them.
        why = (
            "a transient form"
            if is_transient
            else "a complex form"
            if _is_complex_form(domain, ir)
            else "a network-coefficient (VPINN) form"
            if is_vpinn
            else "periodic ties"
            if periodic_ties
            else "an evolving state"
            if _evolution
            else None
            if _native_lagrange_ok(domain, constraints, weak_bares, periodic_ties)
            else "this mesh/element"
        )
        if why is not None:
            raise NotImplementedError(
                f"jno.fem: point loads (`c * v(px, py, pz)`) are supported on steady, real Lagrange problems; "
                f"this one has {why}."
            )
        domain._fem_point_terms = point_terms  # read (and cleared) by assemble_fem_native
    if (
        not is_vpinn
        and _native_lagrange_ok(domain, constraints, weak_bares, periodic_ties)
        and not _is_complex_form(domain, ir)
        and _native_periodic_ok
    ):
        # A time-varying Dirichlet g(x, t) routes native on every first-order transient, parametric or not:
        # the row replacement (linear: the per-step Dirichlet lift in the forcing; nonlinear: u[d] - g(x_d, t)
        # in the residual) is the same code the coupled route runs, re-assembled branch included. It used
        # to be refused here with a runtime parameter or a trainable net in the form, after the coupled route
        # had already been taught to thread it.
        from .utils.solver.fem_native import assemble_fem_native

        domain._fem_problem = None  # native owns this domain's FE state
        op, mode, offs = assemble_fem_native(
            domain,
            volume_terms,
            boundary_terms,
            dirichlet_raw,
            ic_residuals,
            vec=vec or 1,
            quad_degree=quad_degree,
            evolution=_evolution,
            bounded=bool(_bounds),
        )
        if point_terms:
            classification.append(f"point x{len(point_terms)}")
        _fem_obj = FEM(domain=domain, op=op, classification=classification, mode=mode, offsets=offs)
        _fem_obj._point_loads = len(point_terms)
        return _finalize(_fem_obj)

    # ---- native complex (steady, single field): the Re/Im-coefficient split, assembled natively.
    # ``Re(c·T) = Re(c)·T`` for a real FE trial/test ``T``, so wrapping each term in ``.real`` /
    # ``.imag`` gives two ordinary real systems A_r/b_r and A_i/b_i; FEM.solve() forms
    # ``[[A_r, -A_i], [A_i, A_r]]`` and recombines to a complex ``u``. A complex *inverse* (runtime
    # parameter) and the complex *transient* (Schrodinger) path are handled separately below. ----
    if has_neural_coeff and _is_complex_form(domain, ir):
        # A real coordinate-input net in a steady complex form is fine — each Re/Im leg assembles as
        # a parametric FemLinearSystem and _solve_complex_block builds the differentiable trace node,
        # exactly like the scalar complex inverse. The two compositions that would mis-assemble stay
        # rejected: a trainable network's WEIGHTS are not routed into the complex-transient legs (a scalar
        # runtime parameter is), and a solution-dependent net makes the legs nonlinear (no complex Newton).
        if is_transient:
            raise NotImplementedError(
                "jno.fem: a neural coefficient in a complex *transient* form is not supported yet — a runtime "
                "PARAMETER now threads through the complex-transient path (parametric Re/Im legs + a "
                "differentiable trace node), but a trainable NETWORK's weights are not yet routed into those "
                "legs. Use a scalar/field jno.np.parameter coefficient, or a real transient form."
            )
        from .utils.solver.weak_form import _is_obviously_nonlinear_in_unknown as _nlin_cx

        if any(_nlin_cx(domain, b) for b in weak_bares):
            raise NotImplementedError(
                "jno.fem: a solution-dependent neural coefficient (net(u)/net(∇u)) in a complex form "
                "is not supported yet — complex forms assemble as linear real-equivalent blocks."
            )

    if (
        not is_vpinn
        and _is_complex_form(domain, ir)
        and not is_transient
        and _native_lagrange_ok(domain, constraints, weak_bares, periodic_ties)
    ):
        # A runtime parameter is allowed here (the complex *inverse*): assemble_fem_native then returns
        # parametric FemLinearSystem legs and _solve_complex_block builds a differentiable trace node.
        from .utils.solver.fem_native import assemble_fem_native

        real_bd = {tag: [e.real for e in exprs] for tag, exprs in boundary_terms.items()}
        imag_bd = {tag: [e.imag for e in exprs] for tag, exprs in boundary_terms.items()}
        domain._fem_problem = None
        op_r, _mode_r, offs = assemble_fem_native(
            domain, [b.real for b in volume_terms], real_bd, dirichlet_raw, [], vec=vec or 1, quad_degree=quad_degree
        )
        op_i, _mode_i, _offs_i = assemble_fem_native(
            domain, [b.imag for b in volume_terms], imag_bd, dirichlet_raw, [], vec=vec or 1, quad_degree=quad_degree
        )
        return _finalize(FEM(domain=domain, op=(op_r, op_i), classification=classification, mode="complex", offsets=offs))

    # ---- native complex transient (e.g. Schrodinger i u_t = H u): the real-equivalent block, assembled
    # natively. Split the volume terms into the mass (u_t) terms and the spatial terms FIRST -- the mass
    # is real (a real density), so a single steady assembly of the stripped mass gives M (and M_i = 0);
    # the spatial operator's Re/Im parts give A_r, A_i (with the Dirichlet rows handled). The complex IC
    # splits Re/Im across the two blocks. (A complex *mass* coefficient is rejected below.) ----
    if (
        not is_vpinn
        and is_transient
        and _is_complex_form(domain, ir)
        and not multifield
        and _native_lagrange_ok(domain, constraints, weak_bares, periodic_ties)
        and not any(_is_temporal_value_node(vnode) for *_rest, vnode in dirichlet_raw)
    ):
        from .trace import FemLinearSystem as _FLS
        from .utils.solver.backend_blocks import SemidiscreteTimeBlock as _FTB
        from .utils.solver.fem_native import assemble_fem_native
        from .utils.solver.time_route import _infer_time_window, _strip_temporal_trial_derivative
        from .utils.solver.weak_form import _apply_sign, _split_additive_terms

        if getattr(domain, "_trainable_coords", None):
            # A runtime PARAMETER now threads through this path (parametric Re/Im legs below), but a trainable
            # mesh COORDINATE additionally needs the relocation driver, which is real-only. Fail loud.
            raise NotImplementedError(
                "jno.fem: a complex-transient problem cannot carry a trainable mesh coordinate "
                "(Variable.trainable()) yet — the relocation driver is real-only. Relocate a complex *steady* "
                "problem (the real 2N linear path) or a real transient problem instead. (A non-coordinate "
                "runtime parameter in a complex-transient form IS now supported.)"
            )

        mass_stripped, spatial_raw = [], []
        for bare in volume_terms:
            for sign, sub in _split_additive_terms(domain, bare):
                coeff = _apply_sign(domain, sign, sub)
                if _contains_temporal_derivative(sub):
                    mass_stripped.append(_strip_temporal_trial_derivative(coeff))
                else:
                    spatial_raw.append(coeff)
        real_bd = {tag: [e.real for e in exprs] for tag, exprs in boundary_terms.items()}
        imag_bd = {tag: [e.imag for e in exprs] for tag, exprs in boundary_terms.items()}
        domain._fem_problem = None
        # Mass (real): a steady assembly of the stripped u_t * phi term -> M (raw, no Dirichlet).
        (M_raw, _bm), _mm, offs = assemble_fem_native(
            domain, mass_stripped, {}, [], [], vec=vec or 1, quad_degree=quad_degree
        )
        # Spatial Re/Im parts, with the Dirichlet conditions applied to each block. A runtime parameter makes
        # ``assemble_fem_native`` return a parametric ``FemLinearSystem`` leg (the complex-transient INVERSE)
        # instead of a raw ``(A, b)``; the block then carries operator_fn/forcing that re-form ``A(θ)``/``b(θ)``
        # at args, and the fused block wraps a differentiable trace node (mirrors the complex linear
        # inverse). A non-parametric leg keeps the static ``A``/``affine_bias`` block (byte-identical).
        _leg_r, _mr, _o1 = assemble_fem_native(
            domain, [s.real for s in spatial_raw], real_bd, dirichlet_raw, [], vec=vec or 1, quad_degree=quad_degree
        )
        _leg_i, _mi, _o2 = assemble_fem_native(
            domain, [s.imag for s in spatial_raw], imag_bd, dirichlet_raw, [], vec=vec or 1, quad_degree=quad_degree
        )
        from jax.experimental import sparse as _jsp

        from .utils.solver.fem_utils import bcoo_zero_rows as _bcoo_zero_rows

        M = M_raw  # keep the mass a BCOO; the marcher composes the real-equivalent block sparsely (no densify)
        n = int(M.shape[0])
        d_pairs = list(getattr(domain, "_fem_native_dirichlet_pairs", []) or [])
        d_dofs = jnp.asarray([p[0] for p in d_pairs], dtype=jnp.int32) if d_pairs else jnp.zeros((0,), jnp.int32)
        # a constrained dof carries no time derivative -> zero its mass row (BCOO-sparse, mirrors the steady path)
        M_bc = _bcoo_zero_rows(M, d_dofs) if hasattr(M, "indices") else M.at[d_dofs, :].set(0.0)
        pts = jnp.asarray(domain._fem_native_dof_points)
        s0 = (
            jnp.asarray(_ic_value_at_nodes(_bare(ic_residuals[0]), domain, pts, n, vec or 1))
            if ic_residuals
            else jnp.zeros((n,), jnp.complex128)
        )
        t0, t1, dt = _infer_time_window(domain)
        _common = dict(
            backend="transient",
            mode="implicit",
            time_order=1,
            spatial_kind="weak_form",
            t0=t0,
            t1=t1,
            dt=dt,
            eval_context={},
        )

        # ---- FUSE the Re/Im legs into ONE real 2n block, at ASSEMBLY time. This is the same move
        # ``_assemble_second_order_time`` makes for ``u_tt``: the real-equivalent block
        # ``[[A_r, -A_i], [A_i, A_r]]`` over the state ``y = [u_r; u_i]`` is an ordinary
        # :class:`SemidiscreteTimeBlock`, so the solver slots, the ``jno.solve`` time schemes and the
        # transient drivers all apply to a complex transient unchanged — there is no second marcher to
        # re-thread each of them into. Recombination ``u = y[:n] + i·y[n:]`` happens once, on the
        # finished trajectory, keyed off ``metadata["complex"]`` (after any periodic prolongation —
        # ``P`` is real and linear, so prolong-then-split equals split-then-prolong). ----
        def _leg_parts(leg):
            """``(A(args), c(args))`` for one real leg — the static matrices, or re-formed at runtime args."""
            if isinstance(leg, _FLS):  # parametric leg: operator/load re-form at args (the inverse)
                return (
                    lambda args, _L=leg: _to_bcoo(_L.evaluate(args)[0]),  # BCOO operator (not densified)
                    lambda args, _L=leg: jnp.asarray(_L.evaluate(args)[1]).reshape(-1),
                )
            _A, _c = _to_bcoo(leg[0]), jnp.asarray(leg[1]).reshape(-1)  # raw (A, b): static
            return (lambda args, _A=_A: _A), (lambda args, _c=_c: _c)

        A_r_fn, c_r_fn = _leg_parts(_leg_r)
        A_i_fn, c_i_fn = _leg_parts(_leg_i)
        rpe: dict = {}
        for _leg in (_leg_r, _leg_i):
            if isinstance(_leg, _FLS):
                rpe.update(getattr(_leg, "runtime_parameter_exprs", None) or {})

        # the imaginary mass M_i is 0 (a real density): an empty BCOO, so the block mass stays sparse
        _zero_Mi = _jsp.BCOO((jnp.zeros((0,), M.dtype), jnp.zeros((0, 2), jnp.int32)), shape=(n, n))
        # ``krylov="gmres"``: the real-equivalent block is genuinely NON-SYMMETRIC, and BiCGStab (the
        # stepper's default, right for the symmetric real blocks) can break down on it. The bespoke
        # marcher this fusion replaces chose GMRES for exactly that reason; carry the choice over rather
        # than silently regressing robustness on the indefinite / mass-dominated systems it was picked for.
        meta = {"complex": True, "krylov": "gmres"}
        y0 = jnp.concatenate([jnp.real(s0), jnp.imag(s0)])
        if rpe:  # parametric: the 2n operator/load are re-formed from the runtime args each step
            block = _FTB(
                M=_complex_block_bcoo(M_bc, _zero_Mi, n),
                operator_fn=lambda t, args: _complex_block_bcoo(A_r_fn(args), A_i_fn(args), n),
                forcing_vector_fn=lambda t, args: jnp.concatenate([c_r_fn(args), c_i_fn(args)]),
                runtime_parameter_exprs=rpe,
                state0=y0,
                metadata=meta,
                **_common,
            )
        else:  # non-parametric: one static 2n block, composed sparsely (never densified)
            block = _FTB(
                M=_complex_block_bcoo(M_bc, _zero_Mi, n),
                A=_complex_block_bcoo(A_r_fn(None), A_i_fn(None), n),
                affine_bias=jnp.concatenate([c_r_fn(None), c_i_fn(None)]),
                state0=y0,
                metadata=meta,
                **_common,
            )
        return _finalize(FEM(domain=domain, op=block, classification=classification, mode="transient"))

    # ---- native periodic transient (single field, scalar or vector; linear or nonlinear, incl.
    # runtime-parametric): assemble the full native transient block, build the prolongation P from the
    # native assembly mesh, then reduce the block (P^T M P, P^T·operator_fn·P, ...). The reduced block
    # carries P, so its trajectory prolongs back with u = P u_red. A vector field needs nothing extra:
    # the tie's node-pair weights expand componentwise, `kron(P_node, I_vec)`, exactly as on the steady
    # path and the coupled transient (whose per-field blocks are this same call with each field's vec).
    # Coupled multi-field falls through to the general assembly + `_finalize` block-wise reduction. ----
    if (
        not is_vpinn
        and periodic_ties
        and is_transient
        and not multifield
        and _native_lagrange_ok(domain, constraints, weak_bares, periodic_ties)
        and not _is_complex_form(domain, ir)
    ):
        from .utils.solver.fem_native import assemble_fem_native

        if couplings:
            # Refused on the coupled route too (`_finalize`); this branch returns without it, so the
            # coupling used to be dropped in silence (a `1e6 * u` coupling changed nothing).
            raise NotImplementedError(
                "jno.fem: periodic ties combined with a *transient* nonlocal Coupling are not yet supported "
                "-- the transient march runs on the tie's reduced unknowns, which the coupling's full-space "
                "residual cannot address. Drop the tie, or express the term locally in the weak form."
            )
        domain._fem_problem = None
        op, mode, offs = assemble_fem_native(
            domain, volume_terms, boundary_terms, dirichlet_raw, ic_residuals, vec=vec or 1, quad_degree=quad_degree
        )
        if mode != "transient":
            # fail loud rather than silently mis-reduce a steady/nonlinear op as a time block
            raise NotImplementedError(
                f"jno.fem: native periodic transient expected a transient block but assembled mode={mode!r}."
            )
        _tdp, _ttv = _prescribed_dofs(domain)
        periodic = _build_periodic_reduction(
            domain,
            periodic_ties,
            domain._fem_native_dof_points,
            domain._fem_native_assembly_cells,
            int(getattr(domain, "_fem_native_assembly_order", 1)),
            vec or 1,
            exclude_dofs=[int(d) for d, _g in _tdp] + _ttv,
        )
        reduced = _reduce_transient_block_periodic(op, _annotate_reduced_dirichlet(periodic, _tdp, _ttv))
        fem_obj = FEM(domain=domain, op=reduced, classification=classification, mode="transient", offsets=offs)
        # The time block is already reduced and carries P (transient solve() uses the block directly);
        # expose the reduction on the FEM too, mirroring the steady periodic path (P / n_red / n_full).
        fem_obj._periodic = periodic
        # This path returns without `_finalize`, so the gauge is attached here too -- a requested
        # zero-mean gauge must never be silently dropped on one route.
        if _mean_gauge_fields:
            fem_obj._constraints = _orig_constraints
            fem_obj._block_field_keys = list(getattr(domain, "_fem_native_field_keys", None) or ())
            fem_obj._trial_field_keys = _field_keys(_orig_constraints)
            fem_obj._mean_gauges = _build_mean_gauge_ops(fem_obj, _mean_gauge_fields)
        return fem_obj

    # ---- VPINN (network-trial) on a 2D Lagrange mesh: the only single-field path that reaches here.
    # It builds the native fem_context (init_fem_native) and test-projects the weak form. Every
    # standard single-field FEM problem has already returned natively above; anything else is rejected
    # explicitly below (fail loud -- never silently mis-assemble). ----
    if is_vpinn and any(_is_temporal_value_node(_bare(c)) for c in constraints):
        # A transient network trial BUILDS and EVALUATES today, and the number it produces is
        # meaningless. Measured on a heat form over `domain(time=(0, 0.1, 5))`:
        #   * the spatial quadrature carries 120 points while the temporal coordinate carries 5 --
        #     different lengths, so nothing aligns into a space-time residual;
        #   * the declared time grid does not reach it at all (5 steps and 17 steps give a
        #     bit-identical residual);
        #   * the initial condition is silently discarded (`u(initial) - 0` and `u(initial) - 7`
        #     give a bit-identical residual), so the problem the network trains on has no initial
        #     state and is not the one that was written.
        #
        # Refuse it. The lowering test-projects onto a SPATIAL FE basis; making this real needs a
        # decided treatment of time -- space-time test functions, or collocation on the declared grid
        # with the IC as its own loss term -- and that is a design choice, not an implementation gap.
        raise NotImplementedError(
            "jno.fem: a VPINN (network trial) is steady only -- this form carries the time coordinate. "
            "The lowering test-projects onto a spatial FE basis, so the time grid never enters the "
            "residual and an initial condition is discarded: it would train, on a problem that is not "
            "the one you wrote. Use an FE trial for a transient weak form (`u.t` with "
            "`d.unknown()`), or drive a time-dependent network as a collocation PINN through "
            "`jno.core`, where the residual and the initial condition are both explicit losses."
        )

    if is_vpinn and getattr(domain, "dimension", None) not in (1, 2, 3):
        # A 3-D VPINN falls past the branch below and dies further in on `Tag 'fem_gauss' is not in
        # the mesh pool` -- an internal tag name, for a scope limit the user cannot infer from it.
        # Say what is actually unsupported, at the point the decision is made.
        raise NotImplementedError(
            f"jno.fem: a VPINN (network trial) is supported on 1-D, 2-D and 3-D meshes; this domain "
            f"reports dimension {getattr(domain, 'dimension', None)!r}. Use an FEM trial "
            "(`d.unknown()` written against the same weak form), or a collocation PINN."
        )
    if is_vpinn and int(getattr(domain, "_batch_count", 1) or 1) > 1:
        # Built without complaint, it then died at evaluation on `Expected shape_vals_flat.ndim == 2`: the
        # FE tables are per-mesh, and the batch count is read off every context entry (see
        # `domain._effective_batch_count`), so the table was split row by row as if rows were samples.
        raise NotImplementedError(
            f"jno.fem: a VPINN (network trial) on a batched domain ({domain._batch_count} * domain) is not "
            "supported -- the test-projection tables are per mesh, not per sample. For an operator over a "
            "family of problems, train on the assembled FE residual instead (`fem.residual(U, args)` "
            "wrapped with `jno.fn` per sample; see tests/test_hybrid_nn_fem.py), or use one domain per sample."
        )
    if is_vpinn and periodic_ties:
        raise NotImplementedError(
            "jno.fem: a VPINN (network trial) does not compose with periodic ties -- the tie is imposed "
            "by an algebraic reduction of FE trial DOFs, and a network trial has none. Impose the "
            "periodicity in the network instead (a periodic input embedding), or use an FE trial."
        )
    if is_vpinn and getattr(domain, "dimension", None) in (1, 2, 3) and not periodic_ties:
        # A VPINN's essential condition is a DECLARATION, not an imposition: it says which test
        # functions vanish on the region, so their irreducible du/dn flux leaves the loss. The value
        # itself never reaches the residual -- measured, `u(bdry) - 0`, `- 0.5`, `- 7.0` and
        # `- sin(pi x)` all give a BIT-IDENTICAL residual. A non-zero one therefore reads as a
        # boundary condition and does nothing, which is the silent kind of wrong refused everywhere
        # else here. The network satisfies the condition through its ANSATZ; that is where a non-zero
        # value belongs.
        #
        # Checked on `dirichlet_raw`, whose last field is the ORIGINAL value node -- `dirichlet_values`
        # has already lowered a vector `(0.0, 0.0)` into a coordinate function, indistinguishable there
        # from a genuinely non-zero profile.
        def _is_zero_essential_node(node):
            if node is None:
                return True
            if isinstance(node, (int, float)) and not isinstance(node, bool):
                return float(node) == 0.0
            if isinstance(node, (tuple, list)):
                return all(_is_zero_essential_node(e) for e in node)
            if isinstance(node, dict):
                return all(_is_zero_essential_node(e) for e in node.values())
            val = getattr(node, "value", None)  # a Literal carries its array here
            if val is None:
                return False  # an expression: not known to be zero
            try:
                return bool(np.all(np.asarray(val) == 0))
            except Exception:
                return False

        for _rec in dirichlet_raw or ():
            _tag = _rec[1] if len(_rec) > 1 else "?"
            if not _is_zero_essential_node(_rec[-1] if len(_rec) > 4 else None):
                raise NotImplementedError(
                    f"jno.fem (VPINN): the essential value on region {_tag!r} is not zero, and a "
                    "network trial's essential condition only DECLARES which test functions vanish -- "
                    "the value never reaches the residual, so this would be silently ignored. Put it "
                    "in the ansatz, where the network satisfies it exactly: write the trial as "
                    "`g + ansatz * net(...)` with `ansatz` vanishing on that region, and keep the "
                    "declaration `u(region) - 0.0`."
                )

        bcs = [domain.dirichlet(tag, value) for tag, value in dirichlet_values.items()]
        if boundary_terms:
            bcs.append(neumann(list(boundary_terms.keys())))
        domain._fem_problem = None
        domain.init_fem_native(element_type=element_type, quad_degree=quad_degree, bcs=bcs, vec=vec or 1)

    # ---- VPINN: test-project the (now fem_gauss-tagged) weak form onto the FE test space ----
    # The network trial already sits inside the weak terms; assemble_weak_form returns a
    # GroupedAssembly whose .mse is the trainable test-projected residual (for jno.core).
    # The Dirichlet condition (u(boundary) - g) declares which test functions vanish on the
    # boundary -> its nodes are masked from the residual (else the exact solution's du/dn flux is
    # an irreducible loss term and training diverges from the solution).
    if is_vpinn:
        from .utils.solver.weak_form import assemble_weak_form

        if not volume_terms:
            raise ValueError("jno.fem VPINN: no volume weak term (expected the test-projected PDE residual).")
        # The weak-term coords were retagged to the quadrature tags (fem_gauss / gauss_<region>);
        # trigger those variables' sampling so the test-projected residual resolves them when it is
        # re-evaluated each training step (crux.solve), not only during this assembly pass.
        domain.variable("fem_gauss")
        for region in boundary_terms:
            domain.variable(f"gauss_{region}")
        # `_fem_impl` has already classified these correctly -- `boundary_terms` is keyed by region.
        # The lowering below re-derives that classification from the FLATTENED expression, and a term
        # whose coefficient carries no coordinate has nothing left to classify by: a bound test
        # function keeps its binding on the VIEW, not in the expression tree, so `-1.0 * v_right`
        # and `-1.0 * v_interior` are indistinguishable once flattened and both default to volume.
        #
        # A boundary flux silently integrated over the volume is a wrong answer that trains happily
        # (measured: 3.9e-01 against 6.8e-04 for the same problem written the other way), so it is
        # refused here, where the region IS still known, rather than mis-filed there. The fix is one
        # spelling away, and the deeper repair is to stop discarding this classification at all.
        for _region, _region_terms in boundary_terms.items():
            for _t in _region_terms:
                if not any(True for _ in _spatial_coord_vars(_bare(_t))):
                    raise NotImplementedError(
                        f"jno.fem (VPINN): the boundary term on region {_region!r} has a coefficient "
                        "carrying no coordinate, and the network-trial lowering cannot recover its "
                        "region from the flattened weak form -- it would be integrated over the "
                        "VOLUME instead of the face, silently. Write the coefficient against that "
                        f"region's coordinates, e.g. `xr, yr, _ = d.variable({_region!r}, split=True)` "
                        "then `(g + 0.0 * xr) * v_r`. An FEM trial needs no such spelling."
                    )
        weak = volume_terms[0]
        for t in volume_terms[1:]:
            weak = weak + t
        for region_terms in boundary_terms.values():
            for t in region_terms:
                weak = weak + t
        return assemble_weak_form(domain, weak)

    if ic_residuals and not is_transient:
        raise ValueError("jno.fem: an initial condition was given but the weak form has no time derivative.")

    # A single-field weak form that matched none of the native branches above. The native assembler
    # covers every standard single-field problem (2D/3D Lagrange, steady/transient, linear/nonlinear,
    # complex, periodic, runtime/field parameters), so reaching here means an unsupported *combination*.
    # Reject it explicitly with the specific reason -- never silently mis-assemble.
    from .utils.solver.weak_form import _is_obviously_nonlinear_in_unknown as _nlin

    _parametric = any(_crp(b) for b in weak_bares)
    _nonlinear = any(_nlin(domain, b) for b in weak_bares)
    if periodic_ties:
        # Every standard single-field tie has returned above: steady or transient (first or second order
        # in time), scalar or vector, linear or nonlinear, with constant or time-varying Dirichlet data,
        # real or complex. What reaches here is a combination no route assembles; say which.
        _tv_dir = any(_is_temporal_value_node(vnode) for *_rest, vnode in dirichlet_raw)
        raise NotImplementedError(
            "jno.fem: this single-field form with a periodic tie matched no assembly route. The form is "
            f"transient={bool(is_transient)}, complex={bool(_is_complex_form(domain, ir))}, "
            f"time-varying Dirichlet={_tv_dir}, vec={vec or 1}, nonlinear={_nonlinear}, "
            f"parametric={_parametric}, dimension={getattr(domain, 'dimension', None)}. A tie is supported "
            "on steady and transient single-field Lagrange forms, scalar or vector, linear or nonlinear, "
            "real or complex; a COMPLEX transient with a time-varying Dirichlet value is not wired (with or "
            "without a tie). Hold the Dirichlet value constant in time, or drop the tie."
        )
    raise NotImplementedError(
        "jno.fem: this single-field weak form is not handled by the native assembler. Please report the "
        "form (and its dimension / element / boundary conditions) so the case can be supported."
    )


def _assemble_multifield(
    domain,
    volume_terms,
    boundary_terms,
    dirichlet_raw,
    ic_residuals,
    classification,
    *,
    quad_degree,
    evolution=None,
    bounded=False,
):
    """Assemble a coupled (multi-field) steady weak form into a block ``FEM``.

    Builds the same IR as the single-field path, buckets Dirichlet per field
    (field ordering taken from ``ir.volume_expr``), and hands off to the native
    assembler, which groups the per-tag surface terms into per-field surface
    kernels and differentiates the coupled block matrix.

    ``evolution`` carries the ``state.evolves(...)`` updates for a load-path march. It is forwarded to
    the native assembler, which allocates each state's per-quadrature-point buffer and builds the
    readout — both indexed by cell, so the coupled case needs nothing extra here. The march is the
    *pseudo-time* path, so it is rejected below for a real (``u.t``) transient and for a complex form."""
    from .utils.solver.fem_utils import _infer_fields
    from .utils.solver.parametric_helpers import _contains_runtime_parameter
    from .utils.solver.weak_form import (
        LoweredChannelTerm,
        LoweredWeakForm,
        _apply_sign,
        _contains_temporal_derivative,
        _is_obviously_nonlinear_in_unknown,
        _split_additive_terms,
    )

    weak_bares = volume_terms + [e for exprs in boundary_terms.values() for e in exprs]
    is_transient = bool(ic_residuals) or any(_contains_temporal_derivative(b) for b in weak_bares)
    evolution = dict(evolution or {})

    domain._fem_quad_degree = quad_degree
    domain._variational_initialized = True

    # Same IR as the single-field path: one LoweredChannelTerm per additive sub-term.
    # Coupled surface (Neumann/Robin) terms are emitted on their boundary region_id;
    # the native assembler groups them per tag into per-field surface kernels.
    # (Coords were retagged to gauss_<region> by the classifier's _retag_coords_for_quadrature.)
    terms: List[Any] = []

    def _emit(bare: Any, support: str, region_id: str) -> None:
        for sign, sub in _split_additive_terms(domain, bare):
            terms.append(
                LoweredChannelTerm(
                    sign=sign,
                    support=support,
                    region_id=region_id,
                    channel="raw",
                    coeff=_apply_sign(domain, sign, sub),
                    variable_id=0,
                    value_shape=(),
                    original_expr=sub,
                )
            )

    for bare in volume_terms:
        _emit(bare, "volume", "volume")
    for tag, exprs in boundary_terms.items():
        for bare in exprs:
            _emit(bare, "boundary", tag)
    if not terms:
        raise ValueError("jno.fem: no weak-form (test-function) terms found to assemble.")
    ir = LoweredWeakForm(domain=domain, terms=terms)

    # Field ordering is taken from ir.volume_expr — the same source the native assembler
    # uses — so the Dirichlet field indices match the kernel's field order.
    fields, field_index = _infer_fields(ir.volume_expr)
    by_field: dict[int, dict[str, Any]] = {}
    for field_key, region, comp, value, value_node in dirichlet_raw:
        fidx = field_index.get(field_key)
        if fidx is None:
            continue
        region_values = by_field.setdefault(fidx, {})
        if comp is None:
            region_values[region] = value
        else:
            current = region_values.get(region)
            current = dict(current) if isinstance(current, dict) else {}
            _rank = len(tuple(fields[fidx].get("value_shape", ()) or ()))
            current[_COMPONENT_NAMES[comp] if _rank <= 1 and comp in _COMPONENT_NAMES else int(comp)] = value
            region_values[region] = current
    domain._fem_dirichlet_by_field = by_field

    # Native 2D Lagrange coverage gate (expressed over the inferred fields -- no `constraints` here):
    # 2D, all-Lagrange, non-complex, non-runtime-parametric. Periodic + coupled is rejected by
    # `_finalize` regardless, so it needs no separate guard here.
    # complex=True (re/im ComplexPair) lowers `weak.real` onto two coupled real fields; its terms can
    # weld both test functions in a product, which the native classifier distributes per test field,
    # so the coupled real form assembles directly here.
    _native_ok = (
        getattr(domain, "dimension", None) in (2, 3)
        and all(str(f.get("space", "Lagrange")) == "Lagrange" for f in fields)
        and not _is_complex_form(domain, ir)
        # A runtime parameter needs no gate here. Whichever branch the form takes, the assembler
        # re-evaluates at the runtime ``args``: the RESIDUAL path through a ``FemResidualOperator``,
        # and the LINEAR path through a ``FemLinearSystem`` whose ``operator_fn``/``rhs_fn`` close
        # over ``_assemble_at(args)`` (fem_native). Both are built from the same residual/jacobian
        # closures and are entirely field-agnostic, so the coupled case was never the obstacle --
        # this gate was. It excluded a parametric coupled LINEAR form on the stated grounds that the
        # coupled linear assembly had no parametric route; it has one, and had one.
    )

    # Coupled transient (multi-field + time): block M + block spatial operator A. Native handles
    # constant (incl. non-homogeneous) Dirichlet + a time-dependent source, and a time-varying Dirichlet
    # g(x,t) on a linear block (row replacement + the per-step Dirichlet lift in the forcing) and on a
    # nonlinear one (the same row replacement in the residual, its held value read at the step's time).
    if is_transient:
        if evolution:
            # Same rejection the single-field path makes once its IR reveals the transient — restated here
            # because a coupled form reaches this assembler FIRST, so it never gets there. The load path is
            # the *pseudo-time* march over `domain(tau=...)`, not a `u.t` transient.
            raise NotImplementedError(
                "jno.fem: `state.evolves(...)` cannot combine with a real time derivative (`u.t`) on a "
                "coupled (multi-field) form — the load path is the *pseudo-time* march over "
                "`domain(tau=...)`, not a `u.t` transient. Drop `u.t`, or drive time through the `tau` grid."
            )
        # The native coupled-transient assembler threads runtime SCALAR parameters through ``args``
        # (``fem_native._runtime_vals`` packs each parameter per cell, re-evaluated every step), so a
        # *parametric* coupled transient -- e.g. trainable rate constants recovered through the
        # differentiable solve in an inverse problem -- assembles natively too. It needs the same
        # 2D/3D-Lagrange-real gate as the non-parametric case, just WITHOUT the runtime-parameter
        # exclusion baked into ``_native_ok``. A nodal FIELD parameter ``k(x)`` interpolates on its own P1
        # space whatever field's terms mention it.
        _native_transient_ok = (
            getattr(domain, "dimension", None) in (2, 3)
            and all(str(f.get("space", "Lagrange")) == "Lagrange" for f in fields)
            and not _is_complex_form(domain, ir)
        )
        if _native_transient_ok:
            from .utils.solver.fem_native import assemble_fem_native

            domain._fem_problem = None
            op, mode, offs = assemble_fem_native(
                domain, volume_terms, boundary_terms, dirichlet_raw, ic_residuals, vec=1, quad_degree=quad_degree
            )
            return FEM(domain=domain, op=op, classification=classification, mode=mode, offsets=offs)
        # Coupled transient that the native block does not cover (a complex coefficient, a non-Lagrange
        # field, or a mesh that is not 2-D/3-D) -- reject explicitly rather than mis-assemble.
        raise NotImplementedError(
            "jno.fem: this coupled (multi-field) transient is not supported natively. The native coupled "
            "transient covers REAL, 2-D/3-D, Lagrange fields -- constant / time-dependent / runtime-parametric "
            "coefficients (incl. nonlinear), with constant or time-varying g(x, t) Dirichlet data "
            f"(got dimension={getattr(domain, 'dimension', None)}, "
            f"spaces={sorted({str(f.get('space', 'Lagrange')) for f in fields})}, "
            f"complex={_is_complex_form(domain, ir)})."
        )

    # A runtime parameter in an ESSENTIAL VALUE on a coupled form. The native Dirichlet path looks the
    # parameter's nodal array up with the CONSTRAINED field's node ids. In a single-field problem those
    # index the same space, so it is correct there; in a coupled one the design field (say P1) and the
    # constrained field (say P2 velocity) do not share a numbering, so the lookup either raises an
    # IndexError from inside assembly or -- when the two node counts happen to coincide -- silently
    # reads the wrong nodes and imposes a plausible wrong boundary value. Refuse by name instead.
    if len(fields) > 1 and any(_contains_runtime_parameter(vnode) for *_rest, vnode in dirichlet_raw if vnode is not None):
        raise NotImplementedError(
            "jno.fem: a runtime/trainable parameter in an ESSENTIAL VALUE is not supported on a coupled "
            "(multi-field) form -- the boundary lookup indexes the parameter's nodal array with the "
            "constrained field's node ids, and the two fields do not share a numbering, so the imposed "
            "value would be read from the wrong nodes. A parameter in the OPERATOR or the LOAD of a "
            "coupled form is supported; recover a boundary parameter on a single-field form instead."
        )

    if _native_ok:
        from .utils.solver.fem_native import assemble_fem_native

        domain._fem_problem = None  # the native assembler owns this domain's FE state
        op, mode, offs = assemble_fem_native(
            domain,
            volume_terms,
            boundary_terms,
            dirichlet_raw,
            ic_residuals,
            vec=1,
            quad_degree=quad_degree,
            evolution=evolution,
            bounded=bounded,
        )
        return FEM(domain=domain, op=op, classification=classification, mode=mode, offsets=offs)

    # ---- complex coupled steady: the same Re/Im coefficient split every other complex path makes,
    # through the SAME coupled assembler (the basis is real, so ``Re(c·T) = Re(c)·T`` per term). Two
    # real coupled systems with one shared field layout; ``_finalize`` fuses them into the real 2n
    # block over ``[Re_all; Im_all]`` and the shared Dirichlet row set imposes ``Re u = g, Im u = 0``
    # through the ± block structure — coupled Helmholtz systems in their natural spelling. ----
    _cx_coupled = _is_complex_form(domain, ir)
    _par_coupled = any(_contains_runtime_parameter(b) for b in weak_bares)
    if evolution and _cx_coupled:
        raise NotImplementedError(
            "jno.fem: `state.evolves(...)` cannot combine with a complex coupled form — complex forms "
            "assemble as two linear real-equivalent blocks, and the constitutive update is real."
        )
    if _cx_coupled and not _par_coupled:
        if any(_is_obviously_nonlinear_in_unknown(domain, b) for b in weak_bares):
            raise NotImplementedError(
                "jno.fem: a complex NONLINEAR coupled form is not wired — complex forms assemble as "
                "linear real-equivalent blocks. (Raises rather than dropping the imaginary part.)"
            )
        from .utils.solver.fem_native import assemble_fem_native

        real_bd = {tag: [e.real for e in exprs] for tag, exprs in boundary_terms.items()}
        imag_bd = {tag: [e.imag for e in exprs] for tag, exprs in boundary_terms.items()}
        domain._fem_problem = None
        op_r, _mr, offs = assemble_fem_native(
            domain, [b.real for b in volume_terms], real_bd, dirichlet_raw, [], vec=1, quad_degree=quad_degree
        )
        op_i, _mi, _oi = assemble_fem_native(
            domain, [b.imag for b in volume_terms], imag_bd, dirichlet_raw, [], vec=1, quad_degree=quad_degree
        )
        return FEM(domain=domain, op=(op_r, op_i), classification=classification, mode="complex", offsets=offs)

    # A coupled steady form the native assembler cannot take. It covers linear and nonlinear real forms
    # (incl. complex=True), the linear complex split above, forms carrying step history, and -- since
    # the gate above stopped excluding them -- parametric forms on either the residual or the
    # parametric-linear route. Reject the rest explicitly rather than mis-assemble.
    #
    # The reason is read off `_native_ok`'s own conditions rather than asserted. The previous message
    # blamed a missing parametric route on the coupled linear assembly; that route existed the whole
    # time, so the message sent people to work around a limitation they did not have.
    _why = []
    if getattr(domain, "dimension", None) not in (2, 3):
        _why.append(f"the domain is {getattr(domain, 'dimension', None)}-D (native covers 2-D and 3-D)")
    _spaces = sorted({str(f.get("space", "Lagrange")) for f in fields} - {"Lagrange"})
    if _spaces:
        _why.append(f"a coupled form on non-Lagrange space(s): {', '.join(_spaces)}")
    if _is_complex_form(domain, ir):
        _why.append("a complex form that the real-equivalent split above did not take")
    raise NotImplementedError(
        "jno.fem: this coupled (multi-field) steady form is not supported natively -- "
        + ("; ".join(_why) if _why else "the native assembler declined it")
        + ". Recover the parameter on a single-field reduced form, on a coupled NONLINEAR form or a "
        "load-path march (`domain(tau=...)` + `.i(k)`), or through a coupled first-order transient."
    )


def _sum_forcings(f1, f2):
    """Sum two optional forcing callables ``f(t, args) -> vector`` (None acts as 0)."""
    if f1 is None:
        return f2
    if f2 is None:
        return f1

    def summed(t, args=None):
        return jnp.asarray(f1(t, args)).reshape(-1) + jnp.asarray(f2(t, args)).reshape(-1)

    return summed


def _ic_trial_side(bare: Any) -> Any:
    """The trial-carrying side of an IC residual ``<trial-expr>(initial) - g`` (or ``None``)."""
    if getattr(bare, "op", None) == "-" and hasattr(bare, "left") and hasattr(bare, "right"):
        left, right = bare.left, bare.right
        if _contains(left, TrialFunction) and not _contains(right, TrialFunction):
            return left
        if _contains(right, TrialFunction) and not _contains(left, TrialFunction):
            return right
    return None


def _ic_component(bare: Any) -> Any:
    """Which component an IC residual addresses: ``i`` for ``u(initial)[i] - g``, ``None`` for all.

    A vector field written with one IC *per component* produces several residuals, each of which
    :func:`_ic_value_at_nodes` renders as a full-length vector that is zero outside its own stripe.
    Combining them by plain assignment would let the last one blank the others, so a caller that
    accumulates several ICs needs to know which stripe each owns."""
    trial_side = _ic_trial_side(bare)
    return None if trial_side is None else _component_index_of(trial_side)


def _weak_summands(node: Any, sign: float = 1.0) -> List[Tuple[float, Any]]:
    """``[(sign, summand)]`` of a term's top-level ``+``/``-`` tree. Products are NOT distributed."""
    from .trace import BinaryOp

    op = getattr(node, "op", None)
    if isinstance(node, BinaryOp) and op in ("+", "-"):
        return _weak_summands(node.left, sign) + _weak_summands(node.right, sign if op == "+" else -sign)
    return [(sign, node)]


def _clean_weak_summands(bare: Any, support: str = "volume") -> Any:
    """A weak term with its structural-zero summands dropped, refusing a summand that has no test function.

    Every additive piece of a weak form pairs with a test function. A piece without one has no equation to
    go into, and the assemblers met it four different ways: 1-D integrated it into a SILENTLY wrong answer
    (``2 + u' v'`` moved the solution by 0.48), a 1-D transient and the 2-D transient failed with an
    unrelated TypeError, the non-nodal path refused even the harmless ``0`` that builtin ``sum()`` seeds,
    and only the native steady path said what was wrong. Decided here, once, for every assembler: a
    concrete real literal zero (``_is_structural_zero``) is dropped; anything else without a test is refused.
    Returns ``None`` when every summand is a structural zero."""
    from .trace import BinaryOp, Literal
    from .utils.solver.fem_utils import _is_structural_zero

    parts = _weak_summands(bare)
    # A zero that marks the form stays. A complex zero (`0j * u * v`) marks it complex: dropping it would
    # assemble the real problem, with a complex essential value then cast to float. A zero reading step
    # history (`0 * s.i(-1) * v`) marks a load-path march: dropping it would turn the march into one solve.
    from .trace import HistoryRef

    def _marks_the_form(t):
        return any(_node_has_complex_literal(n) or isinstance(n, HistoryRef) for n in _walk(t))

    kept = [(sg, t) for sg, t in parts if not (_is_structural_zero(t) and not _marks_the_form(t))]
    for _sg, t in kept:
        if not _contains(t, TestFunction):
            raise ValueError(
                f"jno.fem: a {support} weak-form summand carries no test field, so it belongs to no "
                f"equation -- {t!r}. Every additive piece of a weak form pairs with a test function: a "
                "source term is `- f * v`, not `- f`."
            )
    if len(kept) == len(parts):
        return bare
    if not kept:
        return None
    out = None
    for sg, t in kept:
        if out is None:
            out = t if sg > 0 else BinaryOp("*", Literal(-1.0), t)
        else:
            out = BinaryOp("+" if sg > 0 else "-", out, t)
    return out


def _initialized_parameter_values(node: Any) -> dict:
    """``{name: value}`` for every parameter in ``node`` whose ``.initialize(...)`` has not been applied yet.

    The initializer is LAZY -- the training loop applies it when it sets the models up -- so a value read at
    build time is still the zeros the parameter is born with. An initial state baked at build (a nodal data
    field handed in as ``u(initial) - g``) then started the march from 0, with nothing to flag it."""
    from .geometry.parametric import initial_value

    out = {}
    for nd in _walk(node):
        m = getattr(nd, "model", None)
        if type(nd).__name__ != "ModelCall" or not getattr(m, "_is_parameter", False):
            continue
        name = getattr(m, "_parameter_name", None)
        val = initial_value(nd)
        if (
            val is None
            and getattr(m, "_weight_tree", None) is not None
            and not hasattr(m._weight_tree, "__fspath__")
            and not isinstance(m._weight_tree, str)
        ):
            val = jnp.asarray(m._weight_tree)
        if name is not None and val is not None:
            out[name] = jnp.reshape(jnp.asarray(val), jnp.shape(m.module.value))
    return out


def _ic_trainable_names(ic_residuals: List[Any]) -> List[str]:
    """Names of the trainable parameters and networks an initial condition's value reads.

    An optimizer-less nodal DATA field (a known initial state handed in as a field) is not a trainable."""
    from .utils.solver.parametric_helpers import _collect_neural_coefficient_exprs, _collect_runtime_parameter_exprs

    names: List[str] = []
    for ic in ic_residuals:
        trial_side = _ic_trial_side(ic)
        if trial_side is None:
            continue
        value = ic.right if trial_side is ic.left else ic.left
        for pn, pd in _collect_runtime_parameter_exprs(value, {}).items():
            pm = getattr(pd, "model", None)
            if (
                getattr(pm, "_opt_fn", None) is None
                and np.asarray(getattr(getattr(pm, "module", None), "value", 0.0)).size > 1
            ):
                continue
            names.append(pn)
        names.extend(_collect_neural_coefficient_exprs(_bare(value)))
    return names


def _refuse_frozen_ic_trainables(fem_obj: Any, ic_residuals: List[Any]) -> None:
    """A trainable in an initial condition that the built operator does not take as a runtime argument
    would be read once, at its stored value: a silently frozen trainable (and one ``jno.core`` never sees).
    The paths that re-form the initial state from the runtime arguments publish its name; refuse the rest."""
    if not ic_residuals:
        return
    names = _ic_trainable_names(ic_residuals)
    if not names:
        return
    taken = set(getattr(getattr(fem_obj, "_op", None), "runtime_parameter_exprs", None) or {})
    missing = sorted(set(names) - taken)
    if missing:
        raise NotImplementedError(
            f"jno.fem: the initial condition reads the trainable(s) {missing}, but this form's assembly path "
            "fixes the initial state at build time, so they would never train. A trainable initial condition "
            "is wired on a first-order-in-time (u_t) transient on 2-D/3-D Lagrange fields, single or coupled. "
            "Not on: 1-D line domains, the non-nodal families (Hermite, Argyris, Morley, Nedelec, RT), "
            "second-order-in-time (u_tt) forms, complex transients. There, put the trainable in a source "
            "term or a Dirichlet value, or give the initial condition as a fixed value."
        )


def _ic_value_at_nodes(bare: Any, domain: Any, pts: Any, n: int, vec: int = 1) -> Any:
    """Nodal value vector (``n`` dofs, node-major interleaved for ``vec>1``) from an IC residual
    ``<trial-expr>(initial) - g``.

    Tolerant of a temporal-derivative trial side, so it reads both the displacement IC
    (``u(initial) - u0``) and the velocity IC (``u.t(initial) - v0``) — the latter's trial side is
    ``Jacobian(u, [t])``, which :func:`_essential_spec` rejects. ``g`` is
    evaluated at the **assembly** nodes ``pts`` (P2 carries edge nodes, so they differ from the
    linear mesh); a vector ``g`` may be a constant per-component tuple (broadcast to every node), a
    full ``(n_nodes·vec,)`` field, or a single scalar (broadcast to all components)."""
    trial_side = _ic_trial_side(bare)
    value_node = None
    if trial_side is not None:
        value_node = bare.right if trial_side is bare.left else bare.left
    if value_node is None:
        return jnp.zeros((n,))
    _trainables = _ic_trainable_names([bare])
    if _trainables:
        # A trainable IC (a network, or a ``jno.np.parameter`` anywhere in the value) threads only where the
        # initial state is re-formed from the runtime args (``state0_fn``). This routine bakes the IC at
        # assembly (1-D, complex-transient, second-order-in-time), so it would silently NOT train -- reject it.
        raise NotImplementedError(
            f"jno.fem: the initial condition reads the trainable(s) {sorted(_trainables)}, and this form's "
            "path (a 1-D line, a complex transient or a second-order-in-time u_tt form) fixes the initial state "
            "at build time, so they would never train. A trainable initial condition is wired on a real "
            "first-order (u_t) transient on 2-D/3-D Lagrange fields. Here, put the trainable in a source term "
            "or a Dirichlet value, or give the initial condition as a fixed value."
        )
    comp = _component_index_of(trial_side)  # one component (u(...)[i] - g) vs all (u(...) - g)
    n_nodes = int(jnp.asarray(pts).shape[0])
    const = _constant_of(value_node)
    if const is not None:
        if comp is None:
            return jnp.full((n,), float(const))  # scalar broadcast to every dof
        return jnp.zeros((n,)).at[comp::vec].set(float(const))  # one component only
    from .utils.solver.time_route import _infer_time_window

    # an initial condition sits at the start time: a value written with the time variable reads it there
    vals = jnp.asarray(
        _eval_value_node_at(
            value_node,
            jnp.asarray(pts),
            params=_initialized_parameter_values(value_node) or None,
            t=_infer_time_window(domain)[0],
        )
    ).reshape(-1)
    if comp is not None:  # one component: vals is a scalar field (or constant) over the nodes
        per = jnp.broadcast_to(vals, (n_nodes,)) if vals.shape[0] != n_nodes else vals
        return jnp.zeros((n,)).at[comp::vec].set(per)
    if vals.shape[0] == n:  # full (n_nodes·vec,) interleaved field
        return vals
    if vec > 1 and vals.shape[0] == vec:  # constant per-component vector -> broadcast to every node
        return jnp.tile(vals, n_nodes)
    if vec > 1 and vals.shape[0] == n_nodes:  # one scalar field shared by every component
        return jnp.repeat(vals, vec)
    if vals.shape[0] == 1:  # single scalar -> every dof
        return jnp.full((n,), vals[0])
    if vals.shape[0] == n_nodes:  # scalar problem, scalar field
        return vals
    raise NotImplementedError(
        f"jno.fem: could not place an initial condition of size {vals.shape[0]} into {n} dofs "
        f"(vec={vec}); write it as a constant, a per-component value, or a full nodal field."
    )


_SECOND_ORDER_FLOAT32_WARNED = False


def _warn_second_order_float32() -> None:
    """Warn once if a second-order-in-time solve is assembled without ``jax_enable_x64``.

    jNO does not own data precision (see :mod:`jno.utils.dtypes`), so we never force float64. But a
    wave / elastodynamics mass–stiffness pair has *soft* modes — a slender cantilever's fundamental
    bending frequency, say, whose modal stiffness is orders of magnitude below ``‖K‖`` — and float32
    assembly round-off (~1e-7 relative) can shift such a frequency by several percent. The
    trapezoidal rule still conserves energy on the (slightly wrong) block, so the error is *silent*:
    the vibration rings at the wrong speed while every conservation check passes. Enabling x64 makes
    it exact. We warn rather than raise, once per process, to keep the choice with the user.
    """
    global _SECOND_ORDER_FLOAT32_WARNED
    if _SECOND_ORDER_FLOAT32_WARNED or jax.config.jax_enable_x64:
        return
    _SECOND_ORDER_FLOAT32_WARNED = True
    warnings.warn(
        "jno.fem: assembling a second-order-in-time (u_tt) problem with jax_enable_x64 disabled "
        "(float32). Soft-mode frequencies (e.g. slender-beam bending) can be several percent wrong "
        "while energy is still conserved — a silent error. Enable "
        'jax.config.update("jax_enable_x64", True) for accurate wave / elastodynamics frequencies.',
        stacklevel=2,
    )


def _assemble_second_order_time(
    domain,
    volume_terms,
    boundary_terms,
    dirichlet_values,
    dirichlet_raw,
    ic_residuals,
    classification,
    *,
    order,
    vec,
    quad_degree,
    multifield=False,
):
    r"""Reduce a linear second-order-in-time weak form to a first-order augmented block.

    Assembled once, on the reference mesh: a moving mesh (coordinate parameters) is refused below.

    A second-order semidiscrete system :math:`M_2 \ddot u + C \dot u + K u = F` is rewritten with
    the velocity :math:`v = \dot u` as the first-order block
    :math:`M_\text{aug}\,\dot y + A_\text{aug}\,y = c_\text{aug}` in :math:`y = [u; v]`::

        [M2  0 ] [u']   [ 0   -M2] [u]   [0]
        [0   M2] [v'] + [ K    C ] [v] = [F]

    i.e. :math:`M_2\dot u = M_2 v` (the definition :math:`v=\dot u`) and
    :math:`M_2\dot v + Cv + Ku = F` (the PDE). The block integrates with the **trapezoidal rule**
    (the :math:`\theta=\tfrac12` default, equivalent to Newmark average-acceleration), which
    conserves energy for an undamped wave where backward Euler would spuriously damp it
    (Newmark 1959, "A Method of Computation for Structural Dynamics", §average-acceleration). It is a
    standard :class:`SemidiscreteTimeBlock`, so the differentiable :meth:`FEM.solve` and the flat ``fem.M`` /
    ``fem.state0`` accessors are unchanged; the state is ``y=[u; v]`` (size ``2N``), split via
    ``fem.offsets`` (``[0, N, 2N]``) — displacement ``y[:N]``, velocity ``y[N:]``.

    **Runtime / trainable parameters** (the differentiable inverse through ``u_tt`` — full-waveform
    inversion, elastography, source recovery) are supported: when a coefficient is a
    :func:`jno.np.parameter`, a trainable scalar, or a ``jno.nn.wrap`` field, each block ``M₂/C/K`` is
    assembled as a callable ``op(args)`` and the augmented ``M_aug``/``A_aug``/forcing are re-formed
    per step through ``operator_fn``/``mass_fn``/``forcing_vector_fn``; the θ=½ stepper differentiates
    through its own scan, so the gradient reaches the parameter with no stepper change. ``M₂`` feeds
    both ``M_aug`` and the ``−M₂`` coupling of ``A_aug``, so a parametric *mass* wires ``mass_fn`` as
    well as ``operator_fn``. The constant Dirichlet ``g`` rides ``affine_bias`` and the (possibly
    parametric) load ``F`` rides the forcing.

    Scope: single field — **scalar or vector** (vector = elastodynamics, ``value_shape=(2,)`` /
    ``(3,)``) — or, with ``multifield=True``, a **coupled system where every field carries**
    ``u_tt`` (coupled membranes / waves; the couplings sit in the off-diagonal blocks of the same
    coupled ``M₂``/``C``/``K``, so the augmented formula is unchanged). Nodal Lagrange, 2D/3D. Two
    initial conditions per field: displacement ``u(initial) - u0`` and (optional) velocity
    ``u.t(initial) - v0`` (default zero). Damping ``u_t`` terms, a nonlinear spatial operator
    (Newton on the augmented residual) and driven boundaries ``g(x,t)`` all apply to the coupled
    case through the same three branches below. Rejected fail-loud rather than silently
    mis-assembled: a *trainable Dirichlet value*; a coupled field with **no** ``u_tt`` term (its
    velocity rows would be silently singular — write a purely first-order field as an explicit
    first-order system); runtime parameters on a *coupled* form (the parametric coupled steady
    assembly underneath does not exist yet).
    """
    if getattr(domain, "_trainable_coords", None):
        raise NotImplementedError(
            "jno.fem: a second-order-in-time form (`u.tt`) is assembled once, on the reference mesh, so "
            "coordinate parameters (`x.trainable()`, a parametric shape) would not move it -- it would solve "
            "the old shape whatever the design. Not supported yet; a first-order (`u.t`) or steady form is."
        )
    from .utils.solver.backend_blocks import SemidiscreteTimeBlock
    from .utils.solver.fem_native import assemble_fem_native
    from .utils.solver.fem_utils import bcoo_set_dirichlet_rows, bcoo_zero_rows
    from .utils.solver.parametric_helpers import _contains_runtime_parameter
    from .utils.solver.solver_helper import max_temporal_derivative_order as _mto
    from .utils.solver.time_route import _infer_time_window, _strip_temporal_trial_derivative
    from .utils.solver.weak_form import (
        _apply_sign,
        _is_obviously_nonlinear_in_unknown,
        _split_additive_terms,
    )

    vec = int(vec)

    # ---- fail-loud guards (a mis-assembled second-order solve is a silently wrong result) ----
    weak_bares = list(volume_terms) + [e for exprs in boundary_terms.values() for e in exprs]
    # A NONLINEAR spatial operator (sine-Gordon, cubic Klein–Gordon, large-deformation elastodynamics)
    # is supported via Newton on the augmented residual (below); only the mass/damping stay linear.
    is_nonlinear = any(_is_obviously_nonlinear_in_unknown(domain, b) for b in weak_bares)
    # Time-varying Dirichlet g(x,t) IS supported (driven boundaries: prescribed oscillation, seismic
    # input, a transducer feed): the displacement rows carry u[d]=g(x_d,t) and the velocity rows carry
    # the compatible v[d]=ġ(x_d,t), both written into the forcing per step (below).
    # Runtime/trainable parameters ARE supported (the differentiable inverse through `u_tt`): the
    # augmented block is re-formed from the runtime args each step (below). Only a parametric Dirichlet
    # *value* is rejected — the held boundary value is a constant snapshot, so a trainable g would
    # silently freeze at its initial value.
    has_param = any(_contains_runtime_parameter(b) for b in weak_bares)
    if has_param and any(_contains_runtime_parameter(vnode) for *_rest, vnode in dirichlet_raw):
        raise NotImplementedError(
            "jno.fem: a runtime/trainable Dirichlet value on a second-order-in-time problem is not "
            "supported (the held boundary value is a constant); keep the Dirichlet value fixed and "
            "recover the parameter through the operator or load instead."
        )
    if multifield and has_param:
        # The parametric branch re-forms M₂/C/K per step through the STEADY assembly of each group.
        # That assembly IS parametric now — a coupled linear form takes the FemLinearSystem route — but
        # the u_tt block does not thread the runtime args through its per-step re-forming, so the
        # parameter would freeze at its initial value without saying so. Refuse until that is wired.
        raise NotImplementedError(
            "jno.fem: runtime/trainable parameters on a COUPLED second-order-in-time form are not "
            "supported yet — the u_tt block re-forms M₂/C/K per step without threading the runtime "
            "args, so the parameter would silently freeze at its initial value. A single-field "
            "parametric u_tt works, and a coupled FIRST-order parametric transient works (write each "
            "second-order field with an explicit velocity field)."
        )

    # Wave / elastodynamics frequencies of soft modes are not resolvable in float32 (silent error).
    _warn_second_order_float32()

    # ---- quadrature setup (the native assembler owns the FE state; no problem object) ----
    from .utils.solver.fem_utils import quad_floor

    quad_degree = quad_floor(
        quad_degree, 2 * order, f"a P{order} mass term"
    )  # factory uses 2*degree+1; bump to the field's order

    # ---- split each volume term by its temporal order: 2 -> mass M2, 1 -> damping C, 0 -> stiffness/load ----
    def _strip(coeff, times):
        for _ in range(times):
            coeff = _strip_temporal_trial_derivative(coeff)
        return coeff

    mass2_raw, damp_raw, stiff_raw = [], [], []
    for bare in volume_terms:
        for sign, sub in _split_additive_terms(domain, bare):
            coeff = _apply_sign(domain, sign, sub)
            o = _mto(sub)
            if o >= 2:
                mass2_raw.append(_strip(coeff, 2))  # u_tt * phi -> mass bilinear (u, phi)
            elif o == 1:
                damp_raw.append(_strip(coeff, 1))  # u_t * phi -> damping bilinear (u, phi)
            else:
                stiff_raw.append(coeff)  # spatial operator + load

    if not mass2_raw:
        raise ValueError("jno.fem: second-order route found no `u_tt * phi` mass term.")

    # `inertia.redistribute(tag)`: the marked inertia terms' mass is replaced in the EQUATION OF MOTION
    # (the velocity block) by one with no inertia on the contact-normal DOFs. The kinematic row
    # `M2 (u' - v) = 0` keeps the full mass: with the redistributed one its contact-normal rows would vanish
    # and leave those velocities undetermined.
    from .utils.solver.mass_redistribution import redistribution_tags as _rtags

    for _t in damp_raw + stiff_raw:
        if _rtags(_t):
            raise ValueError(
                f".redistribute({_rtags(_t)[0]!r}) is on a term that is not an inertia term; put it on "
                "`rho * inner(u.tt, v)` alone, not on a sum that also holds damping or stiffness."
            )
    _red_terms: dict = {}
    for _t in mass2_raw:
        _tags = sorted(set(_rtags(_t)))
        if len(_tags) > 1:
            raise ValueError(f"an inertia term carries several `.redistribute` tags {_tags}; use one per term.")
        if _tags:
            _red_terms.setdefault(_tags[0], []).append(_t)

    # Raw (no-Dirichlet) physics blocks assembled natively; Dirichlet is applied explicitly to the 2N
    # augmented system below (row replacement, columns kept). Each group is returned as a pair of
    # callables ``op(args)`` / ``rhs(args)``: a parameter-free group's callable just returns its
    # constant matrix, while a runtime-parametric group (a wave speed, a density, a ``k(x)``/nn field)
    # re-assembles at the runtime args each call, kept differentiable in args so the gradient reaches
    # the parameter through every step of the augmented march. ``A0``/``b0`` are the static
    # placeholders (parameters at 0 / stored weights) used for the ``.M``/``.A`` accessors and sizing.
    _vec_asm = 1 if multifield else vec  # coupled fields carry their own per-field vec

    from .utils.solver.fem_utils import _MATRIX_FREE

    # `jno.fem(matrix_free=True)` covers the linear, parameter-free u_tt form: the M2 / C / K groups come back as
    # unstored operators and the augmented block below is applied, never stored. A nonlinear or parametric form
    # assembles as before (``jno.fem`` restores the flag when it returns).
    _mf = bool(_MATRIX_FREE[0]) and not is_nonlinear and not has_param
    if _red_terms and _mf:
        # `matrix_free=True` covers LINEAR u.tt forms only, and the contact law that redistribution exists for makes a
        # form nonlinear (such a form is assembled, and redistributed, whatever the flag says).
        raise NotImplementedError(
            "inertia.redistribute(...) on a linear `jno.fem(matrix_free=True)` u.tt form is not wired: the "
            "redistributed mass is built from the assembled one. Leave matrix_free out; a form with a contact law "
            "is nonlinear and is assembled either way."
        )
    _MATRIX_FREE[0] = _mf

    def _native_group(terms, bterms):
        op, _mode, _offs = assemble_fem_native(domain, terms, bterms, [], [], vec=_vec_asm, quad_degree=quad_degree)
        if isinstance(op, tuple) and getattr(op[0], "matrix_free", False):  # an unstored operator
            return {"A0": op[0], "b0": jnp.asarray(op[1]).reshape(-1), "rpe": {}, "is_param": False, "offs": list(_offs)}
        if isinstance(op, tuple):  # static (A, b): a parameter-free group
            A0, b0 = _to_bcoo(op[0]), jnp.asarray(op[1]).reshape(-1)  # BCOO — the 2N block is composed sparsely
            return {
                "op": (lambda a=None, _A=A0: _A),
                "rhs": (lambda a=None, _b=b0: _b),
                "A0": A0,
                "b0": b0,
                "rpe": {},
                "is_param": False,
                "offs": list(_offs),
            }
        # parametric FemLinearSystem: operator_fn(args)/rhs_fn(args) re-assemble at the runtime args.
        return {
            "op": (lambda a=None, _o=op: _to_bcoo(_o.operator_fn(a))),
            "rhs": (lambda a=None, _o=op: jnp.asarray(_o.rhs_fn(a)).reshape(-1)),
            "A0": _to_bcoo(op.A),
            "b0": jnp.asarray(op.b).reshape(-1),
            "rpe": dict(getattr(op, "runtime_parameter_exprs", {}) or {}),
            "is_param": True,
            "offs": list(_offs),
        }

    if multifield:
        # Every coupled field must carry a u_tt mass term. The assembler sizes the system by the
        # domain's registered fields, so a field with NO mass term would get a ZERO M₂ block: its
        # velocity rows (0·v̇ = 0·v) are silently singular — the layouts would even match. Check by
        # field key BEFORE assembling.
        _mass_keys = {_field_key_of(t) for t in mass2_raw}
        _all_keys = _field_keys(  # trial fields referenced anywhere in the weak form
            [b for b in volume_terms] + [e for exprs in boundary_terms.values() for e in exprs]
        )
        _missing = [k for k in _all_keys if k not in _mass_keys]
        if _missing:
            raise NotImplementedError(
                "jno.fem: a coupled second-order-in-time form needs EVERY field to carry a u_tt mass "
                f"term; field(s) {sorted(map(str, _missing))} have none. A damping u_t term on a "
                "second-order field is fine, but a purely first-order (or algebraic) field has no "
                "velocity block — write the coupled problem as a first-order system with an explicit "
                "velocity field per second-order field."
            )

    gm = _native_group(mass2_raw, {})  # u_tt -> M2 (mass; block-diagonal + couplings for multifield)
    n = int(gm["A0"].shape[0])
    dtype = gm["A0"].dtype

    def _group_at(grp, args):  # a group's matrix at the runtime args (its static one when parameter-free)
        return grp["op"](args) if grp["is_param"] else grp["A0"]

    # `inertia.redistribute(tag)`: the equation-of-motion mass M2 - M_t + T^T M_t T, one fixed sparse map of
    # the assembled values (`RedistributionPlan`), so a parametric density is mapped again each step.
    _red_groups, _red_plan, _N_red = {}, None, None
    if _red_terms:
        from .utils.solver.mass_redistribution import redistribution_plan

        _fkeys = list(getattr(domain, "_fem_native_field_keys", []) or [])
        _field_of = {}
        for _t, _ts in _red_terms.items():
            _ks = {_field_key_of(_x) for _x in _ts}
            if len(_ks) != 1 or (multifield and next(iter(_ks)) not in _fkeys):
                raise ValueError(
                    f".redistribute({_t!r}) marks inertia terms of {len(_ks)} fields; a contact surface takes the "
                    "inertia off ONE displacement field: mark that field's inertia term alone."
                )
            _fi = _fkeys.index(next(iter(_ks))) if multifield else 0
            _field_of[_t] = (_fi, int(gm["offs"][_fi]), int(gm["offs"][_fi + 1]))
            _red_groups[_t] = _native_group(_ts, {})
        _red_plan = redistribution_plan(domain, gm["A0"], {t: g["A0"] for t, g in _red_groups.items()}, _field_of)
        _N_red = _red_plan.N

    def _M_dyn_at(args):  # the mass of the equation of motion at the runtime args
        M2 = _group_at(gm, args)
        return M2 if _red_plan is None else _red_plan(M2, {t: _group_at(g, args) for t, g in _red_groups.items()})

    M2_dyn = _M_dyn_at(None) if _red_plan is not None else gm["A0"]
    _mass_param = gm.get("is_param", False) or any(g["is_param"] for g in _red_groups.values())
    Z = None if _mf else _bcoo_empty(n, n, dtype)  # the zero block / zero damping — sparse, so the 2N block never densifies
    gc = _native_group(damp_raw, {}) if damp_raw else None  # u_t -> C (damping)
    # A nonlinear spatial operator is assembled as a residual/jacobian below, not a linear K matrix.
    gk = None if is_nonlinear else _native_group(stiff_raw, boundary_terms)  # spatial operator K + load F
    for _g, _nm in ((gc, "damping"), (gk, "stiffness")):
        if multifield and _g is not None and _g["offs"] != gm["offs"]:
            raise NotImplementedError(
                f"jno.fem: coupled second-order-in-time requires one consistent block layout; the "
                f"{_nm} assembly produced offsets {_g['offs']} against the mass layout {gm['offs']} — "
                "a mixed-order coupling is not supported. Write it as a first-order system."
            )

    # Dirichlet from the native assembler (it stashes them): constant (dof, value) pairs → the held
    # value rides the affine bias; time-varying entries (dofs, g(x,t) node, coords) → the displacement
    # rows carry u[d]=g(x_d,t) and the velocity rows the compatible v[d]=ġ(x_d,t), written per step.
    assemble_fem_native(
        domain,
        stiff_raw,
        boundary_terms,
        dirichlet_raw,
        [],
        vec=_vec_asm,
        quad_degree=quad_degree,
        # This block consumes the time-varying Dirichlet stash ITSELF (u[d]=g(x_d,t), v[d]=ġ per
        # step, just below) -- without the flag the assembler's fail-loud fallthrough guard fires on
        # this legitimate consumer.
        tv_dirichlet_external=True,
        dirichlet_pairs_only=_mf,  # matrix-free: only the conditions are wanted from this pass, not an operator
    )
    pairs = list(getattr(domain, "_fem_native_dirichlet_pairs", []) or [])
    rows = jnp.asarray([p[0] for p in pairs], dtype=int) if pairs else jnp.zeros((0,), dtype=int)
    g = jnp.asarray([p[1] for p in pairs], dtype=dtype) if pairs else jnp.zeros((0,), dtype=dtype)
    tv = list(getattr(domain, "_fem_native_dirichlet_tv", []) or [])  # driven boundaries g(x,t)
    has_tv = bool(tv)
    if _mf and has_tv:
        raise NotImplementedError(
            "jno.fem(matrix_free=True): a driven boundary g(x, t) on a second-order-in-time (u.tt) form is not "
            "supported yet. Hold the boundary value constant, or leave matrix_free out (the form is then assembled)."
        )
    rows_tv = jnp.concatenate([jnp.asarray(e[0], dtype=int) for e in tv]) if tv else jnp.zeros((0,), dtype=int)
    rows_all = jnp.concatenate([rows, rows_tv])  # every Dirichlet displacement DOF (constant + driven)
    nrows = int(rows_all.shape[0])
    t0, t1, dt = _infer_time_window(domain)

    def _gval(vnode, coords, t):  # g(x_d, t) at the boundary DOF coordinates
        return jnp.asarray(_eval_value_node_at_time(vnode, coords, t)).reshape(-1)

    def _gdot(vnode, coords, t):  # ġ(x_d, t) = ∂g/∂t — the velocity compatible with a moving boundary
        _, gd = jax.jvp(lambda tt: _eval_value_node_at_time(vnode, coords, tt), (t,), (jnp.ones_like(t),))
        return jnp.asarray(gd).reshape(-1)

    def _tv_forcing(t):  # driven-boundary rows: g(t) on displacement, ġ(t) on velocity
        f = jnp.zeros((2 * n,), dtype)
        for dofs, vnode, coords in tv:
            dd = jnp.asarray(dofs, dtype=int)
            f = f.at[dd].set(_gval(vnode, coords, t)).at[dd + n].set(_gdot(vnode, coords, t))
        return f

    # ---- initial state y0 = [u0; v0] from the ICs, made Dirichlet-consistent (u[d]=g, v[d]=0 or ġ(t0)) ----
    # The IC is sampled at the native assembly DOF coordinates (vertices + P2 edge-midpoints), stashed by
    # the native assembler; ``n = N*vec`` flattens node-major, matching the block layout. A coupled
    # system places each IC into its field's block (per-field nodes, per-field vec).
    u0 = jnp.zeros((n,), dtype)
    v0 = jnp.zeros((n,), dtype)
    if multifield:
        _keys = list(getattr(domain, "_fem_native_field_keys", []) or [])
        _fidx = {k: i for i, k in enumerate(_keys)}
        _moffs = gm["offs"]
        _pts_all = getattr(domain, "_fem_native_dof_points_all", None)
        for ic in ic_residuals:
            fi = _fidx.get(_field_key_of(ic))
            if fi is None:
                continue
            lo, hi = _moffs[fi], _moffs[fi + 1]
            pts_f = jnp.asarray(_pts_all[fi] if _pts_all is not None else domain.mesh.points)[:, : domain.dimension]
            vec_i = (hi - lo) // int(pts_f.shape[0])
            val = jnp.asarray(_ic_value_at_nodes(_bare(ic), domain, pts_f, hi - lo, vec_i), dtype)
            if _mto(_bare(ic)) >= 1:
                v0 = v0.at[lo:hi].set(val)
            else:
                u0 = u0.at[lo:hi].set(val)
    else:
        pts = jnp.asarray(getattr(domain, "_fem_native_dof_points", domain.mesh.points))[:, : domain.dimension]
        for ic in ic_residuals:
            val = jnp.asarray(_ic_value_at_nodes(_bare(ic), domain, pts, n, vec), dtype)
            if _mto(_bare(ic)) >= 1:
                v0 = val
            else:
                u0 = val
    if int(rows.shape[0]):  # constant Dirichlet: u(0)=g, v(0)=0
        u0, v0 = u0.at[rows].set(g), v0.at[rows].set(0.0)
    for dofs, vnode, coords in tv:  # driven boundary: u(0)=g(x,t0), v(0)=ġ(x,t0)
        dd = jnp.asarray(dofs, dtype=int)
        u0, v0 = u0.at[dd].set(_gval(vnode, coords, t0)), v0.at[dd].set(_gdot(vnode, coords, t0))
    state0 = jnp.concatenate([u0, v0])
    domain._fem_problem = None  # native owns this domain's FE state -> FEM.points reads the native DOFs

    # ---- compose the 2N augmented system M_aug y' + A_aug y = c_aug, y = [u; v] ----
    #   [M2  0 ] [u']   [ 0   -M2] [u]   [0]
    #   [0   M2] [v'] + [ K    C ] [v] = [F]
    _aug_d = jnp.concatenate([rows_all, rows_all + n]) if nrows else rows_all  # Dirichlet rows in BOTH blocks

    def _dirichlet_A(A):  # every Dirichlet row (u-block d, v-block d+n) -> identity row (cols kept)
        if not nrows:
            return A
        if hasattr(A, "indices"):  # BCOO: row-replacement (zero rows + unit diagonal), never densify
            return bcoo_set_dirichlet_rows(A, _aug_d)
        A = A.at[rows_all, :].set(0.0).at[rows_all, rows_all].set(1.0)
        return A.at[rows_all + n, :].set(0.0).at[rows_all + n, rows_all + n].set(1.0)

    def _dirichlet_M(M):  # zero every Dirichlet row of both blocks (the constraint rows are algebraic)
        if not nrows:
            return M
        return (
            bcoo_zero_rows(M, _aug_d) if hasattr(M, "indices") else M.at[rows_all, :].set(0.0).at[rows_all + n, :].set(0.0)
        )

    common = dict(
        backend="transient",
        mode="implicit",
        time_order=2,
        spatial_kind="weak_form",
        state0=state0,
        t0=t0,
        t1=t1,
        dt=dt,
        eval_context={},
    )
    if is_nonlinear:
        # nonlinear spatial operator (sine-Gordon, cubic Klein–Gordon, large-deformation elastodynamics):
        # Newton on the augmented residual M_aug ẏ + R_aug(y) = 0 with R_aug(y) = [−M2 v ; N(u,args)+C v],
        # N(u)=S(u)−F the native nonlinear spatial residual. The θ=½ stepper (now θ-aware for nonlinear
        # blocks too) keeps the undamped wave from bleeding energy; args flow through N/J_N for the inverse.
        if has_tv:
            raise NotImplementedError(
                "jno.fem: time-varying Dirichlet g(x,t) on a *nonlinear* second-order-in-time form is not "
                "supported; use a constant Dirichlet value."
            )
        M2, C = gm["A0"], (gc["A0"] if gc else Z)
        # A runtime / trainable density or damping is re-formed from the args (it froze at the placeholder).
        _C_param = gc is not None and gc["is_param"]

        def _M2_at(args, _M2=M2):
            return _group_at(gm, args) if gm["is_param"] else _M2

        def _C_at(args, _C=C):
            return _group_at(gc, args) if _C_param else _C

        sop, _sm, _soffs = assemble_fem_native(
            domain, stiff_raw, boundary_terms, [], [], vec=_vec_asm, quad_degree=quad_degree
        )
        # That Dirichlet-free assembly overwrote the SHARED prescribed-DOF stash with nothing. Put this
        # problem's back: a periodic tie reads it to keep prescribed DOFs out of the elimination and to
        # restore the rows the congruence destroys, and a nonlocal Coupling reads it to zero pinned rows.
        domain._fem_native_dirichlet_pairs, domain._fem_native_dirichlet_tv = pairs, tv
        if multifield and list(_soffs) != gm["offs"]:
            raise NotImplementedError(
                f"jno.fem: coupled second-order-in-time requires one consistent block layout; the "
                f"nonlinear spatial assembly produced offsets {list(_soffs)} against the mass layout "
                f"{gm['offs']} — a mixed-order coupling is not supported."
            )
        M_aug = _dirichlet_M(_bcoo_block([(M2, 0, 0, 1.0), (M2_dyn, n, n, 1.0)], (2 * n, 2 * n), dtype))

        def _M_aug_at(args):
            return _dirichlet_M(
                _bcoo_block([(_M2_at(args), 0, 0, 1.0), (_M_dyn_at(args), n, n, 1.0)], (2 * n, 2 * n), dtype)
            )

        rpe = {
            **gm["rpe"],
            **(gc["rpe"] if gc else {}),
            **{k: v for g in _red_groups.values() for k, v in g["rpe"].items()},
            **dict(getattr(sop, "runtime_parameter_exprs", {}) or {}),
        }

        def _residual_aug(y, t=0.0, args=None):
            y = jnp.asarray(y).reshape(-1)
            u_, v_ = y[:n], y[n:]
            r = jnp.concatenate(
                [-(_M2_at(args) @ v_), jnp.asarray(sop.residual(u_, args)).reshape(-1) + (_C_at(args) @ v_)]
            )
            if int(rows.shape[0]):  # u[d]=g on displacement rows, v[d]=0 on velocity rows (constant g)
                r = r.at[rows].set(u_[rows] - g).at[rows + n].set(v_[rows])
            return r

        def _jacobian_aug(y, t=0.0, args=None):
            y = jnp.asarray(y).reshape(-1)
            jn = _to_bcoo(sop.jacobian(y[:n], args))  # ∂N/∂u (BCOO — composed into the augmented block sparsely)
            blocks = [(_M2_at(args), 0, n, -1.0), (jn, n, 0, 1.0), (_C_at(args), n, n, 1.0)]
            return _dirichlet_A(_bcoo_block(blocks, (2 * n, 2 * n), dtype))

        meta = {"theta": 0.5, "second_order": True}
        if rpe:
            meta.update(runtime_parameter_names=list(rpe), nonaffine_operator=True)
        _sop_contact = getattr(sop, "repair_contact", None) is not None and bool(getattr(sop, "contact_pairs", None))
        if _sop_contact:
            # the tangent's pattern follows the pairing: no host-side merge plan may be built on it
            meta["pattern_moves"] = True
        if _red_terms:
            from .utils.solver.mass_redistribution import check_consistent_start

            _r0 = np.asarray(_residual_aug(state0, t0))[n:]
            check_consistent_start(_N_red, _r0, float(np.abs(np.asarray(sop.residual(jnp.zeros_like(u0)))).max()) or 1.0)
        block = SemidiscreteTimeBlock(
            mass=(lambda t, args=None: _M_aug_at(args)) if _mass_param else (lambda t, args=None, _M=M_aug: _M),
            residual=_residual_aug,
            jacobian=_jacobian_aug,
            runtime_parameter_exprs=rpe,
            metadata=meta,
            **common,
        )
        if _sop_contact:
            # the spatial operator's host-side search, for `fem.solve(contact=...)`: it re-pairs per time step
            # from the DISPLACEMENT, the first half of y = [u; v] (`run_transient_contact_march`)
            block.repair_contact, block.contact_pairs = sop.repair_contact, dict(sop.contact_pairs)
            block.contact_consistent = getattr(sop, "contact_consistent", frozenset())
            block.contact_state_slice = (0, n)
    elif _mf:
        block = _matrix_free_second_order_block(gm["A0"], gc["A0"] if gc else None, gk["A0"], gk["b0"], rows, g, common)
    elif not has_param and not has_tv:
        # parameter-free, constant Dirichlet: assemble the augmented block once (the fast, common path)
        M2, C, K, F = gm["A0"], (gc["A0"] if gc else Z), gk["A0"], gk["b0"]
        M_aug = _dirichlet_M(_bcoo_block([(M2, 0, 0, 1.0), (M2_dyn, n, n, 1.0)], (2 * n, 2 * n), dtype))
        A_aug = _dirichlet_A(_bcoo_block([(M2, 0, n, -1.0), (K, n, 0, 1.0), (C, n, n, 1.0)], (2 * n, 2 * n), dtype))
        c_aug = jnp.concatenate([jnp.zeros((n,), dtype), F])
        if nrows:
            c_aug = c_aug.at[rows].set(g).at[rows + n].set(0.0)
        if _red_terms:
            from .utils.solver.mass_redistribution import check_consistent_start

            _r0 = np.asarray(A_aug @ state0 - c_aug)[n:]
            check_consistent_start(_N_red, _r0, max(float(np.abs(np.asarray(F)).max()), float(np.abs(_r0).max()), 1e-300))
        block = SemidiscreteTimeBlock(
            M=M_aug, A=A_aug, affine_bias=c_aug, metadata={"theta": 0.5, "second_order": True}, **common
        )
    else:
        # runtime parameters and/or driven boundaries: re-form what varies each step, so the gradient
        # flows through the whole march (the θ=½ stepper reads operator_fn/mass_fn/forcing_vector_fn and
        # differentiates through its own scan — no stepper change). M2 feeds both M_aug and the -M2
        # coupling of A_aug, so a parametric mass wires mass_fn *and* operator_fn. The constant Dirichlet
        # g rides affine_bias; the load F and the driven boundary g(t)/ġ(t) ride the forcing (zeroed on
        # the Dirichlet rows so the load never fights the held value).
        def _A_of(args):
            M2, C, K = gm["op"](args), (gc["op"](args) if gc else Z), gk["op"](args)
            return _dirichlet_A(_bcoo_block([(M2, 0, n, -1.0), (K, n, 0, 1.0), (C, n, n, 1.0)], (2 * n, 2 * n), dtype))

        def _M_of(args):
            M2 = gm["op"](args)
            return _dirichlet_M(_bcoo_block([(M2, 0, 0, 1.0), (_M_dyn_at(args), n, n, 1.0)], (2 * n, 2 * n), dtype))

        def _forcing(t, args):
            f = jnp.concatenate([jnp.zeros((n,), dtype), gk["rhs"](args)])
            if nrows:
                f = f.at[rows_all].set(0.0).at[rows_all + n].set(0.0)  # load off the Dirichlet rows
            return f + _tv_forcing(t) if has_tv else f  # driven-boundary g(t)/ġ(t) on the tv rows

        M2s, Cs, Ks = gm["A0"], (gc["A0"] if gc else Z), gk["A0"]
        M_aug0 = _dirichlet_M(_bcoo_block([(M2s, 0, 0, 1.0), (M2_dyn, n, n, 1.0)], (2 * n, 2 * n), dtype))
        A_aug0 = _dirichlet_A(_bcoo_block([(M2s, 0, n, -1.0), (Ks, n, 0, 1.0), (Cs, n, n, 1.0)], (2 * n, 2 * n), dtype))
        c_dir = jnp.zeros((2 * n,), dtype).at[rows].set(g) if int(rows.shape[0]) else jnp.zeros((2 * n,), dtype)
        if _red_terms:
            from .utils.solver.mass_redistribution import check_consistent_start

            _f0 = np.asarray(_forcing(t0, None))
            _r0 = np.asarray(A_aug0 @ state0 - c_dir - _f0)[n:]
            check_consistent_start(_N_red, _r0, max(float(np.abs(_f0).max()), float(np.abs(_r0).max()), 1e-300))
        rpe = {**gm["rpe"], **(gc["rpe"] if gc else {}), **gk["rpe"]}
        block = SemidiscreteTimeBlock(
            M=M_aug0,
            A=A_aug0,
            affine_bias=c_dir,
            operator_fn=(lambda t, args=None: _A_of(args)) if has_param else None,
            mass_fn=((lambda t, args=None: _M_of(args)) if (has_param and _mass_param) else None),
            forcing_vector_fn=lambda t, args=None: _forcing(t, args),
            runtime_parameter_exprs=rpe,
            metadata={"theta": 0.5, "second_order": True, "runtime_parameter_names": list(rpe), "nonaffine_operator": True},
            **common,
        )
    # Field slicing on the augmented state: displacement blocks then velocity blocks. Single-field
    # offs = [0, n] gives the familiar [0, n, 2n]; a coupled system gets [u1..uF, v1..vF].
    aug_offsets = list(gm["offs"][:-1]) + [n + o for o in gm["offs"]]
    return FEM(domain=domain, op=block, classification=classification, mode="transient", offsets=aug_offsets)


def _matrix_free_second_order_block(M2, C, K, F, rows, g, common):
    r"""The augmented block of :func:`_assemble_second_order_time` with nothing stored but coefficients
    (``jno.fem(matrix_free=True)``): the same ``M_aug ẏ + A_aug y = c_aug`` in ``y = [u; v]``,

        A_aug y = [-M2 v;  K u + C v],   M_aug = diag(M2, M2),

    every Dirichlet row (``rows`` in the displacement block and in the velocity block) replaced by an identity row
    holding ``u = g``, ``v = 0``. ``M2``, ``C``, ``K`` are unstored operators (``C`` may be ``None``). ``M_aug`` is
    stored as its diagonal when ``M2`` is diagonal (the GLL rule at a Q_k field's own nodes), so an explicit scheme
    (``jno.solve.erk``) divides by it and a step costs one stiffness apply per stage: the spectral-element wave
    march. Otherwise it is applied like the rest. ``K``'s diagonal is never needed (it sits off the block
    diagonal), so it is never computed."""
    from .utils.solver.backend_blocks import SemidiscreteTimeBlock
    from .utils.solver.fem_native import diagonal_bcoo, diagonal_entries
    from .utils.solver.solver_api import LinearOperator

    n = int(K.shape[0])
    dtype = K.dtype
    keep_u = jnp.ones((n,), dtype)
    if int(rows.shape[0]):
        keep_u = keep_u.at[rows].set(0.0)
    keep = jnp.concatenate([keep_u, keep_u])  # 0 on every Dirichlet row of both blocks

    # A diagonal M2 (GLL) is applied as a product, not a pass over the cells, and its unstored operator is let go
    # (nothing below holds it), so its kept coefficients are freed.
    d2 = diagonal_entries(M2.mv, n, dtype)
    if d2 is not None:
        M2 = None

    def raw(y):
        u, v = y[:n], y[n:]
        bottom = K @ u if C is None else K @ u + C @ v
        return jnp.concatenate([-(d2 * v) if M2 is None else -(M2 @ v), bottom])

    def mv(y):
        y = jnp.asarray(y)
        return keep * raw(y) + (1.0 - keep) * y

    def diag_A():
        dC = jnp.zeros((n,), dtype) if C is None else jnp.asarray(C.diag()).reshape(-1)
        return keep * jnp.concatenate([jnp.zeros((n,), dtype), dC]) + (1.0 - keep)

    A_aug = LinearOperator.from_matvec(mv, diag_fn=diag_A, shape=(2 * n, 2 * n))
    A_aug.matrix_free, A_aug.dtype = True, dtype
    A_aug.coefficient_bytes = sum(int(getattr(op, "coefficient_bytes", 0)) for op in (M2, C, K) if op is not None)

    if d2 is not None:
        M_aug = diagonal_bcoo(keep * jnp.concatenate([d2, d2]))
    else:

        def mv_M(y):
            y = keep * jnp.asarray(y)
            return keep * jnp.concatenate([M2 @ y[:n], M2 @ y[n:]])

        def diag_M():
            dm = jnp.asarray(M2.diag()).reshape(-1)
            return keep * jnp.concatenate([dm, dm])

        M_aug = LinearOperator.from_matvec(mv_M, diag_fn=diag_M, shape=(2 * n, 2 * n))
        M_aug.matrix_free, M_aug.dtype = True, dtype

    c_aug = jnp.concatenate([jnp.zeros((n,), dtype), jnp.asarray(F, dtype).reshape(-1)])
    meta = {"theta": 0.5, "second_order": True}
    if int(rows.shape[0]):
        c_aug = c_aug.at[rows].set(g).at[rows + n].set(0.0)
        # u = g, v = 0 on those rows: held, not solved, by an explicit scheme (see `_ERKScheme.stepper`)
        meta["held_rows"] = (jnp.concatenate([rows, rows + n]), jnp.concatenate([g, jnp.zeros_like(g)]))
    return SemidiscreteTimeBlock(M=M_aug, A=A_aug, affine_bias=c_aug, metadata=meta, **common)


# ---------------------------------------------------------------------------
# Regularization for nodal field parameters (jno.np.parameter(phi))
# ---------------------------------------------------------------------------
def _fe_symbols_bound(domain: Any):
    """``(ui, vi, axes)`` -- P1 trial/test bound to the domain's interior coordinates."""
    u_sym, v_sym = domain.variational_symbols()
    coords = domain.variable("interior", split=True)
    axes = ("x", "y", "z")[: int(domain.dimension)]
    ui = u_sym.bind(**{ax: coords[i] for i, ax in enumerate(axes)})
    vi = v_sym.bind(**{ax: coords[i] for i, ax in enumerate(axes)})
    return ui, vi, axes


def _assemble_fe_gram(domain: Any, kind: str = "stiffness"):
    """Raw P1 Gram matrix on the domain's scalar space (no Dirichlet, no ``init_fem``,
    ``store_on_domain=False`` so it never clobbers a cached FEM problem):

    * ``'stiffness'`` -> ``L = integral grad(phi_i).grad(phi_j)``  (``k^T L k = integral |grad k|^2``)
    * ``'mass'``      -> ``M = integral phi_i phi_j``              (``k^T M k = integral k^2``)

    Assembled natively: the bilinear form is retagged to the quadrature pool and run through
    ``assemble_fem_native`` with no Dirichlet, giving the raw Gram matrix on the field's P1 nodes, sparse (held
    dense it was n x n on the device, 73 MB at 3 k nodes and 80 GB at 100 k).
    """
    from .utils.solver.fem_native import assemble_fem_native

    ui, vi, axes = _fe_symbols_bound(domain)
    if kind == "stiffness":
        form = None
        for ax in axes:
            t = getattr(ui, ax) * getattr(vi, ax)
            form = t if form is None else form + t
    elif kind == "mass":
        form = ui * vi
    else:
        raise ValueError(f"_assemble_fe_gram: unknown kind {kind!r}")
    bare = _bare(form)
    _retag_coords_for_quadrature(bare, "volume", "volume")
    qd = int(getattr(domain, "_fem_quad_degree", 0) or 2)
    op, _mode, _offs = assemble_fem_native(domain, [bare], {}, [], [], vec=1, quad_degree=qd)
    return op[0]


def _assemble_h1_stiffness(domain: Any):  # back-compat alias: dense, for a small mesh and a test
    return _assemble_fe_gram(domain, "stiffness").todense()


def _fe_element_gradient_data(domain: Any):
    """``(shape_grads, JxW, cells)`` for the domain's P1 space -- per-element gradient
    geometry for total variation ``integral |grad k|``. Built natively from the native
    fem_context, which carries the physical shape gradients and ``JxW`` per element."""
    from .utils.solver.fem_native import build_native_fem_context

    dim = int(domain.dimension)
    cells = np.asarray(domain.mesh.cells_dict["triangle" if dim == 2 else "tetra"])
    n_cells, n_local = cells.shape
    qd = int(getattr(domain, "_fem_quad_degree", 0) or 2)
    ctx, _qp, _sq, _sn = build_native_fem_context(
        domain, element_type="TRI3" if dim == 2 else "TET4", quad_degree=qd, vec=1
    )
    dN = jnp.asarray(ctx["dN_dx_flat"])  # (n_cells*n_q, n_local, dim)
    n_q = int(dN.shape[0]) // n_cells
    return (
        dN.reshape(n_cells, n_q, n_local, dim),  # (n_cells, n_quad, n_local, dim)
        jnp.asarray(ctx["JxW"]),  # (n_cells, n_quad)
        jnp.asarray(cells),
    )


_REG_KINDS = ("h1seminorm", "tv", "l2", "nonneg", "bounded")


def _field_regularizer_term(param: Any, kind: str = "h1seminorm", **kwargs):
    """Build a regularization loss term (a :class:`FunctionCall` over ``param``) for a
    nodal field parameter. See :meth:`ModelCall.regularize` for the kinds + options."""
    from .trace import FunctionCall

    domain = getattr(param.model, "_fem_field_domain", None)
    if domain is None:
        raise ValueError("regularize(...) is only for a FEM field parameter (jno.np.parameter(<fem symbol>)).")
    k = str(kind).lower()

    if k in ("h1seminorm", "h1", "smooth"):  # integral |grad k|^2 = k^T L k
        L = _assemble_fe_gram(domain, "stiffness")

        def _h1(kv, _L=L):
            kf = jnp.asarray(kv).reshape(-1)
            return kf * (_L @ kf)

        return FunctionCall(_h1, [param], name="h1seminorm")

    if k in ("l2", "tikhonov", "ridge"):  # integral (k - ref)^2 = (k-ref)^T M (k-ref)
        M = _assemble_fe_gram(domain, "mass")
        ref = jnp.asarray(kwargs.get("ref", 0.0))

        def _l2(kv, _M=M, _ref=ref):
            kf = jnp.asarray(kv).reshape(-1)
            kf = kf - (_ref.reshape(-1) if _ref.ndim else _ref)
            return kf * (_M @ kf)

        return FunctionCall(_l2, [param], name="l2")

    if k in ("tv", "totalvariation"):  # integral |grad k|  (edge-preserving; eps-smoothed)
        sg, jxw, cells = _fe_element_gradient_data(domain)
        eps = float(kwargs.get("eps", 1.0e-8))

        def _tv(kv, _sg=sg, _jxw=jxw, _cells=cells, _eps=eps):
            kc = jnp.asarray(kv).reshape(-1)[_cells]  # (n_cells, n_local)
            gradk = jnp.einsum("cqld,cl->cqd", _sg, kc)  # (n_cells, n_quad, dim)
            mag = jnp.sqrt(jnp.sum(gradk**2, axis=-1) + _eps)  # (n_cells, n_quad)
            jxw = jnp.reshape(_jxw, mag.shape)  # JxW arrives (n_cells, 1, n_quad)
            return jnp.sum(mag * jxw, axis=1)  # (n_cells,) per-element TV

        return FunctionCall(_tv, [param], name="tv")

    if k == "nonneg":  # soft positivity barrier strength * relu(-k)
        strength = float(kwargs.get("strength", 1.0))

        def _nn(kv, _s=strength):
            return _s * jnp.maximum(0.0, -jnp.asarray(kv).reshape(-1))

        return FunctionCall(_nn, [param], name="nonneg")

    if k == "bounded":  # soft two-sided barrier outside [lo, hi]
        if "lo" not in kwargs or "hi" not in kwargs:
            raise ValueError("regularize('bounded', lo=..., hi=...) requires both lo and hi.")
        lo, hi = float(kwargs["lo"]), float(kwargs["hi"])

        def _bd(kv, _lo=lo, _hi=hi):
            kf = jnp.asarray(kv).reshape(-1)
            return jnp.maximum(0.0, kf - _hi) + jnp.maximum(0.0, _lo - kf)

        return FunctionCall(_bd, [param], name="bounded")

    raise ValueError(f"Unknown regularizer kind {kind!r}; supported: {_REG_KINDS}.")
