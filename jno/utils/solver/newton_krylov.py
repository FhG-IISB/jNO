"""The nonlinear root-finders -- the optimistix-free drivers behind ``fem.solve(nonlinear=...)``.

Three of them, sharing one convergence check and one step-retreat rule: matrix-free Newton-Krylov (the
default, below), sparse-direct Newton, and alternate minimization. Only the first is Jacobian-free; the
other two take the assembled tangent, for reasons their own docstrings give.

Solves ``residual_fn(u) = 0`` with Newton's method whose per-step linear solve
``J delta = -R`` is done matrix-free: ``J @ v`` comes from a JVP (``jax.linearize``)
so the Jacobian is never formed, and the solve is BiCGStab (handles non-symmetric
``J``). Implicit differentiation is provided by ``jax.lax.custom_root`` (so gradients
reach parameters closed over by ``residual_fn`` without unrolling Newton), and the
inner BiCGStab is wrapped in ``jax.lax.custom_linear_solve`` so the reverse pass --
which solves ``J^T`` -- gets an analytic transpose rule instead of trying to
differentiate the solver's ``while_loop``.

No external solver dependency (no optimistix / lineax).
"""

from __future__ import annotations

import contextlib
import functools
import math
import warnings

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsparse

from .. import beacon
from .krylov import gmres as _scaled_gmres
from .solver_api import linearized_at

__all__ = ["newton_krylov", "newton_direct", "staggered_newton", "bicgstab"]

_EPS = 1e-300


#: Last eager nonlinear solve's outcome, written by ``_convergence_check`` and read by
#: ``fem.solve`` into ``fem.stats``. A module-level slot rather than a return-value change on
#: purpose: the drivers' ``(residual_fn, u0) -> u`` contract has many callers, and observability
#: must not alter it. Under jit/vmap/grad the check self-disables (concrete-only, as documented
#: below) and this slot simply keeps its previous content -- the same silence the guard itself has.
LAST_NEWTON_STATS: dict = {}


#: While a compiled solve is being traced by :func:`compiled_with_verdicts`, the drivers' convergence
#: checks hand their (traced) residual norms here instead of silently skipping, so the verdict can be
#: made on the compiled result. ``None`` everywhere else.
_TRACED_VERDICTS: list | None = None


#: ``stall=N`` (``jno.solve.newton``) ends a solve once N steps in a row have not brought the residual norm this
#: fraction below the best it had reached at its last such drop.
STALL_DROP = 0.01


# Pseudo-transient continuation's safeguard (Kelley & Keyes 1998 use SER uncapped; uncapped, a flow that converged far
# from the root reached full Newton at a residual where full Newton still diverges): an accepted step grows dtau by the
# residual's fall, at least PTC_GROW_MIN and at most PTC_GROW; a step that raises the residual is rejected and dtau
# shrinks by PTC_SHRINK (a trust-region update of dtau). Without the floor, dtau after a few rejections grew only by the
# residual's fall (x1.003 per step on a melt + gas flow) and the solve crept for a hundred steps.
PTC_GROW_MIN = 2.0
PTC_GROW = 4.0
PTC_SHRINK = 4.0


def _ptc_check(ptc):
    """None, or the first pseudo-time step of ``ptc=`` as a float > 0; ValueError otherwise."""
    if ptc is None or ptc is False:
        return None
    if isinstance(ptc, bool) or not isinstance(ptc, (int, float)) or not np.isfinite(ptc) or ptc <= 0:
        raise ValueError(
            f"ptc={ptc!r}: the first pseudo-time step must be a number > 0 (1.0 is a usual start: the first step is "
            f"Newton's with its diagonal doubled), or None for plain Newton"
        )
    return float(ptc)


def _ptc_shift(J, s):
    """``J + s * diag(|diag J|)`` for a dense array or a ``BCOO`` (duplicate diagonal entries summed first, then the
    shift split among them, so it is added once). A row whose diagonal is 0 (a constraint) is left alone."""
    from jax.experimental.sparse import BCOO

    if isinstance(J, BCOO):
        i, j = J.indices[:, 0], J.indices[:, 1]
        n = J.shape[0]
        on = i == j
        d = jax.ops.segment_sum(jnp.where(on, J.data, 0.0), i, num_segments=n)
        c = jax.ops.segment_sum(on.astype(J.data.dtype), i, num_segments=n)
        add = jnp.where(on, s * jnp.abs(d[i]) / jnp.maximum(c[i], 1.0), 0.0)
        return BCOO((J.data + add.astype(J.data.dtype), J.indices), shape=J.shape)
    J = jnp.asarray(J)
    return J + jnp.diag(s * jnp.abs(jnp.diagonal(J)))


def _stall_check(stall):
    """``stall`` as given to a driver: None (off) or a positive int; anything else raises."""
    if stall is None:
        return None
    if isinstance(stall, bool) or not isinstance(stall, int) or stall < 1:
        raise ValueError(
            f"stall={stall!r}: give the number of steps (an int >= 1) the residual may go without falling "
            f"{STALL_DROP:.0%} below its best before the solve stops, or None to run to max_steps."
        )
    return stall


def _stall_step(rn_new, best, since):
    """The stall watch after a step: (best residual at the last 1 % drop, steps since that drop). NaN-safe: a
    non-finite residual is no drop (and ends the loop on its own)."""
    drop = rn_new < (1.0 - STALL_DROP) * best
    return jnp.where(drop, rn_new, best), jnp.where(drop, 0, since + 1)


def _judge(rn, bound, *, rtol, atol, max_steps, who, steps, factorizations=None, stall=None):
    """Record the outcome in :data:`LAST_NEWTON_STATS` and raise if the loop left on its step cap or (with
    ``stall``) on a stalled residual."""
    LAST_NEWTON_STATS.clear()
    LAST_NEWTON_STATS.update(
        driver=who, residual=rn, bound=bound, steps=steps, converged=bool(math.isfinite(rn) and rn <= bound)
    )
    if factorizations is not None:
        LAST_NEWTON_STATS["factorizations"] = int(factorizations)
    if not math.isfinite(rn):
        # A NaN residual ends the loop at once (`nan > bound` is False), so "raise max_steps" would be the
        # wrong advice. On a sparse-direct path the usual source is a singular tangent: JAX's sparse LU
        # (SuperLU on the CPU) answers an exactly singular operator with NaN instead of raising.
        from .linear import SINGULAR_HINTS

        after = "" if steps is None else f" after {steps} step(s)"
        raise RuntimeError(
            f"{who} did not converge: it produced a non-finite residual ({rn}){after}, so the iterate is "
            "NOT a root. On a "
            "sparse-direct Newton (newton(direct=True), linear=jno.solve.lu()) the usual cause is a "
            "singular tangent: the sparse LU returns NaN for an exactly singular operator. A tangent can "
            f"be singular at the start alone (a term like u**3 at u0 = 0): then start from a better x0. "
            f"Otherwise: {SINGULAR_HINTS} A residual that is itself non-finite (a log or a division "
            "at the iterate) gives the same symptom."
        )
    if rn > bound and stall is not None and steps is not None and steps < max_steps:
        raise RuntimeError(
            f"{who} stalled: the residual has not fallen {STALL_DROP:.0%} below its best in the last {stall} steps "
            f"(stall={stall}); it stopped after {steps} of max_steps={max_steps} at residual norm {rn:.3e} against "
            f"the tolerance atol + rtol*||r(u0)|| = {bound:.3e}. The last iterate is NOT a root: Newton has met a "
            "point where the residual cannot be lowered along its step (a minimum of ||r|| that is no root, or a "
            "tangent that does not match the residual). Start from a better x0, change the globalisation "
            "(damping, line_search), or approach the problem through a continuation in one of its parameters."
        )
    if rn > bound:
        raise RuntimeError(
            f"{who} did not converge in max_steps={max_steps}: residual norm {rn:.3e} against the "
            f"tolerance atol + rtol*||r(u0)|| = {bound:.3e} (atol={atol:g}, rtol={rtol:g}). The last "
            "iterate is NOT a root -- raise max_steps, loosen atol/rtol, globalize the iteration "
            "(jno.solve.newton(line_search=True) or damping<1), or start from a better x0."
        )


def _convergence_check(f0, u0, u, *, rtol, atol, max_steps, who, steps=None, norms=None, factorizations=None, stall=None):
    """Raise (eagerly) if the Newton loop returned on its STEP CAP rather than on the tolerance.

    Both drivers below iterate a ``jax.lax.while_loop`` whose condition is
    ``(||r|| > atol + rtol*||r(u0)||) & (k < max_steps)``. Leaving on the *second* clause returns the
    last iterate with no signal whatsoever, so a stalled solve is indistinguishable downstream from a
    converged one -- it comes back as a perfectly plausible-looking field. The steady-linear default
    already refuses to do that (``_fem._residual_check`` / ``solver_api._maybe_residual_check``); the
    nonlinear path had no equivalent, which is the gap this closes.

    Under ``jit``/``vmap``/``grad`` the test needs a concrete residual, so it would both force a
    device->host sync and fail to concretise. Same guard, and same trade, as the two linear checks --
    under a transform the solver's own iteration cap is all there is. The exception is a solve compiled
    by :func:`compiled_with_verdicts`: there the norms leave the compiled program as outputs and the
    same judgement is made on them afterwards.

    ``norms=(||r(u)||, ||r(u0)||)``, when the driver already has them from its loop, saves the two
    residual evaluations (two full passes of the element loop) the check would otherwise make.
    """
    rn_given, r0_given = norms if norms is not None else (None, None)
    if any(isinstance(v, jax.core.Tracer) for v in (u, u0)):
        # Only a check made directly in the compiled solve's own trace: one inside an inner trace (a driver
        # called in a `scan` / `while_loop` body) holds tracers that cannot leave it, and keeps the old
        # behaviour -- the iteration cap is all there is.
        if _TRACED_VERDICTS is not None and getattr(u, "_trace", None) is _TRACED_VERDICTS[0]:
            _TRACED_VERDICTS.append(
                dict(
                    rn=rn_given if rn_given is not None else jnp.linalg.norm(f0(u)),
                    r0=r0_given if r0_given is not None else jnp.linalg.norm(f0(u0)),
                    steps=None if steps is None else jnp.asarray(steps),
                    factorizations=None if factorizations is None else jnp.asarray(factorizations),
                    rtol=rtol,
                    atol=atol,
                    max_steps=max_steps,
                    who=who,
                    stall=stall,
                )
            )
        return u
    rn_v = rn_given if rn_given is not None else jnp.linalg.norm(f0(u))
    r0_v = r0_given if r0_given is not None else jnp.linalg.norm(f0(u0))
    if any(isinstance(v, jax.core.Tracer) for v in (rn_v, r0_v)):  # a concrete root of a residual under `grad`
        return u
    rn = float(rn_v)
    bound = atol + rtol * float(r0_v)
    _judge(
        rn,
        bound,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        who=who,
        steps=None if steps is None or isinstance(steps, jax.core.Tracer) else int(steps),
        factorizations=None
        if factorizations is None or isinstance(factorizations, jax.core.Tracer)
        else int(factorizations),
        stall=stall,
    )
    return u


def compiled_with_verdicts(fn):
    """A compiled, reusable ``fn`` for a solve that must keep the drivers' eager convergence check.

    Running a Newton driver eagerly re-stages its ``while_loop`` and ``custom_root`` on every call and
    evaluates every residual outside the loop op by op: measured on a 3-D P1 nonlinear Poisson problem
    (87k DOF, RTX 3070) that was 2.3 s per warm ``fem.solve()`` against ~0.3 s of GPU work. Compiled, the
    check would silently switch off, so the drivers' residual norms and step counts become extra outputs
    of the compiled program and :func:`judge_verdicts` makes the same judgement on them.

    Traced ONCE with ``make_jaxpr`` and run through a ``jax.jit`` of ``eval_jaxpr`` that takes the
    jaxpr's constants (the mesh and operator arrays the residual closes over) as ARGUMENTS, the way
    ``backend_blocks._cached_march`` does: a plain ``jax.jit`` would bake them into the executable as
    constants -- a bigger program to compile and to cache, and a second copy of the mesh kept alive by
    it. The constants move to the solving device once. Under an outer trace (an argument or a constant
    is a tracer) it runs inline, uncached. Returns ``(*args) -> (fn(*args), verdicts)``.
    """
    from .placement import to_solve_device

    static: list = []  # tolerances and driver names, fixed per trace; only the norms are traced outputs
    state: dict = {}

    def _traced(*args):
        global _TRACED_VERDICTS
        from jax._src import core as _core

        # Slot 0 is the trace this solve is staged in; the verdicts follow it.
        prev, _TRACED_VERDICTS = _TRACED_VERDICTS, [_core.trace_ctx.trace]
        try:
            out = fn(*args)
            found = _TRACED_VERDICTS[1:]
            static[:] = [{k: v[k] for k in ("rtol", "atol", "max_steps", "who", "stall")} for v in found]
            for m, v in zip(static, found):
                m["steps"] = v["steps"] is not None
                m["factorizations"] = v.get("factorizations") is not None
            return out, [(v["rn"], v["r0"], v["steps"], v.get("factorizations")) for v in found]
        finally:
            _TRACED_VERDICTS = prev

    def _label(out, norms):
        return out, [
            dict(m, rn=rn, r0=r0, steps=k if m["steps"] else None, factorizations=f if m["factorizations"] else None)
            for m, (rn, r0, k, f) in zip(static, norms)
        ]

    def run(*args):
        flat = jax.tree_util.tree_leaves(args)
        if any(isinstance(x, jax.core.Tracer) for x in flat):
            return _label(*_traced(*args))
        if "prog" not in state:
            closed, out_shape = jax.make_jaxpr(_traced, return_shape=True)(*args)
            if any(isinstance(c, jax.core.Tracer) for c in closed.consts):  # closes over an outer trace
                return _label(*_traced(*args))
            jaxpr = closed.jaxpr
            state.update(
                consts=to_solve_device(list(closed.consts), numpy=True),
                prog=jax.jit(lambda consts, flat: jax.core.eval_jaxpr(jaxpr, consts, *flat)),
                out_tree=jax.tree_util.tree_structure(out_shape),
            )
        out = jax.tree_util.tree_unflatten(state["out_tree"], state["prog"](state["consts"], flat))
        return _label(*out)

    return run


def judge_verdicts(verdicts):
    """Apply :func:`_convergence_check`'s judgement to the norms a compiled solve returned."""
    for v in verdicts:
        _judge(
            float(v["rn"]),
            v["atol"] + v["rtol"] * float(v["r0"]),
            rtol=v["rtol"],
            atol=v["atol"],
            max_steps=v["max_steps"],
            who=v["who"],
            steps=None if v["steps"] is None else int(v["steps"]),
            factorizations=None if v.get("factorizations") is None else int(v["factorizations"]),
            stall=v.get("stall"),
        )


def _retreat(accept, *, hi, lo, max_halvings, dtype):
    """The largest parameter in ``[lo, hi]`` that ``accept`` likes, found by bisecting toward ``lo``.

    **The one place this library shortens a step.** Every driver that moves the iterate past a point
    some sub-problem actually solved for retreats through here, so the rule is stated once:

        any step that goes beyond what was solved for needs an admissibility test *and* a known-good
        point to fall back to.

    The instantiations differ only in where they retreat TO and what "admissible" means:

    ================================  ====================================  =================================
    step                              ``lo`` (the fallback)                 ``accept``
    ================================  ====================================  =================================
    Newton (root-find)                ``0`` -- do not move                  :func:`_armijo` on ``||R||``
    extrapolation (over-relaxation)   ``1`` -- the sub-solve's own answer   finite residual, and feasible
    ================================  ====================================  =================================

    Retreating a Newton step toward 0 is standard. Retreating an *extrapolation* toward 1 is the
    interesting one: ``1`` means "just take the sub-solve's answer", which was already evaluated on the
    way here and is therefore admissible by construction -- so an over-relaxed iteration can never do
    worse than the un-relaxed one. Farrell & Maurini's Algorithm 2 already bisects ``[1, omega]`` this
    way for the bound constraint (IJNME **109** (2017), section 2.1); the same rule carries finiteness.

    ``accept`` returning a NaN-poisoned comparison is *correct behaviour*: ``nan <= x`` is False, so a
    trial point where the residual is not finite is rejected and the step shortens. This is the same
    NaN-safe-by-construction idiom the mesh relocator uses (``fem_adapt`` writes ``not (x > 0)`` rather
    than ``x <= 0`` for exactly this reason).

    Exhausting ``max_halvings`` returns the last (smallest) trial rather than ``lo``, which is the
    historic behaviour of the three line searches this replaces: the caller still takes a step, and the
    outer convergence check is what refuses a solve that never got anywhere.
    """
    # `0.5 * a` verbatim when lo == 0 -- the Armijo path must stay bit-identical to the three
    # hand-written loops this replaces, and `lo + 0.5*(a-lo)` is only *mathematically* the same.
    _next = (lambda a: 0.5 * a) if lo == 0.0 else (lambda a: lo + 0.5 * (a - lo))

    def cond(s):
        _a, ok, it = s
        return (~ok) & (it < max_halvings)

    def body(s):
        a, _ok, it = s
        ok = accept(a)
        return jnp.where(ok, a, _next(a)), ok, it + 1

    a, _ok, _it = jax.lax.while_loop(cond, body, (jnp.asarray(hi, dtype), False, 0))
    return a


def _armijo_ok(r_new_norm, rn, a, *, ls_c):
    """The residual-norm Armijo test itself: sufficient decrease from ``rn`` for a step of length ``a``."""
    return r_new_norm <= (1.0 - ls_c * a) * rn


def _armijo(f, x, delta, rn, *, ls_c):
    """The residual-norm Armijo predicate shared by every Newton-type step: ``accept(a)``."""
    return lambda a: _armijo_ok(jnp.linalg.norm(f(x + a * delta)), rn, a, ls_c=ls_c)


def _bisect_slope(f, x, delta, *, atol, rtol, max_iters, dtype, r0=None):
    """**Exact** line search: the ``lam`` that MINIMIZES the energy along ``delta``, by bisection.

    The other line search here, :func:`_retreat` with :func:`_armijo`, is *backtracking* -- it accepts the
    first step length that is good enough. This one solves the one-dimensional problem instead. With
    ``phi(lam) = E(x + lam*delta)``, its derivative is

        ``phi'(lam) = R(x + lam*delta) . delta``

    which is computable from the RESIDUAL alone -- no energy value, no second derivatives. That is what
    makes an exact line search possible at all in jNO, whose weak-form contract carries no energy
    functional. For a strictly convex subproblem ``phi'`` is monotonically increasing, so it has a unique
    root and that root is the minimizer.

        ``phi'(0)*phi'(1) > 0``  -- no sign change, no interior minimum: take ``lam = 1``
        otherwise                -- bisect ``[0, 1]`` on the sign of ``phi'``

    Algorithm: Heinzmann, Vicentini, Carrara et al., *Iterative convergence in phase-field brittle
    fracture computations: exact line search is all you need*, Computational Mechanics (2026),
    arXiv:2511.23064, **section 3, Algorithm 2**; contributed to PETSc as ``SNESLineSearchBisection``.
    Their Proposition 1 gives convergence of the bisection, Proposition 2 global convergence of Newton
    with it, and Remark 4 chains those into convergence of the whole alternate-minimization scheme --
    provided each subproblem is strictly convex and coercive.

    **Why not backtracking.** Because it demonstrably stalls on this problem class, from both directions.
    That paper measures backtracking as the WORST of the line searches it compares ("significantly longer
    staggered paths ... the algorithm can exit with non-optimal step size multipliers"), and its
    energy-based variant reached convergence in only one of their test cases. Measured here independently
    on a phase-field energy: at a step whose direction was strongly descending (``phi'(0) = -1.18``) the
    residual norm ROSE from 0.36 to 0.90, so the residual-norm Armijo rejected every one of its 25
    halvings and the iterate froze permanently. The slope at the full step was ``+0.40`` -- a minimum sat
    inside the step, bracketed, waiting to be found by exactly this.

    Cost is extra residual evaluations per Newton step, which their paper notes matters less as the
    linear solve grows. In jNO it matters even less: a residual is ~14.6 ms against a ~613 ms tangent
    assembly on the problem this was profiled on.

    **A non-finite trial is not the minimum.** Past an inverted element (``det F <= 0`` makes
    ``J**(-2/3)`` NaN) ``phi'`` is NaN. Such a trial fails its sign comparison, so the bracket shrinks
    toward ``lo``; and the bisection KEEPS GOING, because a NaN slope is not a slope under tolerance. The
    answer is the bracket's midpoint only while its upper end is a finite point; otherwise it is ``lo``,
    which only ever moves to a trial with a finite, still-descending slope. Before, ``|NaN| > tol`` read
    as converged: the search stopped at the first non-finite trial and returned the midpoint of
    ``[lo, NaN point]`` -- never evaluated, and on a 3-D Yeoh phase-field march itself inside the inverted
    region, so the sub-solve took a NaN step and stopped there (its own ``||r|| > atol`` is also False
    for NaN). Which runs hit it was round-off luck: reordering a 3x3 contraction's sum flipped it."""
    slope = lambda lam: jnp.dot(jnp.asarray(f(x + lam * delta)).reshape(-1), delta)  # noqa: E731
    # ``r0``: the residual at ``x`` when the caller has it (a Newton step does), saving one evaluation.
    s0 = slope(jnp.zeros((), dtype)) if r0 is None else jnp.dot(jnp.asarray(r0).reshape(-1), delta)
    s1 = slope(jnp.ones((), dtype))
    # Scaled by ||delta|| so `atol` is a slope in physical units rather than a raw dot product.
    tol = atol * jnp.linalg.norm(delta) + rtol * jnp.abs(s0)

    def cond(st):
        lo, hi, sl, it, _hi_ok = st
        # `not (|sl| <= tol)`: a NaN slope is NOT converged (see the docstring), so the bisection goes on.
        return jnp.logical_not(jnp.abs(sl) <= tol) & ((hi - lo) > 1e-12) & (it < max_iters)

    def body(st):
        lo, hi, _sl, it, hi_ok = st
        mid = 0.5 * (lo + hi)
        sm = slope(mid)
        # `sm * s0 > 0` -> the root is to the RIGHT of mid (same sign as the left end), else to the left.
        right = sm * s0 > 0.0
        return (jnp.where(right, mid, lo), jnp.where(right, hi, mid), sm, it + 1,
                jnp.where(right, hi_ok, jnp.isfinite(sm)))  # fmt: skip

    # The carried slope starts at INFINITY, not at ``s0``. Seeding it with ``s0`` lets the loop exit
    # before bisecting even once whenever ``|phi'(0)|`` is already under tolerance -- and it then returns
    # the midpoint of an UNREFINED bracket, ``lam = 0.5``. That is not a small error: a small
    # ``phi'(0)`` is the signature of being near convergence, so the effect is to halve the final Newton
    # step of every sub-solve. Measured before the fix: an exact line search needing MORE staggered
    # sweeps than the backtracking it replaced (22 vs 21), and a probe whose minimum lay at ``lam = 0``
    # returning ``lam = 0.5`` with ``phi' = +1.0``. The convergence test belongs on midpoints only.
    lo, hi, _sl, _it, hi_ok = jax.lax.while_loop(
        cond, body, (jnp.zeros((), dtype), jnp.ones((), dtype), jnp.asarray(jnp.inf, dtype), 0, jnp.isfinite(s1))
    )
    lam = jnp.where(hi_ok, 0.5 * (lo + hi), lo)  # never the midpoint of a bracket ending in a non-finite trial
    # No sign change over [0, 1]: phi' never crosses zero, so the energy is still decreasing at the full
    # step and there is nothing to find inside it (their Fig. 2a). And a full step whose slope is already under
    # the tolerance IS the answer: near a root the energy is quadratic along the Newton step and its minimum
    # sits at lam = 1, where the slope's sign is round-off. Bisecting then returned the first midpoint whenever
    # the tolerance admitted it -- measured with rtol 0.5, an affine problem's one-step solve took three halved
    # steps -- and halves Newton's last steps, losing its quadratic convergence. (NaN: `<=` is False, bisect.)
    full = (s0 * s1 > 0.0) | (jnp.abs(s1) <= tol)
    return jnp.where(full, jnp.ones((), dtype), lam)


# ``newton(line_search="exact")`` stops its bisection once the slope has fallen to this fraction of the slope
# at the start: the curvature half of the strong Wolfe conditions (Nocedal & Wright, Numerical Optimization,
# 2nd ed., 2006, eq. 3.7) with c2 = 0.5. It is what keeps the step from overshooting the energy's minimum
# along the direction; solving the 1-D problem tighter costs a residual per halving and does not shorten
# Newton (not tuned beyond that: 0.5 is the one value measured).
_NEWTON_SLOPE_RTOL = 0.5
NEWTON_LINE_SEARCHES = (False, True, "exact")


def check_newton_line_search(line_search, name="newton"):
    """``line_search`` as one of :data:`NEWTON_LINE_SEARCHES`, or a ValueError naming the choices."""
    if line_search is False or line_search is True or line_search == "exact":
        return line_search
    raise ValueError(
        f"jno.solve.{name}(line_search={line_search!r}) is not a line search: pass True (residual-norm Armijo "
        f'backtracking), "exact" (the step to the minimum of the energy along the Newton direction, for a '
        f"residual that is the gradient of one -- elasticity, plasticity, phase field) or False (the fixed damping)."
    )


def _step_length(f, x, delta, rn, *, line_search, damping, ls_c, ls_max, r0=None):
    """How far ``x`` moves along the Newton direction ``delta``: the fixed ``damping`` (no line search),
    residual-norm Armijo backtracking (``True``), or the slope search (``"exact"``, :func:`_bisect_slope`
    on ``phi'(a) = r(x + a delta) . delta``, stopped at :data:`_NEWTON_SLOPE_RTOL`).

    Why both. The Armijo test asks only that ``||r||`` falls. On a residual that is the gradient of an energy
    with a kink -- a yield surface -- a full step can lower ``||r||`` a little while it climbs PAST the energy's
    minimum along ``delta``: a weakly hardening plastic body then yields far more than the solution does, and
    Newton wanders (a perfectly plastic notched strip pulled far in one load step: 42 Newton steps with Armijo,
    18 with the slope search). The slope search never crosses that minimum. It needs ``phi'`` to mean
    something, i.e. ``r`` a gradient; on a non-variational residual (a flow) keep ``True``."""
    if line_search is False:
        return damping
    if line_search == "exact":
        return damping * _bisect_slope(
            f, x, delta, atol=0.0, rtol=_NEWTON_SLOPE_RTOL, max_iters=ls_max, dtype=x.dtype, r0=r0
        )
    return _retreat(_armijo(f, x, delta, rn, ls_c=ls_c), hi=damping, lo=0.0, max_halvings=ls_max, dtype=x.dtype)


def bicgstab(matvec, b, *, tol=1e-10, maxit=2000, return_iters=False):
    """Matrix-free BiCGStab; returns ``x`` solving ``matvec(x) = b`` (general matrices), or ``(x, k)``."""
    bnorm = jnp.linalg.norm(b)

    def cond(s):
        _, r, *_, k = s
        return (jnp.linalg.norm(r) > tol * bnorm) & (k < maxit)

    def body(s):
        x, r, rhat, rho, alpha, omega, v, p, k = s
        rho_new = rhat @ r
        beta = (rho_new / (rho + _EPS)) * (alpha / (omega + _EPS))
        p1 = r + beta * (p - omega * v)
        v1 = matvec(p1)
        alpha1 = rho_new / (rhat @ v1 + _EPS)
        sv = r - alpha1 * v1
        t = matvec(sv)
        omega1 = (t @ sv) / (t @ t + _EPS)
        x1 = x + alpha1 * p1 + omega1 * sv
        r1 = sv - omega1 * t
        # Breakdown: r̂·v = 0 (or ρ = 0) makes alpha overflow, and the iterate went NaN. Measured on a
        # 401² heat step at Δt = 0.1: r̂·v hit exactly 0 at iteration 1722 with the residual stalled just
        # above its target, alpha = 2e275, then NaN. The standard remedy is a restart with a fresh shadow
        # residual r̂ = r (x and r kept); a half-step that already converged (s = 0) is taken as is.
        half = jnp.linalg.norm(sv) <= tol * bnorm
        x1, r1 = jnp.where(half, x + alpha1 * p1, x1), jnp.where(half, sv, r1)
        ok = jnp.isfinite(jnp.linalg.norm(x1)) & jnp.isfinite(jnp.linalg.norm(r1)) & (rho_new != 0)
        keep = lambda new, old: jnp.where(ok, new, old)  # noqa: E731
        return (
            keep(x1, x),
            keep(r1, r),
            keep(rhat, r),
            keep(rho_new, one),
            keep(alpha1, one),
            keep(omega1, one),
            keep(v1, z),
            keep(p1, z),
            k + 1,
        )

    z = jnp.zeros_like(b)
    one = jnp.array(1.0, b.dtype)
    x0 = jnp.zeros_like(b)
    state = (x0, b - matvec(x0), b, one, one, one, z, z, 0)
    x, *_, k = jax.lax.while_loop(cond, body, state)
    return (x, k) if return_iters else x


def _gated(solve, who: str, side: str):
    """Wrap a ``(mv, rhs) -> x`` solve so its result is residual-checked before it is returned.

    ``custom_linear_solve`` calls ``solve`` with ``A`` and ``transpose_solve`` with ``A^T``, so
    wrapping the two SEPARATELY (rather than counting calls on one shared wrapper) is what makes the
    side label exact -- the same routine serves both, and a Newton march calls the forward one many
    times. The transpose is the case that matters: nothing checked it before, BiCGStab can break down
    on ``A^T`` while converging on ``A`` -- measured 5.5e+26 against 2.9e-05 on one 2-D Poisson
    operator -- and the last iterate then came back as a perfectly plausible gradient."""
    from .solver_api import residual_gate

    return lambda mv, rhs: residual_gate(mv, rhs, solve(mv, rhs), who, side=side)


def _gated_direct(J, rhs, solve, who: str, side: str):
    """:func:`_gated` for an ASSEMBLED tangent: check ``J x = rhs`` with the matrix in hand."""
    from .solver_api import residual_gate

    return residual_gate(lambda v: J @ v, rhs, solve(J, rhs), who, side=side)


def _linsolve(matvec, b, *, tol, maxit, gate_forward=True):
    """Transposable black-box linear solve: BiCGStab forward, BiCGStab on ``J^T`` for the
    reverse rule (via ``custom_linear_solve``) -- so it never differentiates the loop.

    ``gate_forward=False`` for the solve that produces a NEWTON STEP: see :func:`_step_and_tangent`.
    The transpose is gated either way -- it is only ever a gradient."""
    from .solver_api import record_iterations

    who = "the newton_krylov inner BiCGStab"

    def solve(mv, rhs, _side="forward"):
        x, k = bicgstab(mv, rhs, tol=tol, maxit=maxit, return_iters=True)
        record_iterations(k, who, side=_side)  # one per Newton step: the count fem.stats reports (#104)
        return x

    fwd = _gated(solve, who, "forward") if gate_forward else solve
    rescued = lambda mv, rhs: _with_gmres_rescue(mv, rhs, solve(mv, rhs, "transpose"), tol=tol)
    return jax.lax.custom_linear_solve(matvec, b, fwd, transpose_solve=_gated(rescued, who, "transpose"))


def _with_gmres_rescue(mv, rhs, x, *, tol):
    """``x`` if it solves ``mv(x) = rhs`` to ``tol`` (true residual), else a GMRES re-solve.

    Only the TRANSPOSE (adjoint) solve takes this path. BiCGStab can break down on ``Aᵀ`` while converging on
    ``A``: on an FDM time step, whose algebraic boundary rows make the operator non-symmetric, it returned a
    NaN, and a crux inverse for a diffusivity died on it. GMRES has no breakdown division. The forward
    solve keeps plain BiCGStab, so a march that is not being differentiated pays nothing."""
    eps = float(jnp.finfo(rhs.dtype).eps)
    rel = jnp.linalg.norm(mv(x) - rhs) / jnp.maximum(jnp.linalg.norm(rhs), eps)
    return jax.lax.cond(
        rel < jnp.maximum(10.0 * tol, 1e4 * eps),  # `tol` may be a traced forcing term
        lambda: x,
        lambda: _scaled_gmres(mv, rhs, tol=tol, atol=0.0, restart=30)[0],
    )


def _step_and_tangent(linear_solve, who, *, tol, maxit):
    """Build the two inner solves a Newton driver needs, which differ only in whether the FORWARD
    residual is gated.  Returns ``(step, tangent)``.

    One solver serves two call sites with two different contracts, and gating both was wrong:

    * as a **Newton step** it is inexact *by design*.  That is what inexact Newton IS (Dembo,
      Eisenstat & Steihaug 1982): the inner solve is truncated on purpose and only has to produce a
      descent-ish direction, because the contract is on the OUTER residual, which
      ``_convergence_check`` already enforces at the end of the drive.  Gating it at ``1e-4`` refused
      solves that were converging perfectly well -- measured 1.2e-04 and 1.5e-04 against the gate on
      problems whose outer Newton then hit its 1e-08 tolerance.  It also misattributed: a diverged
      iterate makes the OPERATOR non-finite, so the gate blamed a user ``linear_solve`` that was an
      exact 1x1 divide and advised a preconditioner for a problem that needed a line search.
    * as ``custom_root``'s **tangent/adjoint** it IS the gradient, with nothing downstream to catch
      it.  That is the hole this firewall exists to close, and it stays closed on both sides.

    This is the same distinction :func:`~jno.utils.solver.solver_api.gate_suspended` already draws for
    a preconditioner application -- a property of the CALL, not of the solver."""
    if linear_solve is None:
        return (
            lambda mv, rhs: _linsolve(mv, rhs, tol=tol, maxit=maxit, gate_forward=False),
            lambda mv, rhs: _linsolve(mv, rhs, tol=tol, maxit=maxit, gate_forward=True),
        )
    rev = _gated(linear_solve, who, "transpose")
    step = lambda mv, rhs: jax.lax.custom_linear_solve(mv, rhs, linear_solve, transpose_solve=rev)
    fwd = _gated(linear_solve, who, "forward")
    tangent = lambda mv, rhs: jax.lax.custom_linear_solve(mv, rhs, fwd, transpose_solve=rev)
    return step, tangent


def _anderson_solve(plain, f, x0, *, m, rtol, atol, max_steps, ls_c, ls_max):
    """Safeguarded **Anderson acceleration** (type II; Walker & Ni, SIAM J. Numer. Anal. 49(4), 2011, Alg. AA)
    of the fixed-point iteration ``x <- plain(x, f(x))`` -- the loop body of a ``custom_root`` ``solve``.

    With ``g(x) = plain(x) - x`` and the last ``m`` differences ``dX``, ``dG`` of iterates and of ``g``, the
    accelerated point is ``x + g - (dX + dG) gamma`` with ``gamma = argmin ||g - dG gamma||`` (a thin QR of
    the ``n x m`` history, then an ``m x m`` least squares that tolerates the zero columns of the first ``m``
    steps). It is taken when it decreases the residual (the ``_armijo`` test); otherwise the step retreats
    through ``_retreat`` toward the PLAIN iterate, which is what the unaccelerated driver would have done
    -- so the acceleration can make an iteration faster, never worse.

    Fixed shapes (``2 m n`` of history), so it runs under ``jit``/``vmap``/``scan``. Returns
    ``(x, (steps, ||r_end||, ||r0||))`` like the drivers' plain loops.
    """
    dtype = x0.dtype
    r_start = f(x0)
    r0n = jnp.linalg.norm(r_start)
    n = x0.shape[0]

    def cond(state):
        _x, r, k = state[:3]
        return (jnp.linalg.norm(r) > atol + rtol * r0n) & (k < max_steps)

    def body(state):
        x, r, k, dX, dG, x_prev, g_prev = state
        u_plain = plain(x, r)
        g = u_plain - x
        # Row-major history (m, n): column `(k-1) % m` holds the newest difference; order is irrelevant to
        # the least-squares problem. Step 0 has no difference yet and writes nothing.
        col = (k - 1) % m
        have = k > 0
        dX = dX.at[col].set(jnp.where(have, x - x_prev, dX[col]))
        dG = dG.at[col].set(jnp.where(have, g - g_prev, dG[col]))
        q, rr = jnp.linalg.qr(dG.T)  # (n, m), (m, m)
        gamma = jnp.linalg.lstsq(rr, q.T @ g)[0]  # rank-tolerant: an all-zero history gives gamma = 0
        u_aa = x + g - (dX + dG).T @ gamma
        rn = jnp.linalg.norm(r)
        r_aa = f(u_aa)
        # The full extrapolation first, on the residual already in hand (NaN-safe: rejected if not finite).
        ok = _armijo_ok(jnp.linalg.norm(r_aa), rn, 1.0, ls_c=ls_c)

        def _retreat_to_plain():
            step = u_aa - u_plain
            t = _retreat(_armijo(f, u_plain, step, rn, ls_c=ls_c), hi=0.5, lo=0.0, max_halvings=ls_max, dtype=dtype)
            u = u_plain + t * step
            return u, f(u)

        x_new, r_new = jax.lax.cond(ok, lambda: (u_aa, r_aa), _retreat_to_plain)
        return x_new, r_new, k + 1, dX, dG, x, g

    zeros = jnp.zeros((m, n), dtype)
    x, r, k, *_ = jax.lax.while_loop(cond, body, (x0, r_start, 0, zeros, zeros, x0, jnp.zeros_like(x0)))
    return x, (k.astype(r0n.dtype), jnp.linalg.norm(r), r0n)


def _check_anderson(anderson):
    if isinstance(anderson, bool) or not isinstance(anderson, int) or anderson < 0:
        raise ValueError(f"anderson={anderson!r}: the Anderson history depth must be an int >= 0 (0 = off; 3-10 is usual).")
    return anderson


class _DiagMatvec:
    """A matvec ``v -> J v`` that also carries ``diag_fn`` (``() -> diag J``), for a composed preconditioner
    on the matrix-free Newton: :func:`~jno.utils.solver.solver_api.compose_nonlinear_solve_fn` hands it to
    ``LinearOperator.from_matvec(..., diag_fn=)``, which is what ``jno.precond.jacobi()`` reads."""

    def __init__(self, mv, diag_fn, sem_fn=None):
        self._mv, self.diag_fn = mv, diag_fn
        self.sem_fn = sem_fn  # the spectral-element preconditioners' data at this iterate (sem_precond.py)

    def __call__(self, v):
        return self._mv(v)


def _jacobi_bicgstab(mv, b, d, *, tol, maxit, raw=False):
    """Jacobi-preconditioned BiCGStab on a matvec, from an assembled diagonal ``d`` (traced ``tol`` allowed).

    Wrapped in ``custom_linear_solve`` with the same solve as transpose (``J^T`` has the same diagonal), unless
    ``raw``: then it is the bare iteration, for a caller that does its own wrapping."""
    from .krylov import bicgstab_counted
    from .solver_api import record_iterations

    dinv = 1.0 / jnp.where(d != 0, d, 1.0)

    def solve(m, rhs):
        x, k, broke = bicgstab_counted(m, rhs, tol=tol, atol=0.0, maxiter=int(maxit), M=lambda v: dinv * v)
        record_iterations(k, "the newton_krylov inner Jacobi-BiCGStab", broke=broke)
        return x

    return solve(mv, b) if raw else jax.lax.custom_linear_solve(mv, b, solve, transpose_solve=solve)


_CLOSURE_CONVERT_WARNED = [False]


def _releases_closure_conversions(fn):
    """Run the Newton driver ``fn``, then drop JAX's memo of the closure conversions it asked for.

    ``jax.lax.custom_root`` and ``jax.closure_convert`` memoise their result in a cache keyed STRONGLY on the
    residual function, with the constants it captured as the value (4096 entries). Every build of a problem
    brings a fresh residual closure, so the cache kept each finished problem -- its mesh, its element kernels
    and the constants of its traced residual -- alive for the life of the process (measured: ~16 MB per build
    of a small transient problem, in a loop of 45 builds). The memo only pays when the same function object
    is converted twice; the drivers convert once per call, so the entries are dropped as soon as the driver
    has built its trace. JAX offers no public handle on this cache: if it is not found (a JAX release that
    renamed it) the growth returns, and a warning says so once."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                from jax._src.custom_derivatives import _closure_convert_for_avals

                _closure_convert_for_avals.cache_clear()
            except (ImportError, AttributeError):
                if not _CLOSURE_CONVERT_WARNED[0]:
                    _CLOSURE_CONVERT_WARNED[0] = True
                    warnings.warn(
                        "jno: this JAX release has no jax._src.custom_derivatives._closure_convert_for_avals cache to "
                        "release, so every nonlinear solve built in this process stays in memory (JAX keeps its "
                        "residual closure); report it to the jNO developers.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

    return wrapper


@_releases_closure_conversions
def newton_krylov(
    residual_fn,
    u0,
    *,
    rtol=1e-8,
    atol=1e-8,
    max_steps=100,
    inner_tol=1e-10,
    inner_maxit=2000,
    linear_solve=None,
    damping=1.0,
    line_search=False,
    ls_max=25,
    ls_c=1e-4,
    anderson=0,
    jacobian_diag=None,
    stall=None,
    jacobian_sem=None,
):
    """Root-find ``residual_fn(u) = 0`` from guess ``u0``; differentiable w.r.t. any value
    ``residual_fn`` closes over. Drop-in for the ``(residual_fn, u0) -> u`` solver contract.

    ``linear_solve`` overrides the inner matrix-free solve: a ``(matvec, rhs) -> x`` callable
    (e.g. adapted from a ``jno.solve`` Krylov solver); it serves both the Newton step and the
    implicit-diff tangent solve. Default: BiCGStab wrapped in ``custom_linear_solve``.

    ``damping`` scales each update ``u += damping * delta`` (0 < damping <= 1): a fixed
    relaxation that trades steps for robustness on strongly nonlinear residuals. With
    ``jno.lag``-frozen coefficients in the residual the linearization is the *Picard* operator
    and this loop is the damped Picard iteration (see :func:`jno.solve.picard`).

    ``line_search`` enables adaptive backtracking (a residual-norm Armijo globalization) on top of
    the fixed ``damping``: each step tries ``alpha = damping`` and halves it (up to ``ls_max``
    times) until ``||f(u + alpha*delta)|| <= (1 - ls_c*alpha)*||f(u)||``. Fixed damping alone can
    overshoot and diverge on stiff residuals (e.g. a rigid-plastic cold start where the effective
    viscosity spans several orders of magnitude); backtracking finds a safe step automatically, so
    the same driver converges without hand-tuning ``damping``. Off by default (behaviour unchanged).
    The line search is a bounded ``jax.lax.while_loop`` -- differentiability is untouched, since the
    implicit-diff tangent solve depends only on the converged root, not the path taken to it.

    ``jacobian_diag`` (``u -> diag J(u)``, the assembler's diagonal-only pass) preconditions the inner solve
    without assembling the tangent: the default inner solve becomes Jacobi-BiCGStab, and a composed
    ``precond=jno.precond.jacobi()`` finds the diagonal on its operator. Each Newton step uses the diagonal
    at its own iterate; the implicit-diff tangent solve uses the one at ``u0`` (a preconditioner changes how
    fast a solve converges, never what it converges to). Each step is solved only to the Eisenstat-Walker
    forcing term, as in :func:`newton_direct`, when the inner solve takes a per-call tolerance.

    ``stall=N`` stops the loop once N steps in a row have not brought the residual 1% below its best, and
    raises saying it stalled (see :func:`jno.solve.newton`). Not with ``anderson``.

    ``jacobian_sem`` (``u -> SemData``) hands a composed ``jno.precond.fdm_schwarz()`` / ``pmg()`` the
    spectral-element data of the tangent at each iterate (``jno.fem(matrix_free=True)``, ``sem_precond.py``)."""
    stall = _stall_check(stall)
    if stall is not None and anderson:
        raise ValueError("newton_krylov(stall=..., anderson=...): the stall watch is not wired into the Anderson loop.")
    # residual functions can hand back a plain numpy array for concrete inputs; coerce so the
    # jax.lax.custom_root primitive only ever sees JAX values.
    f0 = lambda u: jnp.asarray(residual_fn(u)).reshape(-1)
    u0 = jnp.asarray(u0).reshape(-1)
    # The inner solve serves BOTH the Newton step AND ``custom_root``'s implicit-diff
    # tangent/adjoint solve (``tangent_solve`` below), so it must be reverse-transposable. The
    # default ``_linsolve`` already wraps BiCGStab in ``custom_linear_solve`` with a transpose rule.
    # A slot solver (e.g. ``jno.solve.gmres``) is a *raw* Krylov call with no transpose rule of its
    # own; used as ``tangent_solve`` unwrapped, it differentiates in isolation (steady) but breaks when
    # such solves are *chained* -- e.g. a transient time-march of Newton steps -- because JAX then tries
    # to transpose its ``custom_linear_solve`` w.r.t. the operator and raises NotImplementedError. So we
    # firewall the slot the same way: wrap it in ``custom_linear_solve`` with an explicit transpose
    # solve that runs the *same* solver on ``A^T`` (custom_linear_solve hands ``transpose_solve`` the
    # transposed matvec). This makes the adjoint well-defined for every inner solver, not just the
    # default -- the fix is at the single point where transposability is actually required.
    inner_step, inner_tangent = _step_and_tangent(
        linear_solve, "the newton_krylov inner linear_solve slot", tol=inner_tol, maxit=inner_maxit
    )

    line_search = check_newton_line_search(line_search, "newton_krylov")
    one = _ONE_STEP[0]  # the march's step predictor: one near-exact step (see `_ONE_STEP`)
    max_steps = 1 if one else max_steps

    def _backtrack(f, u, delta, rn, r0=None):
        """The step length along ``delta``: see :func:`_step_length`."""
        return _step_length(f, u, delta, rn, line_search=line_search, damping=damping, ls_c=ls_c, ls_max=ls_max, r0=r0)

    anderson = _check_anderson(anderson)

    from .solver_api import gate_suspended

    accepts = linear_solve is None or bool(getattr(linear_solve, "accepts_rtol", False))
    forcing = _FORCING[0] and not _LINEAR_FORM[0] and accepts

    def _solve_at(u, jvp, rhs, eta=None):
        """One Newton step's linear solve, preconditioned by ``diag J(u)`` when the assembler provides it."""
        if jacobian_diag is None and eta is None:
            return inner_step(jvp, rhs)
        if linear_solve is None:
            tol = inner_tol if eta is None else eta
            if jacobian_diag is None:
                return _linsolve(jvp, rhs, tol=tol, maxit=inner_maxit, gate_forward=False)
            return _jacobi_bicgstab(jvp, rhs, jacobian_diag(u), tol=tol, maxit=inner_maxit)
        dfn = None if jacobian_diag is None else (lambda: jacobian_diag(u))
        kw = {} if eta is None else {"rtol": eta}
        sfn = None if jacobian_sem is None else (lambda: jacobian_sem(u))
        lin = lambda mv, b: linear_solve(_DiagMatvec(mv, dfn, sfn), b, **kw)  # noqa: E731
        return jax.lax.custom_linear_solve(jvp, rhs, lin, transpose_solve=lin)

    def _update(f, u, eta=None):
        ru, jvp = jax.linearize(f, u)  # ru = f(u); jvp(v) = J @ v, reused across inner iters
        delta = _solve_at(u, jvp, -ru, eta)
        alpha = _backtrack(f, u, delta, jnp.linalg.norm(ru), ru) if line_search else damping
        return u + alpha * delta

    def solve(f, x0):
        if anderson:
            return _anderson_solve(
                lambda u, _r: _update(f, u), f, x0, m=anderson, rtol=rtol, atol=atol, max_steps=max_steps,
                ls_c=ls_c, ls_max=ls_max,
            )  # fmt: skip
        r_start = f(x0)
        r0n = jnp.linalg.norm(r_start)

        def cond(state):
            _, r, k = state[:3]
            go = (jnp.linalg.norm(r) > atol + rtol * r0n) & (k < max_steps)
            return go if stall is None else go & (state[-1] < stall)

        def body(state):
            u, r, k, rn_prev, eta_prev, best, since = state
            rn = jnp.linalg.norm(r)
            eta = None
            if forcing:  # inexact Newton, as in `newton_direct`
                eta = _ew_forcing(rn, rn_prev, eta_prev, k, atol + rtol * r0n)
                eta = jnp.asarray(_ONE_STEP_FORCING, rn.dtype) if one else eta
            with gate_suspended(record=True):  # inexact by design; the outer residual is the contract
                u = _update(f, u, eta)
            r_new = f(u)
            eta_out = jnp.asarray(eta_prev if eta is None else eta, rn.dtype)
            if beacon.active():  # nothing is traced unless the solve has log=
                rn_new, target = jnp.linalg.norm(r_new), atol + rtol * r0n
                last = (rn_new <= target) | (k + 1 >= max_steps)
                beacon.emit("newton", k + 1, rn_new, target, eta_out, step=k + 1, last=last)
            return (u, r_new, k + 1, rn, eta_out, *_stall_step(jnp.linalg.norm(r_new), best, since))

        init = (x0, r_start, 0, r0n, jnp.asarray(_EW_ETA0, r0n.dtype), r0n, jnp.asarray(0, jnp.int32))
        u, r, k, *_ = jax.lax.while_loop(cond, body, init)
        # Diagnostics ride out of custom_root as AUX (never differentiated): the step count for
        # `fem.stats`, and the two norms the convergence check would otherwise re-evaluate.
        # The count as a FLOAT: custom_root's JVP gives integer aux an int zero tangent, not float0, and
        # then rejects it ("Custom JVP rule must produce primal and tangent outputs ... expecting float0").
        return u, (k.astype(r0n.dtype), jnp.linalg.norm(r), r0n)

    if jacobian_diag is None:
        tangent_solve = lambda g, y: inner_tangent(g, y)
    elif linear_solve is None:
        # Jacobi-BiCGStab at the start iterate, gated: this solve IS the gradient
        from .solver_api import residual_gate

        _d0 = lambda: jacobian_diag(u0)  # noqa: E731

        def tangent_solve(g, y):
            def _s(mv, b):
                x = _jacobi_bicgstab(mv, b, _d0(), tol=inner_tol, maxit=inner_maxit, raw=True)
                return residual_gate(mv, b, x, "the newton_krylov inner Jacobi-BiCGStab", side="transpose")

            return jax.lax.custom_linear_solve(g, y, _s, transpose_solve=_s)
    else:
        # the slot solver, handed the diagonal INSIDE the callbacks: `custom_linear_solve` passes them its own
        # matvec, so a diagonal attached to `g` itself would not reach them
        _d0 = lambda: jacobian_diag(u0)  # noqa: E731
        _who = "the newton_krylov inner linear_solve slot"
        _s0 = None if jacobian_sem is None else (lambda: jacobian_sem(u0))
        _lin0 = lambda mv, b: linear_solve(_DiagMatvec(mv, _d0, _s0), b)  # noqa: E731
        tangent_solve = lambda g, y: jax.lax.custom_linear_solve(  # noqa: E731
            g, y, _gated(_lin0, _who, "forward"), transpose_solve=_gated(_lin0, _who, "transpose")
        )
    root, (steps, rn, r0n) = jax.lax.custom_root(f0, u0, solve, tangent_solve, has_aux=True)
    # Checked OUTSIDE custom_root: everything inside `solve` is traced, so an in-loop guard could
    # never concretise. Here `root` is concrete whenever the caller was eager, which is exactly when
    # the check can do any good.
    return _convergence_check(
        f0,
        u0,
        root,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        who="newton_krylov",
        steps=steps,
        norms=(rn, r0n),
        stall=stall,
    )


def assembled_krylov_solve(tol=1e-10, maxit=2000):
    """``(J, b) -> x``: Jacobi-preconditioned BiCGStab on an ASSEMBLED tangent -- the same iteration as the
    steady default (:func:`jno._fem._bicgstab_jacobi`), so ``J`` is applied in the storage measured fastest
    for it (CSR or split COO) and the Jacobi diagonal comes from the assembled entries. Transposable, as
    :func:`newton_direct`'s implicit-diff tangent requires (``J.T`` is a BCOO too).

    The answer is VERIFIED and re-solved with Jacobi-GMRES when its residual is not small, as the linear
    step default does (:func:`backend_blocks._default_step_solve`, which documents the failure). BiCGStab
    breaks down on non-symmetric tangents -- a coupled first-order system with a velocity identity,
    ``u.t - w = 0`` -- and exits at a large residual or NaN without a signal; inside Newton that step then
    diverged the march (measured: residual 6e+90 at the second step, where matrix-free Newton, sparse LU
    and GMRES all converge to the same trajectory). The check is one SpMV per solve; a healthy solve never
    pays for the GMRES."""

    def solve(J, b, rtol=None):
        """``rtol`` (traced allowed) overrides ``tol`` for this solve -- an inexact-Newton forcing term."""
        from ..._fem import _bicgstab_jacobi
        from .krylov import bicgstab_counted
        from .krylov import gmres as _scaled_gmres
        from .linear import jacobi, sparse_matvec
        from .solver_api import record_iterations

        b = jnp.asarray(b).reshape(-1)
        if rtol is None:
            tol_ = float(tol)
            x, k, broke = _bicgstab_jacobi(J, b, tol_, int(maxit))
        else:  # a traced forcing term cannot be the compiled helper's STATIC tolerance; same iteration
            tol_ = rtol
            x, k, broke = bicgstab_counted(sparse_matvec(J), b, tol=tol_, atol=0.0, maxiter=int(maxit), M=jacobi(J))
        record_iterations(k, "assembled_krylov_solve (Jacobi BiCGStab)", broke=broke)
        mv = sparse_matvec(J)
        eps = float(jnp.finfo(b.dtype).eps)
        r_rel = jnp.linalg.norm(mv(x) - b) / jnp.maximum(jnp.linalg.norm(b), eps)
        ktol = jnp.maximum(tol_, 100.0 * eps)
        # A solve asked for less is judged against what it was asked for: a BiCGStab that broke down still
        # misses that by orders of magnitude, while the GMRES rescue is not paid by every loose solve.
        return jax.lax.cond(
            r_rel < jnp.maximum(jnp.maximum(1e-9, 10.0 * tol_), 1e4 * eps),
            lambda: x,
            lambda: _scaled_gmres(mv, b, tol=ktol, atol=0.0, restart=min(int(b.shape[0]), 40), M=jacobi(J))[0],
        )

    solve.accepts_rtol = True
    return solve


def newton_default(
    residual_fn, u0, *, jacobian=None, inner_tol=1e-10, inner_maxit=2000, reuse=False, tangent0=None, info=None, **kw
):  # fmt: skip
    """jNO's default Newton: on the ASSEMBLED tangent whenever the assembler provides one, else matrix-free.

    With ``jacobian`` (a callable ``u -> BCOO``, the assembler's tangent): each step assembles ``J(u)`` and
    solves it with Jacobi-BiCGStab (:func:`assembled_krylov_solve`) -- one SpMV per inner iteration instead
    of two Jacobian-vector products through the element loop. Measured on a 3-D P1
    ``-div((1+u^2) grad u)`` problem (RTX 3070, 4 Newton steps, same root to 2e-16): 516 -> 206 ms at
    10k DOF, 1133 -> 428 ms at 29k, 4025 -> 1181 ms at 87k (2.3-3.4x). Without one (a residual-only
    problem) it is :func:`newton_krylov`, the previous default. Differentiable either way (implicit
    diff through ``custom_root``).

    ``reuse`` / ``tangent0`` / ``info`` are :func:`newton_direct`'s (lagged tangent, carried across calls;
    the solve's own residual norms); without an assembled tangent there is none to keep and ``info`` stays
    empty."""
    if jacobian is not None and not getattr(jacobian, "matrix_free", False):
        return newton_direct(
            residual_fn, jacobian, u0, linear_solve=assembled_krylov_solve(inner_tol, inner_maxit), reuse=reuse,
            tangent0=tangent0, info=info, **kw,
        )  # fmt: skip
    # No tangent, or one that must not be assembled (``jno.fem(matrix_free=True)``): JVPs, preconditioned by the
    # assembler's diagonal-only pass when it has one.
    jdiag = getattr(jacobian, "diag", None) if jacobian is not None else None
    return newton_krylov(residual_fn, u0, inner_tol=inner_tol, inner_maxit=inner_maxit, jacobian_diag=jdiag, **kw)


#: The inexact-Newton forcing floor on a KEPT tangent (``newton_direct(reuse=True)``): the inner Krylov
#: solve stops at this relative residual unless the outer target needs more. A carried tangent measured
#: ~1e-3 contraction per step on the flows that motivated it; 1e-2 and 1e-4 ran within noise of it there.
_CHORD_FORCING_FLOOR = 1e-3

#: Internal A/B switch (tests): ``[False]`` solves every fresh-tangent Newton step's linear system to the
#: slot's own tolerance instead of the Eisenstat-Walker forcing term (see ``newton_direct``).
_FORCING = [True]
#: Set by ``fem.solve`` for the duration of a solve whose residual is LINEAR in the unknown (a linear form
#: marched for its step history): one exact Newton step solves it, and forcing would take ~4 assemblies.
_LINEAR_FORM = [False]


@contextlib.contextmanager
def exact_steps():
    """Solve every Newton step's linear system to the slot's own tolerance while inside, without forcing.

    For loops that compare successive solves of the same step (the contact rounds): a forced root is
    only as good as ``atol + rtol ||r0||``, so two solves differ by that much, and where the solution is
    near zero -- a load path's first step -- that difference is all of ``|du|/|u|`` and the rounds never
    agree. Read when the driver is traced; the compiled-solve cache is keyed on it.
    """
    prev = _FORCING[0]
    _FORCING[0] = False
    try:
        yield
    finally:
        _FORCING[0] = prev


#: Set by the load-path march around its step PREDICTOR (``dirichlet_lift_start``'s affine model): ONE Newton
#: step and stop. The predictor is only a start; iterating it to the outer tolerance took ~8 forced Krylov solves
#: per load step (a direct solve is exact in one anyway). Read when the driver is traced, like ``_FORCING``.
_ONE_STEP = [False]
#: The forcing term of that one step on an iterative solve: a near-exact predictor. Solved only to the usual
#: first forcing term (0.1), the per-step Newton after it needed MORE steps on a heated plastic bar than from no
#: predictor at all; iterated to the outer tolerance, it cost ~8 solves.
_ONE_STEP_FORCING = 1e-3


@contextlib.contextmanager
def one_step():
    """Every Newton driver traced inside takes one step and stops (see ``_ONE_STEP``)."""
    prev = _ONE_STEP[0]
    _ONE_STEP[0] = True
    try:
        yield
    finally:
        _ONE_STEP[0] = prev


#: Eisenstat & Walker (SIAM J. Sci. Comput. 17 (1996) 16), choice 2: eta_k = GAMMA (||r_k||/||r_k-1||)^ALPHA,
#: safeguarded by GAMMA eta_k-1^ALPHA when that is larger than 0.1, started at ETA_0, never above ETA_MAX.
_EW_GAMMA, _EW_ALPHA, _EW_ETA0, _EW_ETA_MAX = 0.9, 2.0, 0.1, 0.1


def _ew_forcing(rn, rn_prev, eta_prev, k, target):
    """The forcing term of step ``k``: Eisenstat-Walker choice 2 with its safeguard, never tighter than half
    the outer ``target`` over the current residual (the last step need not out-solve the bound the loop
    stops on), never above ``_EW_ETA_MAX``."""
    ew = _EW_GAMMA * (rn / jnp.maximum(rn_prev, 1e-300)) ** _EW_ALPHA
    safe = _EW_GAMMA * eta_prev**_EW_ALPHA
    ew = jnp.where(k == 0, _EW_ETA0, jnp.where(safe > 0.1, jnp.maximum(ew, safe), ew))
    return jnp.clip(jnp.maximum(ew, 0.5 * target / jnp.maximum(rn, 1e-300)), 0.0, _EW_ETA_MAX)


@_releases_closure_conversions
def newton_direct(
    residual_fn,
    jacobian_fn,
    u0,
    *,
    rtol=1e-8,
    atol=1e-8,
    max_steps=100,
    damping=1.0,
    line_search=False,
    ls_max=25,
    ls_c=1e-4,
    linear_solve=None,
    reuse=False,
    tangent0=None,
    info=None,
    stall=None,
    ptc=None,
):
    """Root-find ``residual_fn(u) = 0`` with a **sparse-direct** Newton: each step solves against the
    ASSEMBLED Jacobian ``jacobian_fn(u)`` (a ``jax.experimental.sparse.BCOO``) instead of the
    matrix-free Krylov inner solve of :func:`newton_krylov`. A direct factorization is
    robust on **indefinite / ill-conditioned** systems -- Taylor-Hood velocity/pressure saddles, stiff
    phase-change (Carman-Kozeny) drag -- where BiCGStab stalls (no saddle-point preconditioner).

    ``linear_solve`` is an ``(A, b) -> x`` callable over the ASSEMBLED tangent -- the composed
    ``linear=``/``precond=`` slots. Default: ``sparse_lu_solve``. Without it the driver hardcoded
    cuSolver, so ``fem.solve(nonlinear=newton(direct=True), linear=lu(backend="host"))`` silently
    ignored the placement it was asked for -- and this is the one path where that choice decides
    whether the problem runs at all, cuSolver being the ceiling on exactly the saddle systems the
    direct Newton exists for.

    **This is the path ``lu(backend="cudss")`` was worth adding for.** A Newton step changes the
    tangent's VALUES and holds its SPARSITY fixed, which is exactly the split cuDSS exposes and the
    one host SuperLU cannot: the symbolic plan is computed once and every subsequent step pays only
    the numeric factorization (measured 64.7x per step against ``backend="host"`` at n=64,000).

    Differentiable w.r.t. anything ``residual_fn`` closes over: the forward Newton runs to the root
    un-differentiated, then ``jax.lax.custom_root`` provides the implicit-function-theorem gradient via a
    **direct, transposable** tangent solve on the Jacobian assembled at the root (so the reverse pass
    solves ``Jᵀ`` directly too, not with a stalling Krylov). That transpose is the one requirement on a
    supplied ``linear_solve``: it is called on ``Jᵀ`` as well as ``J``. ``jacobian_fn(u)`` must return the
    assembled Jacobian of ``residual_fn`` at ``u``. ``damping`` / ``line_search`` as in
    :func:`newton_krylov`.

    ``reuse=True`` is **lagged-Jacobian Newton**: keep the last tangent and step against it again
    until it stops paying, instead of assembling and factorizing a new one every step. The rule is
    adaptive, with no knob -- after a step taken on a REUSED tangent, the contraction
    ``theta = ||r_new|| / ||r_old||`` decides:

        theta < 1/2        keep the tangent (it still contracts well)
        1/2 <= theta < 1   accept the step, refresh the tangent for the next one
        theta >= 1 or NaN  REJECT the step (the iterate does not move) and refresh

    so a stale tangent can cost at most one wasted solve, never a divergence the fresh Newton would
    not have made. A step on a FRESH tangent is always accepted, exactly as with ``reuse=False``, and
    the next step tries reusing it. Chord/Shamanskii Newton with this kind of contraction test is
    classical (Kelley, *Solving Nonlinear Equations with Newton's Method*, SIAM 2003, sections 1.5 and
    2.4 on the chord and Shamanskii methods); the threshold 1/2 is the usual "the tangent is still
    worth a linear-rate step" choice, not a tuned value.

    The saving is a FACTORIZATION, and it is only real where the linear backend keeps one: the
    ``lu(backend="cudss" | "pardiso")`` caches and ``lu(backend="host", reuse=True)`` all key the
    numeric factorization on the matrix values, so handing them the same tangent again is a solve,
    not a refactorization. ``backend="device"`` (JAX ``spsolve``) refactorizes on every call whatever
    it is given; reuse then still skips the ASSEMBLY but not the factorization. The trade is honest:
    more (cheap) steps for fewer (expensive) factorizations -- worth it where a factorization costs
    many residual evaluations, i.e. a large 3-D saddle; on a small problem it can be slower. The
    count is reported as ``fem.stats["nonlinear"]["factorizations"]``. Convergence and the gradient
    are unaffected: the loop still stops on the true residual, and the implicit gradient uses a fresh
    tangent at the root.

    ``tangent0 = (J, valid)`` (with ``reuse=True``) starts from a tangent the CALLER kept -- a time march
    carrying the last step's tangent into the next -- treated as a reused one: the contraction rule above
    decides whether it still serves. ``valid=False`` (a traced flag) assembles a fresh one instead.
    ``info`` (a dict) receives ``"norms"`` -- ``(||r(root)||, ||r(u0)||)``, which a time march reports per
    step instead of evaluating the residual twice more -- and, with ``reuse=True``, ``"tangent"``: the last
    tangent, gradient-free, for the caller to carry. A carried tangent is never part of the answer or of
    its gradient (the implicit gradient re-assembles at the root).

    ``stall=N`` stops the loop once N steps in a row have not brought the residual 1% below its best, and
    raises saying it stalled (see :func:`jno.solve.newton`); a step rejected on a stale tangent counts as one.

    ``ptc=dtau0`` (> 0) is **pseudo-transient continuation**: each step solves ``(V / dtau_k + J) delta = -r``
    with ``V = |diag J|``, starting at ``dtau0``; an accepted step grows ``dtau`` by the residual's fall (switched
    evolution relaxation; Kelley & Keyes, SIAM J. Numer. Anal. 35(2), 1998, Sec. 2; Mulder & van Leer 1985), at
    least ``PTC_GROW_MIN`` and at most ``PTC_GROW``, and a step that does not lower the residual is rejected with ``dtau / PTC_SHRINK``. See
    :func:`jno.solve.newton`.
    Not with ``reuse=True`` (the shifted tangent changes every step)."""
    stall = _stall_check(stall)
    ptc = _ptc_check(ptc)
    if ptc is not None and reuse:
        raise ValueError(
            "newton_direct(ptc=...) shifts the tangent by a new pseudo-time step every step, so there is no "
            "tangent to reuse: drop reuse=True"
        )
    if linear_solve is None:
        from .linear import sparse_lu_solve

        linear_solve = sparse_lu_solve

    from .solver_api import gate_suspended

    f0 = lambda u: jnp.asarray(residual_fn(u)).reshape(-1)  # noqa: E731
    u0 = jnp.asarray(u0).reshape(-1)

    # The forward loop must carry no tangents: the gradient comes from `custom_root` below, never from
    # the loop. Closed over directly, the residual's parameters made `jax.grad` trace the loop, which it
    # cannot transpose ("Reverse-mode differentiation does not work for lax.while_loop"). `lu` got away
    # with it because those tangents were dead code; a Krylov slot's residual gate keeps them alive, so
    # every iterative `linear=` on this path was not differentiable.
    #
    # Each converted function is wrapped in ONE `jax.jit`, and every use below goes through it: the start
    # residual, the loop body, the line search, custom_root's residual and its tangent at the root. A bare
    # converted function re-binds its whole jaxpr at every call site; on a many-region form that replay
    # was most of the solve's trace. Through `jit` the repeats are trace-cache hits (same shapes, same
    # function), and the un-stopped constants keep custom_root's residual and tangent differentiable.
    f_c, f_consts0 = jax.closure_convert(f0, u0)
    J_c, J_consts0 = jax.closure_convert(jacobian_fn, u0)
    f_c, J_c = jax.jit(f_c, inline=True), jax.jit(J_c, inline=True)
    f_consts, J_consts = jax.lax.stop_gradient((f_consts0, J_consts0))
    f_fwd = lambda u: f_c(u, *f_consts)  # noqa: E731
    J_fwd = lambda u: J_c(u, *J_consts)  # noqa: E731
    f_root = lambda u: f_c(u, *f_consts0)  # noqa: E731
    J_root = lambda u: J_c(u, *J_consts0)  # noqa: E731

    line_search = check_newton_line_search(line_search, "newton_direct")
    one = _ONE_STEP[0]  # the march's step predictor: one near-exact step (see `_ONE_STEP`)
    max_steps = 1 if one else max_steps

    def _plain(J):
        """A BCOO tangent with its ordering flags cleared, so a carried tangent and a freshly assembled one
        always share a pytree structure (the flags are static metadata; lax.cond and while_loop
        refuse two structures). Clearing them only drops hints, never changes the matrix."""
        if isinstance(J, jsparse.BCOO) and (J.indices_sorted or J.unique_indices):
            return jsparse.BCOO((J.data, J.indices), shape=J.shape, indices_sorted=False, unique_indices=False)
        return J

    def _backtrack(u, delta, rn, r0=None):  # the same step-length rule newton_krylov uses (`_step_length`)
        return _step_length(f_fwd, u, delta, rn, line_search=line_search, damping=damping, ls_c=ls_c, ls_max=ls_max, r0=r0)

    def _step_tangent(u, dtau):
        """The tangent a step solves: J, or with ptc the pseudo-time shifted J + |diag J| / dtau."""
        J = J_fwd(u)
        return J if ptc is None else _ptc_shift(J, 1.0 / dtau)

    def _forward(x0):
        # ONE residual evaluation per step: the one taken at the new iterate is carried to the next step
        # (and to the convergence test) instead of being evaluated again. Every residual is a full pass
        # of the element loop; re-evaluating them cost ~3 residuals per tangent where 1 is needed.
        r_start = f_fwd(x0)
        r0n = jnp.linalg.norm(r_start)

        def cond(state):
            _u, r, k = state[:3]
            go = (jnp.linalg.norm(r) > atol + rtol * r0n) & (k < max_steps)
            return go if stall is None else go & (state[-1] < stall)

        forcing = _FORCING[0] and not _LINEAR_FORM[0] and getattr(linear_solve, "accepts_rtol", False)

        def body(state):
            u, r, k, rn_prev, eta_prev, dtau, best, since = state
            rn = jnp.linalg.norm(r)
            # The Newton STEP is not gated (see `_step_and_tangent`: the outer residual is the contract,
            # judged by `_convergence_check`); only custom_root's tangent below is. Gating it here also put a
            # host callback inside this while_loop, which JAX's rematerialisation cannot partially evaluate:
            # reverse mode through a checkpointed time march died on an AssertionError in its loop rules.
            # Iteration counts still record (only in an eager steady solve, never in a march).
            with gate_suspended(record=True):
                if forcing:
                    # INEXACT Newton: solve each step only as far as it pays. Eisenstat-Walker choice 2 tracks
                    # how fast the residual is falling, so the steps tighten as quadratic convergence sets in;
                    # never tighter than half the outer target over the current residual (the last step need
                    # not out-solve the bound the loop stops on). The loop still stops on the TRUE residual.
                    eta = _ew_forcing(rn, rn_prev, eta_prev, k, atol + rtol * r0n)
                    eta = jnp.asarray(_ONE_STEP_FORCING, rn.dtype) if one else eta
                    with linearized_at(u):
                        delta = linear_solve(_step_tangent(u, dtau), -r, rtol=eta)
                else:
                    eta = eta_prev
                    with linearized_at(u):
                        delta = linear_solve(_step_tangent(u, dtau), -r)  # solve of the assembled tangent
            alpha = _backtrack(u, delta, rn, r) if line_search else damping
            u_try = u + alpha * delta
            r_try = f_fwd(u_try)
            if ptc is None:
                u_new, r_new = u_try, r_try
            else:
                # PTC safeguard: a step that does not lower the residual (or is non-finite) is REJECTED -- the iterate
                # stays -- and dtau shrinks; an accepted one grows dtau by the residual's fall, at most PTC_GROW.
                # The FIRST step is always taken: it satisfies every linear constraint (a row with no time term, e.g.
                # continuity), and a constraint the start violates fixes its part of the step whatever dtau is, so a
                # smaller dtau would only make that step's residual larger, never smaller.
                rn_try = jnp.linalg.norm(r_try)
                accept = (rn_try < rn) | ((k == 0) & jnp.isfinite(rn_try))  # False for a NaN norm
                u_new, r_new = jnp.where(accept, u_try, u), jnp.where(accept, r_try, r)
                grow = jnp.clip(rn / jnp.maximum(rn_try, jnp.finfo(rn.dtype).tiny), PTC_GROW_MIN, PTC_GROW)
                dtau = jnp.where(accept, dtau * grow, dtau / PTC_SHRINK)
            if beacon.active():  # nothing is traced unless the solve has log=
                rn_new, target = jnp.linalg.norm(r_new), atol + rtol * r0n
                last = (rn_new <= target) | (k + 1 >= max_steps)
                beacon.emit("newton", k + 1, rn_new, target, eta, step=k + 1, last=last)
            return (
                u_new,
                r_new,
                k + 1,
                rn,
                jnp.asarray(eta, rn.dtype),
                dtau,
                *_stall_step(jnp.linalg.norm(r_new), best, since),
            )

        if not reuse:
            dtau0 = jnp.asarray(ptc if ptc is not None else 1.0, r0n.dtype)
            init = (x0, r_start, 0, r0n, jnp.asarray(_EW_ETA0, r0n.dtype), dtau0, r0n, jnp.asarray(0, jnp.int32))
            u, r, k, *_ = jax.lax.while_loop(cond, body, init)
            return u, k, k, jnp.linalg.norm(r), r0n, None  # a fresh tangent (one factorization) every step

        def body_reuse(state):
            # Lagged-Jacobian step: see the docstring for the rule. `J` is the tangent carried from
            # the last refresh; `fresh` says whether it was assembled at THIS iterate.
            u, r, k, J, fresh, nfact, best, since = state
            rn = jnp.linalg.norm(r)
            with gate_suspended(record=True):  # as in `body`: no gate callback inside the loop (reverse mode, remat)
                if getattr(linear_solve, "accepts_rtol", False):
                    # INEXACT Newton (Dembo, Eisenstat & Steihaug, SIAM J. Numer. Anal. 19 (1982) 400): a
                    # step on a kept tangent contracts the residual by its tangent's contraction, not by the
                    # accuracy of the linear solve, so solving far below it buys nothing. The forcing term
                    # tracks what this iteration needs -- half the outer target over the current residual --
                    # floored at _CHORD_FORCING_FLOOR, capped at 0.1. Measured on a 442k-DOF stabilised
                    # flow: 1200 -> 160 matvecs per step, 2.14 -> 1.49 s per step, same Newton count.
                    target = atol + rtol * r0n
                    eta = jnp.clip(0.5 * target / jnp.maximum(rn, 1e-300), _CHORD_FORCING_FLOOR, 0.1)
                    delta = linear_solve(J, -r, rtol=eta)
                else:
                    delta = linear_solve(J, -r)
            alpha = _backtrack(u, delta, rn, r) if line_search else damping
            u_try = u + alpha * delta
            r_try = f_fwd(u_try)
            theta = jnp.linalg.norm(r_try) / rn
            stale = jnp.logical_not(fresh)
            # NaN-safe by construction: `not (theta < x)` is True for a NaN contraction.
            reject = stale & jnp.logical_not(theta < 1.0)
            refresh = stale & jnp.logical_not(theta < 0.5)
            u_new = jnp.where(reject, u, u_try)
            r_new = jnp.where(reject, r, r_try)
            J_new = jax.lax.cond(refresh, lambda: _plain(J_fwd(u_new)), lambda: J)
            if beacon.active():  # nothing is traced unless the solve has log=
                rn_new, target = jnp.linalg.norm(r_new), atol + rtol * r0n
                last = (rn_new <= target) | (k + 1 >= max_steps)
                beacon.emit("newton", k + 1, rn_new, target, 0.0, step=k + 1, last=last)
            return (
                u_new,
                r_new,
                k + 1,
                J_new,
                refresh,
                nfact + refresh.astype(jnp.int32),
                *_stall_step(jnp.linalg.norm(r_new), best, since),
            )

        if tangent0 is None:
            J0, fresh0 = _plain(J_fwd(x0)), jnp.asarray(True)
        else:
            # A tangent the caller carried (the last time step's): taken as a REUSED one, so the first
            # step on it is judged by the contraction rule; an invalid one (the march's first step) is
            # replaced by a fresh assembly, here, in one place.
            J_carried, valid = tangent0
            valid = jnp.asarray(valid)
            J0 = jax.lax.cond(valid, lambda: _plain(J_carried), lambda: _plain(J_fwd(x0)))
            fresh0 = jnp.logical_not(valid)
        state0 = (x0, r_start, 0, J0, fresh0, fresh0.astype(jnp.int32), r0n, jnp.asarray(0, jnp.int32))
        u, r, k, J_last, _f, nfact, *_ = jax.lax.while_loop(cond, body_reuse, state0)
        return u, k, nfact, jnp.linalg.norm(r), r0n, J_last

    if tangent0 is not None and not reuse:
        raise ValueError("newton_direct(tangent0=...) starts from a kept tangent, which only reuse=True does.")
    from .linear import factorizations_not_kept

    # A fresh tangent every step: a host factorization kept by the solve's cache would never be hit again. Kept
    # when the tangent repeats -- a lagged one (reuse=True), or a linear form's constant one.
    keep = reuse or _LINEAR_FORM[0]
    with contextlib.nullcontext() if keep else factorizations_not_kept():
        root, _steps, _nfact, _rn, _r0n, _J = _forward(
            u0
        )  # un-differentiated forward solve; custom_root supplies the gradient
    _convergence_check(
        f0,
        u0,
        root,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        who="newton_direct",
        steps=_steps,
        norms=(_rn, _r0n),
        factorizations=_nfact,
        stall=stall,
    )

    from .linear import sparse_lu_solve

    def _lu_rescued(A, rhs):
        """``linear_solve(A, rhs)``, re-solved by sparse LU when it missed. Only the implicit-diff tangent takes
        this: it IS the gradient, and with the tangent assembled an exact solve is always at hand. An iterative
        solve that converges on ``J`` can still fail on ``Jᵀ`` -- measured on a conduction + enclosure-radiation
        tangent: Jacobi-BiCGStab and its Jacobi-GMRES rescue both left relative residual 2.4 on the adjoint,
        while sparse LU solved it. A healthy solve pays one SpMV for the check."""
        x = linear_solve(A, rhs)
        if linear_solve is sparse_lu_solve or not hasattr(A, "indices"):  # already exact, or a dense matrix
            return x
        eps = float(jnp.finfo(rhs.dtype).eps)
        r_rel = jnp.linalg.norm(A @ x - rhs) / jnp.maximum(jnp.linalg.norm(rhs), eps)
        return jax.lax.cond(r_rel < max(1e-8, 1e4 * eps), lambda: x, lambda: sparse_lu_solve(A, rhs))

    def _tangent(g, y):  # solve J_root x = y (and Jᵀ on the reverse pass) DIRECTLY at the converged root
        J = J_root(root)
        # Gated on both sides like the Krylov tangents: a direct solve fails differently (a singular
        # or near-singular tangent, not a step cap) but fails just as quietly, and the transpose is
        # the half no caller ever inspects.
        fwd = lambda _mv, rhs: _solve_at(root, _gated_direct, J, rhs, _lu_rescued, "the newton_direct tangent", "forward")  # noqa: E731
        tsp = lambda _mv, rhs: _solve_at(
            root, _gated_direct, J.T, rhs, _lu_rescued, "the newton_direct tangent", "transpose"
        )  # noqa: E731
        return jax.lax.custom_linear_solve(g, y, fwd, transpose_solve=tsp)

    if info is not None:
        info["norms"] = (_rn, _r0n)
        if _J is not None:
            info["tangent"] = jax.lax.stop_gradient(_J)
    return jax.lax.custom_root(f_root, root, lambda _f, _x0: root, _tangent)


def _solve_at(u, fn, *args):
    """``fn(*args)`` -- a linear solve of the tangent assembled at ``u`` -- marked as such (``linearized_at``)."""
    with linearized_at(u):
        return fn(*args)


def staggered_newton(
    residual_fn,
    u0,
    blocks,
    *,
    rtol=1e-8,
    atol=1e-8,
    max_sweeps=200,
    inner_steps=20,
    inner_tol=1e-10,
    inner_maxit=2000,
    linear_solve=None,
    jacobian=None,
    over_relax=1.0,
    project=None,
    constrained=None,
    damping=1.0,
    line_search=False,
    ls_max=25,
    ls_c=1e-4,
    anderson=0,
):
    """**Alternate minimization** (staggered / operator-split) root find over a block-partitioned system.

    Sweep the blocks in order, solving each field's equations with the others held fixed, and repeat
    until the FULL residual is converged. Gauss-Seidel in the blocks: each sub-solve sees the updates
    made earlier in the same sweep.

    Why it exists: a coupled energy can be **non-convex in the fields jointly while convex in each
    separately**, and a monolithic Newton then has no descent guarantee and diverges. The canonical case
    is variational phase-field fracture, where the ``(1-d)^2 |grad u|^2`` coupling is quartic in the pair
    but each field's own problem is a linear elliptic one. Alternate minimization turns that into a
    sequence of convex solves, each decreasing the energy. Introduced for exactly this by Bourdin,
    Francfort & Marigo, *Numerical experiments in revisited brittle fracture*, J. Mech. Phys. Solids
    **48** (2000), §3; as the staggered operator split with a history field by Miehe, Welschinger &
    Hofacker, IJNME **83** (2010). The trade is convergence RATE: alternate minimization is linear where
    Newton is quadratic, hence the high ``max_sweeps`` default (see Farrell & Maurini, *Linear and
    nonlinear solvers for variational phase-field models of brittle fracture*, CMAME **312**, 2017).

    ``blocks`` is a list of index arrays, one per field, partitioning the DOF vector. Each sub-solve is
    an ordinary matrix-free Newton on the restricted residual ``x -> R(u with block set to x)[block]``,
    so ``jax.linearize`` gives that field's DIAGONAL Jacobian block, matrix-free, with no assembly.

    ``jacobian`` (``u -> BCOO``, from ``jno.solve.staggered(direct=True)``) switches those sub-solves to
    a **sparse-direct** factorization instead. It exists because the matrix-free default has no
    preconditioner to offer a sub-block: ``precond=`` materializes against an assembled operator, and a
    restriction closure has none, so a near-incompressible displacement block is solved by *unpreconditioned*
    BiCGStab -- which is where alternate minimization's time actually goes.

    The extraction is the trick that keeps this simple. Rather than slice ``J[b][:, b]`` out (a
    data-dependent nnz, so not a static shape), zero the COMPLEMENT's rows and columns and put a unit
    diagonal there::

        J_b = [[J_bb, 0  ],      solved against  rhs = [-r_b, 0]
               [0,    I  ]]

    which is the same n x n system with the other fields frozen -- ``x`` is the sub-block solve on ``b``
    and exactly zero off it. The padding is pure diagonal, so it adds no fill-in and the factorization
    cost stays the block's. It also reuses the elimination helpers already in ``fem_utils``.

    The cost is honest and worth stating: the FULL tangent is assembled to use one block of it. Against
    an unpreconditioned Krylov on an ill-conditioned block that is still the better trade, and a
    sparsity-caching backend (``lu(backend="pardiso"/"cudss")``) pays only the numeric re-factorization
    per sweep -- but on a well-conditioned problem the matrix-free default remains cheaper.

    ``over_relax`` (omega) attacks the OTHER cost: the number of sweeps. Alternate minimization is
    exactly a nonlinear block Gauss-Seidel iteration, and over-relaxation accelerates that the same way
    it accelerates the linear one -- take each sub-step's update direction and go ``omega`` times as far:

        x_new = x_old + omega * (subsolve(x_old) - x_old)      applied PER BLOCK, not per sweep

    Farrell & Maurini, *Linear and nonlinear solvers for variational phase-field models of brittle
    fracture*, IJNME **109** (2017) 648-667, **Algorithm 2 (ORAM), section 2.1**. ``omega = 1`` is
    ordinary alternate minimization, bit-for-bit. Kahan's classical bound gives ``omega in (0, 2)`` as
    necessary for SOR to converge; the paper reports convergence for every ``omega`` in that range it
    tried, and no way to pick the best one a priori -- their words, "we rely on the naive strategy of
    numerical experimentation on coarser problems". So this is a knob with no default worth guessing,
    which is why it defaults to 1.

    ``project`` keeps a BOX-CONSTRAINED field feasible after that extrapolation: the sub-solve's own
    answer lies in the box, but stepping *past* it need not. Deviation worth stating -- the paper backs
    the scalar off (largest ``omega_bar`` in ``(0, omega)`` that stays feasible, section 2.1); this
    clips componentwise instead, which is also feasible and keeps more of the step, but it is not their
    rule. Without a projector the extrapolated iterate may leave the box; that is harmless for the
    ANSWER (the min-map's root is feasible by construction) but it is a different iteration.

    ``constrained`` is the dof set carrying an ESSENTIAL condition, and over-relaxation must skip it.
    The paper's ``u~`` lives in the constrained space ``C_u``, where a prescribed dof has ``delta = 0``
    so ``omega`` cannot reach it; jNO imposes the condition as a residual ROW, so the sub-solve lands
    exactly on the prescribed value and extrapolating past it is simply wrong. Measured on one row with
    ``g = 2``: ``omega = 1.7`` gave 3.40 -> 1.02 -> 2.69, an oscillation decaying only as
    ``|1-omega|^k``, with every other field solved against that wrong boundary value throughout. Worst
    on a *ramped* condition (a load-path march), where ``g`` moves every step so the overshoot recurs.

    **The extrapolation is guarded** -- see :func:`_retreat`. It bisects ``[1, omega]`` until the trial
    point has a finite residual and is feasible, and ``omega = 1`` is the sub-solve's own answer, so the
    worst case is a degrade to plain alternate minimization rather than a divergence. That is what makes
    it usable on a finite-strain form at all: unguarded, stepping past a converged answer inverts an
    element (``det F <= 0``, so ``J**(-2/3)`` is NaN) and the 3-D Yeoh SENT march died on load step 1 at
    every ``omega`` down to 1.1.

    The predicate is finiteness and feasibility, NOT descent -- over-relaxation is deliberately not a
    descent method, so a residual-decrease test would reject nearly every ``omega > 1``.

    Differentiable, and for the ordinary reason: at convergence the full residual is zero, so the sweep
    is just *a way of finding that root*. ``lax.custom_root`` therefore wraps the whole loop with the
    tangent solve on the FULL Jacobian — the implicit-function theorem does not care how the root was
    reached, and the alternating structure disappears from the derivative. (Which also means the tangent
    solve is a coupled linear solve even though the forward iteration never formed one; that is correct,
    and it is cheap, because the tangent at a converged root is well behaved even when the nonlinear
    monolithic iteration was not.)
    """
    f0 = lambda u: jnp.asarray(residual_fn(u)).reshape(-1)  # noqa: E731
    u0 = jnp.asarray(u0).reshape(-1)
    idx = [jnp.asarray(b, dtype=jnp.int32) for b in blocks]
    n_dofs = int(u0.shape[0])
    # Per block, the mask of dofs over-relaxation may move: everything except the ones carrying an
    # essential condition. `None` when the problem declares none, so the ordinary path allocates nothing.
    if over_relax == 1.0 or constrained is None or len(np.asarray(constrained)) == 0:
        free = [None] * len(blocks)
    else:
        _pinned = np.zeros(n_dofs, dtype=bool)
        _pinned[np.asarray(constrained, dtype=int)] = True
        free = [jnp.asarray(~_pinned[np.asarray(b, dtype=int)]) for b in blocks]
    direct = jacobian is not None
    if direct:
        from .fem_utils import bcoo_set_unit_diag, bcoo_zero_rows_cols

        if linear_solve is None:
            from .linear import sparse_lu_solve

            _dsolve = sparse_lu_solve
        else:
            _dsolve = linear_solve
        # The complement of each block, computed EAGERLY -- the partition is static (it comes from the
        # problem's DOF layout), so this is a host-side set operation, not a traced one.
        _all = np.arange(n_dofs)
        comps = [jnp.asarray(np.setdiff1d(_all, np.asarray(b)), dtype=jnp.int32) for b in blocks]
        helds = [np.isin(_all, np.asarray(b), invert=True) for b in blocks]  # what each block step holds fixed
        inner_step = inner_tangent = None
    else:
        inner_step, inner_tangent = _step_and_tangent(
            linear_solve, "the staggered_newton inner linear_solve slot", tol=inner_tol, maxit=inner_maxit
        )

    def _block_step(u_full, b, comp, held):
        """The sparse-direct Newton step for one block: freeze the complement to the identity, solve."""

        def step(x, rx):
            at = u_full.at[b].set(x)
            J = jacobian(at)
            J_b = bcoo_set_unit_diag(bcoo_zero_rows_cols(J, comp), comp)
            rhs = jnp.zeros(n_dofs, rx.dtype).at[b].set(-rx)
            with linearized_at(at, held):
                return _dsolve(J_b, rhs)[b]

        return step

    def _sweep(u):
        """One Gauss-Seidel pass: solve each block's own equations with the others frozen."""
        for j, b in enumerate(idx):

            def _restricted(x, _u=u, _b=b):
                return f0(_u.at[_b].set(x))[_b]

            # No `custom_root` on the sub-solve: the OUTER one below supplies every derivative, so the
            # inner iteration only has to land on the sub-root.
            step = _block_step(u, b, comps[j], helds[j]) if direct else None
            x_sub = _newton_inner(_restricted, u[b], step)
            if over_relax == 1.0:
                u = u.at[b].set(x_sub)
            else:
                # ORAM: extrapolate along this sub-step's own update direction (Farrell & Maurini,
                # Algorithm 2) -- PER BLOCK, so the next block already sees the over-relaxed value,
                # which is what keeps it a Gauss-Seidel iteration rather than a Jacobi one.
                def _at(w, _u=u, _b=b, _x=x_sub, _f=free[j]):
                    # `where(w == 1, x_sub, ...)`: the fallback must be EXACTLY the sub-solve's answer,
                    # and `a + 1.0*(b - a)` is not exactly `b` in floating point.
                    xr = jnp.where(w == 1.0, _x, _u[_b] + w * (_x - _u[_b]))
                    # ...and only on the FREE dofs. The paper's u~ lives in the constrained space C_u,
                    # so a prescribed dof has delta = 0 there and omega never reaches it. jNO imposes
                    # essential conditions as residual rows, so the sub-solve lands exactly ON the
                    # prescribed value and extrapolating past it is simply wrong: measured on one row
                    # with g = 2, omega = 1.7 gave 3.40 -> 1.02 -> 2.69, decaying only as |1-omega|^k.
                    return _u.at[_b].set(xr if _f is None else jnp.where(_f, xr, _x))

                def _admissible(w):
                    """Finite, and feasible. NOT a descent test -- over-relaxation is deliberately not a
                    descent method, so demanding a residual decrease would reject almost every w > 1 and
                    silently collapse the feature back to plain alternate minimization."""
                    trial = _at(w)
                    ok = jnp.all(jnp.isfinite(f0(trial)))
                    return ok if project is None else ok & jnp.all(project(trial) == trial)

                # Retreat toward w = 1, which IS the sub-solve's own answer -- already evaluated on the
                # way here, hence admissible by construction. So an over-relaxed sweep can never do worse
                # than the un-relaxed one; the failure this fixes was an unguarded step into an inverted
                # element (det F <= 0 -> J**(-2/3) = NaN) on the very first load step of a Yeoh march.
                u = _at(_retreat(_admissible, hi=over_relax, lo=1.0, max_halvings=ls_max, dtype=u.dtype))
            if project is not None:
                u = project(u)  # safety net; the retreat above already chose a feasible w
        return u

    def _newton_inner(f, x0, step=None):
        def cond(state):
            _x, r, k = state
            return (jnp.linalg.norm(r) > atol) & (k < inner_steps)

        def body(state):
            x, _r, k = state
            if step is None:
                rx, jvp = jax.linearize(f, x)
                dx = inner_step(jvp, -rx)
            else:
                rx = f(x)
                dx = step(x, rx)
            a = _inner_step_length(f, x, dx, jnp.linalg.norm(rx))
            x = x + a * dx
            return x, f(x), k + 1

        x, _r, _k = jax.lax.while_loop(cond, body, (x0, f(x0), 0))
        return x

    def _inner_step_length(f, x, dx, rn):
        """How far to move along the sub-problem's Newton direction.

        ``line_search=True`` (the default) is the EXACT line search: bisect for the root of the
        directional derivative, i.e. the minimizer of the energy along ``dx``. That is the step this
        driver's convergence guarantee rests on -- see :func:`_bisect_slope`. ``"backtrack"`` keeps the
        older residual-norm Armijo, which is what this used to do and which the literature (and a
        measurement here) rank last. ``False`` takes the fixed ``damping``."""
        if line_search is False:
            return damping
        if line_search == "backtrack":
            return _retreat(_armijo(f, x, dx, rn, ls_c=ls_c), hi=damping, lo=0.0, max_halvings=ls_max, dtype=x.dtype)
        return damping * _bisect_slope(f, x, dx, atol=atol, rtol=ls_c, max_iters=ls_max, dtype=x.dtype)

    anderson = _check_anderson(anderson)

    def solve(f, x0):
        if anderson:  # accelerate the SWEEP: it is the fixed-point map
            return _anderson_solve(
                lambda u, _r: _sweep(u), f, x0, m=anderson, rtol=rtol, atol=atol, max_steps=max_sweeps,
                ls_c=ls_c, ls_max=ls_max,
            )  # fmt: skip
        r_start = f(x0)
        r0n = jnp.linalg.norm(r_start)

        def cond(state):
            _u, r, k = state
            return (jnp.linalg.norm(r) > atol + rtol * r0n) & (k < max_sweeps)

        def body(state):
            u, _r, k = state
            u = _sweep(u)
            return u, f(u), k + 1

        u, r, k = jax.lax.while_loop(cond, body, (x0, r_start, 0))
        # aux: sweeps (as a float -- see newton_krylov) + the norms the convergence check needs
        return u, (k.astype(r0n.dtype), jnp.linalg.norm(r), r0n)

    if direct:
        # Same shape as `newton_direct`: run the sweep undifferentiated, then hang `custom_root` off the
        # root it found so the tangent (and its transpose, for reverse mode) is a DIRECT solve on the
        # FULL assembled Jacobian. The alternating structure is absent from the derivative either way --
        # the implicit-function theorem does not care how the root was reached — but a direct tangent is
        # the consistent choice here: the caller picked a direct slot precisely because Krylov stalls.
        root_val, (steps, rn, r0n) = solve(f0, u0)

        def _tangent(g, y):
            J = jacobian(root_val)
            fwd = lambda _mv, rhs: _solve_at(
                root_val, _gated_direct, J, rhs, _dsolve, "the staggered_newton tangent", "forward"
            )  # noqa: E731
            tsp = lambda _mv, rhs: _solve_at(
                root_val, _gated_direct, J.T, rhs, _dsolve, "the staggered_newton tangent", "transpose"
            )  # noqa: E731
            return jax.lax.custom_linear_solve(g, y, fwd, transpose_solve=tsp)

        root = jax.lax.custom_root(f0, root_val, lambda _f, _x0: root_val, _tangent)
    else:
        tangent_solve = lambda g, y: inner_tangent(g, y)  # noqa: E731
        root, (steps, rn, r0n) = jax.lax.custom_root(f0, u0, solve, tangent_solve, has_aux=True)
    return _convergence_check(
        f0, u0, root, rtol=rtol, atol=atol, max_steps=max_sweeps, who="staggered", steps=steps, norms=(rn, r0n)
    )
