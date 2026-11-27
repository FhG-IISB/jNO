"""Load-step **history march** for path-dependent FEM — the plasticity load-path contract.

March a ``domain(tau=(start, end, n))`` pseudo-time (load) grid, carrying per-quadrature-point internal
state on ``args["__history__"]`` from one step to the next, and advancing each state by its
``state.evolves(formula)`` update after every equilibrium solve. The pseudo-time coordinate τ is threaded
as the residual's temporal coordinate, so a load written as a function of τ *in the weak form* ramps
through the path.

Nothing is passed to ``fem.solve()``: the presence of ``.i(k)`` step-history together with a ``tau=`` grid
triggers this march (exactly as a ``u.t`` term triggers the transient stepper). The whole march is a
single ``lax.scan`` whose carry is ``(u, buffers)``, so it is reverse-mode differentiable end to end — the
per-step ``newton_krylov`` root-find is implicit-diff (``custom_root``), and the state readout + buffer
roll are pure JAX. See the FEM contract in the jNO skill.

Scope (stated up front): real, steady native-Lagrange forms, **single-field or coupled** — the residual is
solved to equilibrium at each τ with the previous state frozen (a fully implicit return map when the
constitutive stress embeds it), then the state advances. Nothing here is per-field: ``n_dofs`` is the whole
block vector and the buffers are indexed by cell, so a state written by one field and read by another (a
phase-field history coupling damage to displacement) marches identically. A state advances on every cell
unless its update names a region -- ``state.evolves(formula, region=...)`` masks the readout, freezing the
state outside that region at the value it already has.

A constraint that ``jno.fem`` eliminates rather than assembles -- a periodic tie ``u(A) - u(B)``, an exact
slip condition ``n·u = 0``, a hanging-node constraint -- is applied here the way the steady nonlinear solve
applies it: each step root-finds ``Pᵀ r(P ũ) = 0`` for the reduced unknowns and prolongs ``u = P ũ``. The
arc-length leg and a ``.bounds(...)`` box do not reduce, and refuse such a form by name.
"""

import functools
from typing import Any, Dict

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .newton_krylov import exact_steps


def _roll_buffer(buf, nv):
    """Push the just-computed state ``nv`` (n_cell, n_quad, *shape) into slot 0 — the next step's
    ``.i(-1)`` — and drop the oldest slot, keeping the buffer exactly ``depth`` deep. Depth 1 simply
    replaces; depth >= 2 (e.g. a BDF2 ``u.i(-2)``) shifts the tail back one.

    Module level so the arc-length march (:mod:`jno.utils.solver.arclength`) advances state by exactly
    the same operation as the fixed-grid one — a second copy is how the two would silently diverge."""
    return jnp.concatenate([nv[:, :, None, ...], buf[:, :, :-1, ...]], axis=2)


def first_previous_tau(tau_pts):
    """``tau.i(-1)`` at the march's FIRST step. That step solves at the first grid point from the initial
    state, so there is no earlier step; its previous tau is taken one DECLARED grid step back,
    ``tau_0 - (tau_1 - tau_0)``, so ``tau - tau.i(-1)`` is never zero. The declared grid, not the schedule
    actually taken: the adaptive pilot solves the first point before it has chosen its next one, and the
    replay over the frozen schedule must see the same value or it would not reproduce the pilot."""
    pts = np.asarray(tau_pts, dtype=float).reshape(-1)
    if pts.size < 2:
        raise ValueError(
            "jno.fem: the form reads `tau.i(-1)` (the step size is `tau - tau.i(-1)`), but the `tau=` grid has "
            f"{pts.size} point(s), so there is no step to measure. Give `domain(tau=(start, end, n))` n >= 2."
        )
    return float(pts[0] - (pts[1] - pts[0]))


def previous_taus(grid, tau_prev0):
    """Each step's ``tau.i(-1)`` along ``grid``: ``[tau_prev0, grid[0], ..., grid[-2]]``."""
    return jnp.concatenate([jnp.asarray([tau_prev0], dtype=grid.dtype), grid[:-1]])


def run_history_march(fem, solve_fn=None, path=None, contact=None, values=None, checkpoint=None, cache_key=None):
    """March ``fem`` over its domain's pseudo-time grid and return the ``(n_steps, n_dofs)`` trajectory.

    ``solve_fn`` (if given) is a nonlinear solver ``(residual_fn, u0) -> u`` — e.g. the one composed from
    ``fem.solve(nonlinear=jno.solve.newton(...))``; ``None`` uses the matrix-free ``newton_krylov`` default.

    ``path`` (``fem.solve(tau=jno.solve.adaptive(limit=...))``) sizes the steps adaptively instead of
    taking the domain's uniform grid — see :func:`_pilot_schedule`. The output is resampled back
    onto the domain's grid either way, so the returned shape does not depend on the step sizes taken.

    ``contact`` (``fem.solve(tau=..., contact=jno.solve.contact())``) re-runs the contact search at
    **every load step** — see :func:`_march_eager_contact`. That march is a host loop rather than a
    ``lax.scan``, which costs the load path its reverse-mode differentiability; the alternative would
    be to march with one frozen pairing, which is the wrong answer rather than a slower one.

    ``values`` (what ``fem.solve(k=2.0)`` passes on a runtime-parametric form) marches at those values NOW
    and returns the trajectory array; every runtime parameter must be named. Without them a parametric form
    returns the differentiable trace node that ``crux`` resolves. (The values used to be dropped, and the
    march ran at the parameters' STORED values -- a silently wrong answer.)

    ``checkpoint`` (``fem.solve(checkpoint=jno.solve.checkpoint(path))``) runs the fixed-grid march as a
    host loop of compiled chunks, writing the trajectory and the carry to disk after each one and resuming
    an interrupted run -- see :func:`_march`. A forward run only: it is refused where the march must stay
    one differentiable scan (a parametric trace node) and on the legs with their own loops (adaptive,
    arc-length, contact).

    ``cache_key`` is the per-step solver's value identity (``fem.solve`` passes it for jNO's own drivers,
    ``None`` for a user ``solve_fn=``). With one, the compiled scan and the adaptive pilot's compiled step
    are kept on the operator and reused by every later solve with an equal solver; a rebuilt fem has a new
    operator, so nothing stale survives a re-assembly.
    """
    op = fem._op
    _cache = op.__dict__.setdefault("_march_cache", {}) if cache_key is not None else None

    def _cached(name, build):
        """``build()`` once per (operator, solver, ``name``) -- every closure the compiled program captures
        is fixed by those (the operator, the solver it was composed from, the zero initial state);
        everything that varies between solves (runtime values, the τ grid, load-path frames) is an argument."""
        if _cache is None:
            return build()
        key = (name, cache_key)
        if key not in _cache:
            _cache[key] = build()
        return _cache[key]

    if checkpoint is not None:
        _refuse_checkpoint_leg(fem, path, contact, values)
    if values is not None:
        from ...trace import check_runtime_values

        check_runtime_values(dict(getattr(op, "runtime_parameter_exprs", {}) or {}), values)
        values = {k: jnp.asarray(v) for k, v in values.items()}
    domain = fem.domain
    specs: Dict[Any, Any] = op.history_specs
    readout = op.state_readout
    surf_specs: Dict[Any, Any] = getattr(op, "surface_history_specs", {}) or {}
    surf_readout = getattr(op, "surface_state_readout", None)

    n_dofs = int(op.size)
    tau_pts = np.asarray(getattr(domain, "_time_points", [0.0]), dtype=float)
    dtype = jnp.zeros(()).dtype  # x64-aware default float
    tau_grid = jnp.asarray(tau_pts, dtype=dtype)
    # `tau.i(-1)` in the form: every step's args carry the previous step's tau (`fem_native._runtime_vals`).
    # Forms that do not read it get a placeholder they never look at, so the step signature stays one.
    _reads_tau_prev = bool(getattr(op, "reads_previous_tau", False))
    _has_root = bool(getattr(op, "has_local_roots", False))  # names `jno.np.root` when a step's residual is NaN
    tau_prev0 = first_previous_tau(tau_pts) if _reads_tau_prev else 0.0

    # Virgin (zeroed) buffers per buffered state. VOLUME states live on cell quad points
    # (n_cell, n_quad, depth, *shape); SURFACE states (e.g. a friction slip) on boundary FACE quad points
    # (n_bfaces, n_quad_surf, depth, *shape). Depth = the most-negative `.i(k)` the form uses.
    buffers0 = {k: jnp.zeros(s["shape"], dtype=dtype) for k, s in specs.items()}
    sbuffers0 = {k: jnp.zeros(s["shape"], dtype=dtype) for k, s in surf_specs.items()}
    # Where the march STARTS: `u.initialize(...)` on the unknown, `state.initialize(...)` on an internal state
    # (zero where none is given). The unknown's start is a constant, evaluated once here; the states' are
    # evaluated by `_initial_carry` INSIDE each leg's program, so a runtime parameter in a state's start
    # reaches the gradient and no start is ever baked into a cached program.
    _x0 = fem._initialized_x0() if hasattr(fem, "_initialized_x0") else None
    u0 = jnp.zeros(n_dofs, dtype=dtype) if _x0 is None else jnp.asarray(_x0, dtype=dtype).reshape(-1)
    _init_states = getattr(op, "initial_states", None)
    _roles = dict(getattr(op, "history_roles", {}) or {})
    _primary = [k for k in specs if _roles.get(k) == "primary"]

    def _initial_carry(param_args):
        """``(u0, buffers0, sbuffers0)`` with every initialized start filled in, every depth slot alike.

        A primary unknown's history (``u.i(-1)``) starts at the unknown's own start, read out at the quadrature
        points exactly as the march reads it after a step."""
        bufs = dict(buffers0)
        if _init_states is not None:
            _a0 = {**param_args, "__tau_prev__": jnp.asarray(tau_prev0, dtype=dtype)}  # every time slot is packed
            for k, v in _init_states(tau_grid[0], _a0).items():
                bufs[k] = jnp.broadcast_to(jnp.expand_dims(v, 2), specs[k]["shape"]).astype(dtype)
        if _x0 is not None and _primary:
            args = {
                "__history__": bufs,
                "__surface_history__": sbuffers0,
                "__loadpath__": {},
                "__tau_prev__": jnp.asarray(tau_prev0, dtype=dtype),
                **param_args,
            }
            at0 = readout(u0, tau_grid[0], args)
            for k in _primary:
                bufs[k] = jnp.broadcast_to(jnp.expand_dims(at0[k], 2), specs[k]["shape"]).astype(dtype)
        return u0, bufs, sbuffers0

    # Read-only per-load-step fields (``freeze_path``): one nodal frame per load step, scanned alongside
    # ``tau_grid`` and delivered to the residual/readout on ``args["__loadpath__"]`` (like ``__history__``,
    # but never rolled/advanced). Empty in the common case; validated to match the load-step count.
    path_specs: Dict[Any, Any] = getattr(op, "path_specs", {}) or {}
    path_frames: Dict[Any, Any] = {}
    for _fid, _spec in path_specs.items():
        _fr = jnp.asarray(_spec["frames"], dtype=dtype)
        if int(_fr.shape[0]) != int(tau_grid.shape[0]):
            raise ValueError(
                f"jno.fem: load-path field {_spec.get('name', '?')!r} carries {int(_fr.shape[0])} frames "
                f"but the tau= grid has {int(tau_grid.shape[0])} load steps — `freeze_path(frames)` needs "
                "one nodal field per load step (frames.shape[0] must equal n in domain(tau=(start, end, n)))."
            )
        path_frames[_fid] = _fr

    # ---- the constraint REDUCTION ``u = P ũ`` (periodic ties, exact slip ``n·u = 0``, hanging nodes) ----
    # None of these is assembled: ``jno.fem`` records them as a prolongation on ``fem._periodic``, and a
    # solve that does not apply it solves the UNCONSTRAINED problem. This march used to hand Newton the
    # full residual, so a periodic tie was dropped without a word -- a periodic backward-Euler heat march
    # came back bit-identical to the same form with a natural (Neumann) condition on the tied faces
    # (max error 30% of max|u| against the `u.t` reference). Each step now solves ``Pᵀ r(P ũ) = 0`` for
    # ``ũ`` and prolongs, exactly as the steady nonlinear solve does. The carry, the history buffers and
    # the returned trajectory stay in the FULL space: the readout interpolates ``u`` at every cell's
    # quadrature points, and ``P ũ`` satisfies the constraint there by construction.
    periodic = getattr(fem, "_periodic", None)
    if periodic is not None:
        _refuse_unreduced_routes(fem, path)

    def _identity(x):
        return x

    def _reduced(res, jac, pargs):
        """``(res, jac, restrict, prolong)`` for ONE step's root-find, in the space the solve runs in.

        Unconstrained: the step's own closures and two identities, so the march is unchanged. Reduced:
        ``Pᵀ r(P ũ)`` and ``Pᵀ J P``, with the prescribed rows that ``Pᵀ`` sums into a tie target put
        back (the helper every reduced solve path shares), and ``P`` rebuilt for this solve's runtime
        coordinates when a slip surface moves with them."""
        if periodic is None:
            return res, jac, _identity, _identity
        from .fem_utils import (
            prolong_periodic,
            reduce_matrix_periodic,
            reduce_vector_periodic,
            restrict_state_periodic,
            wrap_reduced_dirichlet,
        )
        from .slip_runtime import bind_periodic

        pb = bind_periodic(periodic, pargs)

        def _prolong(ur):
            return jnp.asarray(prolong_periodic(pb, ur)).reshape(-1)

        def _restrict(u):
            # A gather of the kept DOFs: exact on the range of P (every P here has identity kept rows),
            # which is where every state this march carries lives.
            return jnp.asarray(restrict_state_periodic(pb, u)).reshape(-1)

        def r_free(ur):
            return reduce_vector_periodic(pb, jnp.asarray(res(_prolong(ur))).reshape(-1))

        j_free = None
        if jac is not None:

            def j_free(ur):
                return reduce_matrix_periodic(pb, jac(_prolong(ur)))

        r_red, j_red = wrap_reduced_dirichlet(pb, r_free, j_free)
        return r_red, j_red, _restrict, _prolong

    def _newton(res, u_prev, jac=None):
        if solve_fn is not None:
            # A sparse-direct driver (``newton(direct=True)`` / ``staggered(direct=True)``) flags
            # ``wants_jacobian`` and factorizes the ASSEMBLED tangent; hand it this step's. Every other
            # driver stays matrix-free. Mirrors the steady path in ``FemResidualOperator.solve``, which
            # already did this — the march did not, so a direct slot silently fell back to Krylov.
            if jac is not None and getattr(solve_fn, "wants_jacobian", False):
                return jnp.asarray(solve_fn(res, u_prev, jacobian=jac)).reshape(-1)
            return jnp.asarray(solve_fn(res, u_prev)).reshape(-1)
        from .newton_krylov import newton_default

        return newton_default(res, u_prev, jacobian=jac)

    def _root_of(res, u_prev, pargs=None):
        """``(root_fn, start)`` — the function ``_newton`` above actually drives to zero, and from where.

        Usually just ``(res, u_prev)``. A box-constrained form (``field.bounds(lo, hi)``) is different:
        its driver root-finds the **min-map** ``Phi``, not ``res``, and on an active bound ``res`` is
        non-zero *by construction*. Asking the wrapper for its own root function is what lets the
        convergence check below score the step against the right thing.

        A reduced system (``fem._periodic``) is different in the same way: the driver zeroes ``Pᵀ r``,
        and the full ``r`` keeps the tie's reaction on the eliminated rows however well the step
        converged. ``root_fn`` still takes a FULL state (the march's carry), restricting it first. The
        two compose: a box on a tied form is the min-map of ``Pᵀ r``, over the reduced unknowns."""
        prep = getattr(solve_fn, "prepare_residual", None)
        if periodic is not None:
            r_red, _j, restrict, prolong = _reduced(res, None, pargs or {})
            if prep is not None:
                phi, start = prep(r_red, restrict(u_prev))
                return (lambda u: phi(restrict(u))), prolong(start)
            return (lambda u: r_red(restrict(u))), u_prev
        return prep(res, u_prev) if prep is not None else (res, u_prev)

    def _roll(buf, nv):
        return _roll_buffer(buf, nv)

    def _step_args(buffers, sbuffers, path_k, param_args, tau_prev):
        """The per-step ``args`` every assembly of one step sees -- the solve, the tangent, the readout and
        the convergence norms alike, so none of them can read a different previous tau."""
        return {
            "__history__": buffers,
            "__surface_history__": sbuffers,
            "__loadpath__": path_k,
            "__tau_prev__": tau_prev,
            **param_args,
        }

    # A box-constrained form's driver root-finds its min-map, not the residual (`_root_of`): no lift there.
    _lift = getattr(op, "lift_step", None) if getattr(solve_fn, "prepare_residual", None) is None else None

    def _step_once(u_prev, buffers, sbuffers, tau_k, path_k, param_args, matrix_free=False, *, tau_prev):
        """One accepted load step: equilibrium at ``tau_k``, then advance every buffered state.
        ``tau_prev`` is the previous step's tau (``tau.i(-1)`` in the form).

        The single definition of what a step *is* — the scan body below and the eager pilot both call
        it, so an adaptive schedule cannot drift from the fixed one by taking a subtly different step."""
        args = _step_args(buffers, sbuffers, path_k, param_args, tau_prev)
        # Equilibrium at this load level, previous state frozen on the buffers. τ enters the load
        # through the residual's temporal coordinate (and the load-path field slices its frames); jacfwd
        # sees the buffers (volume AND surface) and the path slice as constants → the consistent tangent.
        # `matrix_free`: the compiled contact march below, where the tangent cannot be assembled.
        _jac = (
            (lambda u: op.jacobian(u, args, tau_k))
            if getattr(op, "jacobian", None) is not None and not matrix_free
            else None
        )
        # On a reduced system the root-find runs on ũ and returns u = P ũ (identities otherwise).
        _r, _j, _restrict, _prolong = _reduced(lambda u: op.residual(u, args, tau_k), _jac, param_args)
        from .solver_api import tangent_args

        u_start = u_prev
        if _lift is not None and _jac is not None:
            # The step's PREDICTOR: the linearised response to this step's increment, taken at the previous
            # solution (`dirichlet_lift_start`). Newton from `u_prev` itself would begin at the projected state,
            # the new boundary values in the Dirichlet DOFs and their neighbours where they were, so the whole
            # boundary increment sits in the first layer of cells: a finite-strain plastic bar's first exact step
            # was then several times the grip increment and the residual grew 1e4-fold, failing at the first
            # loaded step under every line search. Only a starting point: no gradient flows through it (the step's
            # root is differentiated implicitly). Statically on wherever the form prescribes a non-zero value.
            from .newton_krylov import one_step

            res_l, jac_l, _gap = _lift(u_prev, args, tau_k)
            _rl, _jl, _, _ = _reduced(res_l, jac_l, param_args)
            with tangent_args(args, tau_k), one_step():  # one (forced) step: the model is affine, and only a start
                u_start = jax.lax.stop_gradient(_prolong(_newton(_rl, _restrict(u_prev), _jl)))
        with tangent_args(args, tau_k):
            u = _prolong(_newton(_r, _restrict(u_start), _j))
        # Advance every buffered state: volume states via their `.evolves` formula / a primary-unknown
        # history; surface states (a friction slip) via the surface readout on the region's faces.
        new_states = readout(u, tau_k, args)
        new_buffers = {k: _roll(buffers[k], new_states[k]) for k in buffers}
        new_sbuffers = sbuffers
        if surf_readout is not None and sbuffers:
            new_surf = surf_readout(u, tau_k, args)
            new_sbuffers = {k: _roll(sbuffers[k], new_surf[k]) for k in sbuffers}
        return u, new_buffers, new_sbuffers

    def _march(param_args, grid=None):
        from .solver_api import iterations_suspended

        with iterations_suspended():  # a march step carries no host callback (fem.stats["march"] instead)
            return _march_body(param_args, grid)

    def _march_body(param_args, grid=None):
        """Run the whole load path as one ``lax.scan`` given the resolved runtime-parameter values
        (empty for a non-parametric forward march). Reverse-mode differentiable w.r.t. those values —
        the per-step ``newton_krylov`` is ``custom_root`` and the readout/roll are pure JAX.

        ``grid`` overrides the domain's τ points — this is the *replay* leg of the adaptive path, run
        over a schedule the pilot already froze, so it is an ordinary fixed-length scan with nothing to
        reject and no dynamic shapes."""
        _grid = tau_grid if grid is None else grid
        _frames = path_frames if grid is None else {}

        from .march_checkpoint import claim

        spec = claim("load-path march")
        if spec is not None:
            return _march_checkpointed(spec, _scan_step(param_args), _initial_carry(param_args), _grid, _frames, param_args)
        # Compiled once per (operator, solver) and reused by every later solve: the scan used to run eagerly,
        # so each `fem.solve()` traced and compiled the whole march again (see `_cached`). The previous-tau
        # column is a scan INPUT, never captured, so a second solve over another schedule reuses the program.
        scan = _cached(
            "scan",
            lambda: jax.jit(lambda pa, g, gp, f: lax.scan(_scan_step(pa), _initial_carry(pa), (g, gp, f))),
        )
        _final, (traj, r_end, r_start) = scan(param_args, _grid, previous_taus(_grid, tau_prev0), _frames)
        _check_march_converged(r_end, r_start, _grid, solve_fn, states=traj, has_root=_has_root)
        return traj  # (n_steps, n_dofs)

    def _scan_step(param_args):
        """The scan body of one load step, for the given runtime-parameter values."""

        def step(carry, xs):
            tau_k, tau_prev, path_k = xs  # this step's τ, the previous step's, its per-load-step field slices
            u_prev, buffers, sbuffers = carry
            u, new_buffers, new_sbuffers = _step_once(
                u_prev, buffers, sbuffers, tau_k, path_k, param_args, tau_prev=tau_prev
            )
            # The per-step solver's OWN convergence check is a no-op in here (it needs a concrete
            # residual, and everything under the scan is a tracer), so carry the numbers it would have
            # tested back out — see `_check_march_converged`. Costs two residual evaluations per step
            # against a whole Newton solve: measured at 2.4% (30.30 s -> 31.03 s, median of 3) on an
            # 8-step, 576-DOF Yeoh phase-field march.
            args = _step_args(buffers, sbuffers, path_k, param_args, tau_prev)
            root_fn, u_ref = _root_of(lambda uu: op.residual(uu, args, tau_k), u_prev, param_args)
            r_end = jnp.linalg.norm(jnp.asarray(root_fn(u)))
            r_start = jnp.linalg.norm(jnp.asarray(root_fn(u_ref)))
            return (u, new_buffers, new_sbuffers), (u, r_end, r_start)

        return step

    def _march_checkpointed(spec, step, carry, _grid, _frames, param_args):
        """The same march as one ``lax.scan``, run as chunks of ``spec.every`` steps with the trajectory and
        the carry written to disk after each -- so a killed run resumes from its last chunk.

        The same arithmetic as the single scan (a scan of k steps then k more is a scan of 2k), equal to
        round-off -- 2.8e-17 measured, since the chunk compiles to other shapes. What it gives up is reverse-mode differentiation, which is why it only runs
        on concrete values (:func:`_refuse_checkpoint_leg`). Each chunk is judged BEFORE it is written, so
        a diverged step raises instead of becoming the state a resume would continue from."""
        import re

        from .march_checkpoint import FixedMarchCheckpoint, carry_meta, digest, pack_carry, unpack_carry

        n = int(_grid.shape[0])
        meta = {
            "grid": digest(np.asarray(_grid)),
            "n_dofs": n_dofs,
            "dtype": str(np.dtype(dtype)),
            "every": int(spec.every),
            "carry": carry_meta(carry),
            # function reprs carry their address, which changes every process
            "solver": re.sub(r" at 0x[0-9a-fA-F]+", "", repr(solve_fn)),
            "problem": digest(*jax.tree_util.tree_leaves(param_args), *jax.tree_util.tree_leaves(_frames)),
        }
        ck = FixedMarchCheckpoint(spec, kind="load-path", meta=meta, shape=(n, n_dofs), dtype=dtype)
        r_end, r_start = np.zeros(n), np.zeros(n)
        start, same = 0, True
        if ck.resumed is not None:
            start = int(ck.resumed["step"])
            carry = unpack_carry(carry, ck.resumed)
            r_end[:start], r_start[:start] = ck.resumed["r_end"][:start], ck.resumed["r_start"][:start]
            same = bool(ck.resumed["same"])
        run = jax.jit(lambda c, g, gp, f: lax.scan(step, c, (g, gp, f)))
        _gprev = previous_taus(_grid, tau_prev0)
        first = None if start == 0 else np.asarray(ck.frames[0])
        for a in range(start, n, int(spec.every)):
            b = min(n, a + int(spec.every))
            carry, (traj, re_, rs_) = run(carry, _grid[a:b], _gprev[a:b], {k: v[a:b] for k, v in _frames.items()})
            traj = np.asarray(traj)
            ck.frames[a:b] = traj
            r_end[a:b], r_start[a:b] = np.asarray(re_), np.asarray(rs_)
            first = traj[0] if first is None else first
            same = same and bool(np.all(traj == first))
            # Judge before writing: a non-root must not become the state a resume continues from. The
            # "returned its initial state" test needs the WHOLE march, so it waits for the last chunk.
            _check_march_converged(
                r_end[:b], r_start[:b], np.asarray(_grid)[:b], solve_fn, unchanged=False, has_root=_has_root
            )
            ck.save(b, {**pack_carry(carry), "r_end": r_end, "r_start": r_start, "same": np.asarray(same)})
        _check_march_converged(r_end, r_start, np.asarray(_grid), solve_fn, unchanged=same, has_root=_has_root)
        return ck.finish(n)

    # ---- ADAPTIVE load stepping (`fem.solve(tau=jno.solve.adaptive(limit=...))`) --------------------
    # Pilot -> freeze -> replay. The pilot marches EAGERLY with rejection to discover a step schedule
    # that keeps the per-step solution change under `limit`; the schedule is frozen; the replay is the
    # ordinary fixed-length scan above over that schedule, so it stays reverse-mode differentiable.
    #
    # Rejection is why the pilot has to be separate. The transient `adaptive_march` accepts EVERY
    # attempt, and its source records why: "adding rejection turns a finite gradient (AD -21.92 vs FD
    # -21.99) into NaN" -- a discarded state makes the per-step adjoint run at zero cotangent. Splitting
    # discovery from replay sidesteps that entirely: the replay has nothing to reject.
    #
    # The schedule is a PIECEWISE-CONSTANT function of the parameters (perturb one infinitesimally and
    # the same steps are accepted), so the gradient over a frozen schedule is the true derivative almost
    # everywhere -- the same contract `adapt=` already makes for a frozen mesh sequence.
    @exact_steps()  # the rounds compare successive solves: see `newton_krylov.exact_steps`
    def _march_eager_contact(spec, param_args):
        """The load path with a contact search PER LOAD STEP.

        Why per step, and not per march: the pairing that is right at the end of the path is not the one
        that was right in the middle of it. Wrapping the whole march in the steady re-pairing loop would
        re-solve the entire path with the FINAL configuration's pairing applied to every step — a
        plausible-looking trajectory for a contact history that never happened.

        Why eager: the search is a host-side closest-point projection and cannot run inside ``lax.scan``.
        The cost is stated rather than hidden — this march is **not** reverse-mode differentiable, where
        the scanned one is.

        Each step iterates to the same two conditions the steady driver uses: the pairing stops moving
        AND the solution stops moving. The pairing carries over from the previous step, so a step whose
        contact configuration is unchanged usually settles in the minimum two rounds.
        """
        from .contact_search import _pairing_moved, _stalled
        from .fem_utils import _log

        repair = getattr(op, "repair_contact", None)
        if repair is None or not getattr(op, "contact_pairs", None):
            raise ValueError(
                "fem.solve(tau=..., contact=...) but this form declares no contact pair. `contact=` "
                "re-runs the search behind `u.gap(secondary, main)`; without one there is nothing to "
                "re-pair. Add the gap to the term list, or drop `contact=`."
            )
        n_steps = int(tau_grid.shape[0])
        # Compile the step ONCE. `_step_once` builds a fresh `args` dict and fresh residual/jacobian
        # lambdas on every call, so handing those straight to the solver gave JAX a new function object
        # each round and it retraced: measured on a load-path contact march, 22 new XLA compilations per
        # round with the assembled tangent and 26 matrix-free, forever. Each retained executable pins
        # that round's gap tables as constants, which is the memory growth (~65 MB per load step) and a
        # large part of the slowdown, one cause. Wrapping the step in a single `jax.jit` makes the tables
        # traced ARGUMENTS of a cached executable, which is what threading them on `args` was for; their
        # shapes are fixed by the declaration, so only values change between rounds. The scanned march
        # already traces this same function inside `lax.scan`, so it is known to be traceable.
        #
        # NOT with the assembled tangent. `newton(direct=True)` hoists the contact block's sparsity
        # pattern from the pairing's CONCRETE node ids, so the tables have to be real arrays there, and
        # under `jit` they arrive as tracers (`TracerArrayConversionError` on the ids). That path keeps
        # the per-round retrace it always had; the trade it already documents -- faster per solve, more
        # memory -- now also includes this. Measured on a 10-step load-path march, matrix-free:
        # 583 compilations / 18.0 s before, 127 / 1.4 s after, with a BIT-IDENTICAL trajectory.
        _wants_jac = bool(getattr(solve_fn, "needs_jacobian", getattr(solve_fn, "wants_jacobian", False)))
        # The DEFAULT Newton assembles the tangent whenever it is handed one, so the compiled step must
        # not hand it one: it stays on the matrix-free Newton this compiled path was built for.
        _step_compiled = _step_once if _wants_jac else jax.jit(functools.partial(_step_once, matrix_free=True))
        # The search applies from the FIRST step, for the same reason it does in the steady driver: the
        # build-time tables are unbounded, so on a closed body the far side pairs through the body.
        relax = float(getattr(spec, "relax", 1.0))
        if not (0.0 < relax <= 1.0):
            raise ValueError(f"fem.solve(tau=..., contact=...): relax must lie in (0, 1], got {relax}.")
        tables = repair(np.zeros(n_dofs), capture=spec.capture)
        u, bufs, sbufs = _initial_carry(param_args)
        traj = []
        for k in range(n_steps):
            tau_k = tau_grid[k]
            tau_prev = tau_grid[k - 1] if k > 0 else jnp.asarray(tau_prev0, dtype=dtype)
            path_k = {fid: fr[k] for fid, fr in path_frames.items()}
            u_prev, settled, moved, rel, quiet, hist = None, False, None, float("inf"), 0, []
            for rnd in range(int(spec.rounds)):
                u_new, nb, nsb = _step_compiled(
                    u, bufs, sbufs, tau_k, path_k, {**param_args, "__gap_tables__": tables}, tau_prev=tau_prev
                )
                un_raw = np.asarray(u_new)
                # UNDER-RELAX before searching, exactly as the steady loop does -- see
                # `run_contact_solve`. A follower contact normal makes the round map stop contracting,
                # and a load path is where that bites hardest: every step pays for it.
                un = un_raw if u_prev is None or relax == 1.0 else (1.0 - relax) * u_prev + relax * un_raw
                new = repair(un, capture=spec.capture)
                moved = _pairing_moved(tables, new)
                du = np.inf if u_prev is None else float(np.abs(un - u_prev).max())
                scale = max(float(np.abs(un).max()), 1e-30)
                tables, u_prev, rel = new, un, du / scale
                if np.isfinite(du):
                    hist.append(du / scale)
                _log.info(
                    f"contact march step {k + 1}/{n_steps} (tau={float(tau_k):.4g}) "
                    f"round {rnd + 1}/{int(spec.rounds)}: {moved} slot(s) re-paired, "
                    f"|du|/|u| = {du / scale:.3e}"
                )
                # See `run_contact_solve`: a slot on the seam between two adjacent main facets can
                # flip forever without changing the surface it describes, so the test is that the
                # SOLUTION has gone quiet twice running, not that every facet label agrees.
                quiet = quiet + 1 if du <= spec.tol * scale else 0
                if quiet >= 2 or (moved == 0 and du <= spec.tol * scale):
                    settled = True
                    break
            if not settled and _stalled(hist, spec.tol):
                raise RuntimeError(
                    f"fem.solve(tau=..., contact=...): load step {k + 1}/{n_steps} (tau = "
                    f"{float(tau_k):.4g}) is OSCILLATING, not converging -- over {int(spec.rounds)} "
                    f"rounds |du|/|u| cycled between {min(hist):.2e} and "
                    f"{max(hist[len(hist) // 2 :]):.2e} with no downward trend. More rounds will not help. "
                    "Damp the search with `jno.solve.contact(relax=0.5)` -- the direct remedy when the "
                    "pairing feeds back into the solution, as it does with a follower contact normal. "
                    "Otherwise take smaller load steps so each starts nearer its own equilibrium, "
                    "refine the contacting surface, or loosen `tol=`."
                )
            if not settled:
                raise RuntimeError(
                    f"fem.solve(tau=..., contact=...): load step {k + 1}/{n_steps} (tau = "
                    f"{float(tau_k):.4g}) did not settle in {int(spec.rounds)} round(s) -- "
                    + (
                        f"{moved} quadrature slot(s) still change which main facet they read"
                        if moved
                        else f"the pairing is settled but the solution still moves by {rel:.2e} "
                        f"relative against a tolerance of {spec.tol:.0e}"
                    )
                    + ". Raise `rounds=`, loosen `tol=`, or take smaller load steps so each one starts "
                    "closer to its own equilibrium."
                )
            # advance on the iterate the final tables were built from, so the state carried into the
            # next load step and the pairing that produced it describe the same configuration
            u, bufs, sbufs = (u_new if relax == 1.0 else jnp.asarray(u_prev).reshape(-1)), nb, nsb
            traj.append(u)
        return jnp.stack(traj)

    if contact is not None:
        if _is_arclength(path):
            raise NotImplementedError(
                "fem.solve(tau=jno.solve.arclength(...), contact=...) is not wired: arc-length solves "
                "for the load factor alongside u on a bordered system, and the contact search would "
                "have to re-pair inside that root-find rather than between load steps. Use the fixed "
                "`domain(tau=...)` march with `contact=`."
            )
        if path is not None and not _is_explicit_schedule(path):
            raise NotImplementedError(
                "fem.solve(tau=jno.solve.adaptive(...), contact=...) is not wired: the adaptive path "
                "pilots a step schedule and then REPLAYS it under a scan, and the replay cannot run a "
                "host-side search. Pilot the schedule first without contact, then replay it explicitly "
                "with `tau=fem.tau_schedule, contact=...`."
            )
        if _is_explicit_schedule(path):
            raise NotImplementedError(
                "fem.solve(tau=<schedule>, contact=...) is not wired yet: the contact march walks the "
                "domain's declared `domain(tau=...)` grid. Declare the grid you want and march it."
            )
        if values is not None:
            return _suspended(_march_eager_contact, contact, values)  # concrete values: the search can run
        if getattr(op, "runtime_parameter_exprs", {}):
            raise NotImplementedError(
                "fem.solve(tau=..., contact=...) on a form carrying a runtime parameter is not wired: "
                "the search needs a concrete displacement to project, and a differentiable solve hands "
                "it tracers. Run the march forward at the values you want: `fem.solve(contact=..., "
                "<name>=<value>)`."
            )
        return _suspended(_march_eager_contact, contact, {})

    if _is_arclength(path) and _reads_tau_prev:
        raise NotImplementedError(
            "jno.fem: `tau=jno.solve.arclength(...)` solves for the load factor instead of stepping a given tau, "
            "so the form's `tau.i(-1)` (a step size) has no prescribed value there. Drive this form on the "
            "declared grid, an explicit schedule or `jno.solve.adaptive(...)`."
        )
    if _is_arclength(path):
        if path_frames:
            raise NotImplementedError(
                "jno.fem: `tau=jno.solve.arclength(...)` does not compose with a per-load-step field "
                "(`freeze_path(frames)`) — those frames are indexed by the DECLARED load step, and under "
                "arc-length the load factor is solved for, not prescribed, so there is no step to index "
                "them by. Use the fixed `domain(tau=...)` march for a path that carries prescribed data."
            )
        if getattr(op, "runtime_parameter_exprs", {}):
            raise NotImplementedError(
                "jno.fem: `tau=jno.solve.arclength(...)` on a form carrying a runtime parameter is not "
                "wired yet — the load factor recorded on `fem.tau_schedule` is a concrete array, and a "
                "parametric solve has only tracers. Run the study forward at the values you want."
            )
        from .arclength import march_arclength

        return _suspended(
            march_arclength,
            fem,
            path,
            solve_fn=solve_fn,
            op=op,
            readout=readout,
            surf_readout=surf_readout,
            buffers0=_initial_carry({})[1],
            sbuffers0=sbuffers0,
            u0=u0,
            tau_pts=tau_pts,
            dtype=dtype,
        )

    def _with_checkpoint(driver, *a, **k):
        # A `checkpoint=` must be claimed by the march that runs, or it raises (never an empty directory).
        from .march_checkpoint import requested
        from .solver_api import iterations_suspended

        with requested(checkpoint, "this load-path march"), iterations_suspended():
            return driver(*a, **k)

    if path is not None:
        if _is_explicit_schedule(path):
            # `tau=<array>`: replay a schedule the caller already has — from an earlier pilot
            # (`fem.tau_schedule`), or simply a non-uniform grid they chose. Same replay leg, no pilot.
            _explicit = _as_schedule(path, tau_pts)
            if path_frames:
                raise NotImplementedError(
                    "jno.fem: an explicit `tau=<schedule>` does not compose with a per-load-step field "
                    "(`freeze_path(frames)`) — those frames are indexed by the declared step count."
                )
            fem._tau_schedule = _explicit
            _frozen = jnp.asarray(_explicit, dtype=dtype)

            def _run_explicit(param_args):
                traj = _march(param_args, _frozen)
                return jax.vmap(lambda col: jnp.interp(tau_grid, _frozen, col), in_axes=1, out_axes=1)(traj)

            _driver = _run_explicit
            exprs = getattr(op, "runtime_parameter_exprs", {}) or {}
            if not exprs:
                return _with_checkpoint(_driver, {})
            if values is not None:
                return _with_checkpoint(_driver, values)
            from ...trace import FunctionCall

            _names = list(exprs)
            return FunctionCall(
                lambda *values: _driver(dict(zip(_names, values))),
                [exprs[n] for n in _names],
                name="fem_history_march",
            )
        _validate_path_spec(path, fem, path_frames)
        limits = _resolve_limits(path.limit, fem, n_dofs)

        def _run_adaptive(param_args, replay=True):
            schedule, states = _pilot_schedule(
                path,
                limits,
                tau_pts,
                *_initial_carry(param_args),
                _step_once,
                param_args,
                dtype,
                op,
                solve_fn,
                _root_of,
                cached=_cached,
                tau_prev0=tau_prev0,
            )
            fem._tau_schedule = np.asarray(schedule)  # observability: what the pilot actually chose
            src = jnp.asarray(schedule, dtype=dtype)
            # The pilot ALREADY solved every accepted step. Replaying them is only needed to make the
            # result differentiable (a fixed-length scan the adjoint can run through); a plain forward
            # solve can take the states it already has. Measured on the phase-field SENT problem: the
            # replay was ~15% of the adaptive run, and it was recomputing an answer we were discarding.
            traj = _march(param_args, src) if replay else jnp.stack(states)
            # Resample onto the domain's declared grid, exactly as the transient stepper resamples onto
            # `save_ts`: the step size is then decoupled from the sample times, and `fem.solve()` returns
            # the same shape whether or not `tau=` was passed.
            return jax.vmap(lambda col: jnp.interp(tau_grid, src, col), in_axes=1, out_axes=1)(traj)

        _driver, _is_adaptive = _run_adaptive, True
    else:
        _driver, _is_adaptive = _march, False

    # A runtime-parametric form (an inverse problem: a material/load parameter created with
    # ``jno.np.parameter``) returns a differentiable trace node — crux resolves the parameters to values
    # and runs the march, ``∂trajectory/∂θ`` flowing through the scan (exactly like the steady nonlinear
    # ``op.solve()`` node). A non-parametric forward march returns the eager ``(n_steps, n_dofs)`` array.
    exprs = getattr(op, "runtime_parameter_exprs", {}) or {}
    if not exprs:
        # Non-parametric: the answer is an array, nothing will differentiate it, so the adaptive path
        # keeps the states its pilot already solved rather than marching them a second time.
        return _with_checkpoint(_driver, {}, replay=False) if _is_adaptive else _with_checkpoint(_driver, {})
    if values is not None:
        # Named values are concrete, so the adaptive pilot can accept or reject steps with them -- this is
        # the forward run the refusal below asks for -- and nothing will differentiate the array returned.
        return _with_checkpoint(_driver, values, replay=False) if _is_adaptive else _with_checkpoint(_driver, values)
    from ...trace import FunctionCall

    names = list(exprs)
    params = [exprs[n] for n in names]
    if path is not None:
        # The pilot must see CONCRETE values to accept or reject a step, and a trace node's arguments are
        # tracers under `jax.grad`. Piloting at the parameters' *stored* values looks like the obvious
        # answer and is a trap: a fresh `jno.np.parameter` stores 0.0, so the pilot would march with the
        # parameter switched off and freeze a schedule for a load path that never happened -- silently,
        # and the result would look entirely plausible. Refuse, and name the two-step workflow that does
        # work, which is also the `adapt=<trajectory>` precedent.
        raise NotImplementedError(
            "jno.fem: `tau=jno.solve.adaptive(...)` cannot discover a schedule for a form carrying a "
            f"runtime parameter ({sorted(names)}). The pilot needs concrete values to accept or reject a "
            "step, and a differentiable solve hands it tracers; piloting at the stored values instead "
            "would silently adapt to whatever they happen to be (0.0 for a fresh jno.np.parameter). Run "
            "the study forward first and replay the schedule it found:\n"
            f"    fem.solve(tau=jno.solve.adaptive(limit=...), {names[0]}=...)   # forward, at the values you want\n"
            "    fem.solve(tau=fem.tau_schedule)                # differentiable replay of that schedule\n"
            "`tau=<array>` also accepts any non-uniform grid you choose."
        )
    return FunctionCall(lambda *values: _march(dict(zip(names, values))), params, name="fem_history_march")


def _suspended(fn, *a, **k):
    """``fn(*a, **k)`` with linear-iteration recording off: a march leg (see ``iterations_suspended``)."""
    from .solver_api import iterations_suspended

    with iterations_suspended():
        return fn(*a, **k)


def _refuse_checkpoint_leg(fem, path, contact, values):
    """Refuse ``checkpoint=`` on the load-path legs that cannot write themselves down.

    The fixed-grid march and an explicit ``tau=<schedule>`` run one compiled scan, which checkpointing
    splits into host chunks. The adaptive pilot, arc-length and the contact loop each run their OWN loop,
    and a parametric form returns a trace node whose march must stay one scan for its adjoint."""
    leg = None
    if contact is not None:
        leg = "a per-step contact search (`contact=`)"
    elif _is_arclength(path):
        leg = "arc-length (`tau=jno.solve.arclength(...)`)"
    elif path is not None and not _is_explicit_schedule(path):
        leg = "adaptive load stepping (`tau=jno.solve.adaptive(...)`)"
    if leg is not None:
        raise NotImplementedError(
            f"fem.solve(checkpoint=): not wired for {leg}, which runs its own loop. Checkpointing is wired for "
            "the fixed `domain(tau=...)` grid and an explicit `tau=<schedule>`; use one of those, or drop "
            "checkpoint=."
        )
    if getattr(fem._op, "runtime_parameter_exprs", None) and values is None:
        raise NotImplementedError(
            "fem.solve(checkpoint=): this form carries a runtime parameter, so fem.solve() returns a "
            "differentiable trace node whose march must stay ONE lax.scan for its adjoint -- a checkpointed "
            "march is a host loop of chunks and cannot be differentiated. Checkpoint a forward run at named "
            "values instead: `fem.solve(<param>=value, checkpoint=...)`."
        )


def _refuse_unreduced_routes(fem, path):
    """Refuse the load-path legs that do not (yet) solve in a constraint's reduced space.

    The fixed-grid march, an explicit ``tau=<schedule>``, the adaptive pilot and the per-step contact
    loop all take their steps through ``_step_once``, which reduces. Arc-length does not, and running it
    on the full residual would drop the tie / slip / hanging-node constraint in silence. (A ``.bounds``
    box used to be refused here too; it is now stated on the reduced unknowns -- see
    ``FEM._resolve_bounds_in`` -- and a reduction it cannot be stated on is refused when the form is
    built, by ``_check_bounds_under_reduction``.)"""
    kind = "slip condition `n·u = 0`" if (fem._periodic or {}).get("coupling") == "slip" else "periodic tie"
    if getattr(fem.domain, "_fem_hanging_nodes", None):
        kind = "hanging-node constraint"
    if _is_arclength(path):
        raise NotImplementedError(
            f"fem.solve(tau=jno.solve.arclength(...)) on a form with a {kind}: arc-length solves a "
            "bordered system for (u, load factor) that is not wired to the constraint's reduced space "
            "u = P ũ, so the constraint would be dropped. March the declared `domain(tau=...)` grid "
            "(or tau=jno.solve.adaptive(limit=...)), which does apply it."
        )


def _is_arclength(path):
    """Is ``tau=`` an arc-length spec? Checked BEFORE :func:`_is_explicit_schedule`, which keys on the
    absence of ``.limit`` and would otherwise try to read the spec as an array of tau values."""
    from .arclength import ArcLengthSpec

    return isinstance(path, ArcLengthSpec)


def _is_explicit_schedule(path):
    """Is ``tau=`` a recorded schedule to replay rather than a spec to discover one with?"""
    return path is not None and not _is_arclength(path) and not hasattr(path, "limit")


def _as_schedule(path, tau_pts):
    """Validate an explicit ``tau=<array>`` schedule against the declared path."""
    sched = np.asarray(path, dtype=float).reshape(-1)
    if sched.size < 2 or not np.all(np.diff(sched) > 0):
        raise ValueError("fem.solve(tau=<schedule>): the schedule must be a strictly increasing 1-D array of τ values.")
    lo, hi = float(tau_pts[0]), float(tau_pts[-1])
    if abs(sched[0] - lo) > 1e-9 * max(1.0, abs(lo)) or abs(sched[-1] - hi) > 1e-9 * max(1.0, abs(hi)):
        raise ValueError(
            f"fem.solve(tau=<schedule>): the schedule spans [{sched[0]:g}, {sched[-1]:g}] but the domain's "
            f"load path is [{lo:g}, {hi:g}] — they must agree at both ends."
        )
    return sched


def _validate_path_spec(path, fem, path_frames):
    """Refuse a ``tau=`` spec that cannot mean what it says, before any work is done."""
    if getattr(path, "limit", None) is None:
        raise ValueError(
            "fem.solve(tau=jno.solve.adaptive(...)) needs `limit=` — how much the solution may change in "
            "one load step. The `rtol`/`atol` step-doubling criterion the transient uses estimates a "
            "LOCAL TRUNCATION ERROR, and a rate-independent load path has none: each step is an "
            "equilibrium, not an approximation to a trajectory. Pass e.g. limit=0.05, or "
            "limit=[(damage_field, 0.05)]."
        )
    if getattr(path, "base", None) is not None:
        raise NotImplementedError(
            "fem.solve(tau=...) sizes a load path, which has no time-integration scheme to attach to — "
            "`theta(...).adaptive(...)` is for `time=`. Use a bare jno.solve.adaptive(limit=...)."
        )
    if path_frames:
        raise NotImplementedError(
            "jno.fem: adaptive load stepping does not compose with a per-load-step field "
            "(`freeze_path(frames)`) — those frames are indexed by the DECLARED step count, and an "
            "adaptive schedule has a different one. Use the fixed `domain(tau=...)` grid for a load path "
            "that carries prescribed per-step data."
        )


def _resolve_limits(limit, fem, n_dofs):
    """``[(dof_index_array_or_None, tol)]`` — the per-step change bound, resolved to DOF space.

    A bare number bounds every DOF; ``[(field, tol), ...]`` bounds each field's own block, which is the
    usual case (a damage variable lives in ``[0,1]`` while the displacement beside it does not)."""
    if isinstance(limit, (int, float, np.floating, np.integer)):
        return [(None, float(limit))]
    pairs = list(limit.items()) if isinstance(limit, dict) else list(limit)
    blocks = getattr(fem, "blocks", None)
    out = []
    for field, tol in pairs:
        if blocks is None:
            raise ValueError("fem.solve(tau=...): a per-field `limit` needs a block-structured problem.")
        sl = blocks[fem.block_index(field)]
        out.append((np.arange(int(sl.start), int(sl.stop)), float(tol)))
    if not out:
        raise ValueError("fem.solve(tau=...): `limit` resolved to no fields at all.")
    return out


#: (Retired.) The pilot used to accept a step on a pure residual REDUCTION, ``r_after <= 1e-6*r_before``.
#: That test tightens as the step shrinks -- see ``_accept_bound`` -- so acceptance now uses the driver's
#: own ``atol + rtol*r``, which the pilot reads off ``solve_fn.tolerances``.

#: The last eager march's per-step record, written by :func:`_check_march_converged` (every ``lax.scan``
#: march passes through it) and by the continuation loop, and read by ``fem.solve`` into
#: ``fem.stats["march"]``. A module-level slot for the same reason as ``newton_krylov.LAST_NEWTON_STATS``:
#: the marchers' return contracts have many callers, and observability must not alter them.
#:
#: Keys: ``what``, ``coord``, ``steps``, ``grid`` (the coordinate at each step), ``residual`` and
#: ``bound`` (each step's final residual norm and the tolerance it was judged against, or None where the
#: march does not judge its steps), ``step_s`` (per-step wall time, or None where the march is one
#: compiled ``lax.scan`` -- a step is not a host-visible event there, so only the mean is honest), and
#: ``note`` when something could not be recorded.
LAST_MARCH_STATS: dict = {}


def _record_march(*, what, coord, grid, residual=None, bound=None, step_s=None, note=None):
    """Write one march's record into :data:`LAST_MARCH_STATS` (host arrays only)."""
    g = np.asarray(grid, dtype=float).reshape(-1)
    LAST_MARCH_STATS.clear()
    LAST_MARCH_STATS.update(
        what=what,
        coord=coord,
        steps=int(g.size),
        grid=g,
        residual=None if residual is None else np.asarray(residual, dtype=float).reshape(-1),
        bound=None if bound is None else np.asarray(bound, dtype=float).reshape(-1),
        step_s=None if step_s is None else np.asarray(step_s, dtype=float).reshape(-1),
    )
    if note:
        LAST_MARCH_STATS["note"] = note


#: Fallback tolerances when the composed ``solve_fn`` does not advertise its own (a caller-supplied
#: driver that is not a ``jno.solve`` spec). Matches the ``newton_krylov``/``newton_direct`` defaults.
_MARCH_FALLBACK_TOL = (1e-8, 1e-8)


_LOADPATH_ADVICE = (
    'Globalize the per-step solve (jno.solve.newton(line_search=True), or line_search="exact" for a form '
    "that is the gradient of an energy -- elasticity, plasticity; staggered(line_search=True); "
    "or damping<1), take smaller load steps (a finer domain(tau=(...)) grid, or "
    "tau=jno.solve.adaptive(limit=...)), or raise the driver's max_steps."
)

#: The time march reaches the same check through ``backend_blocks``; only the label, the coordinate
#: and the advice differ, so they are parameters rather than a second copy of the test.
_TRANSIENT_ADVICE = (
    "Globalize the per-step solve (jno.solve.newton(line_search=True), or damping<1), take smaller "
    "time steps (a finer domain(time=(...)) grid), or raise the driver's max_steps."
)


def _check_march_converged(
    r_end,
    r_start,
    grid,
    solve_fn=None,
    *,
    states=None,
    what="load-path march",
    coord="τ",
    advice=None,
    unchanged=None,
    has_root=False,
):
    """Raise if any step of a ``lax.scan`` march returned a non-root.

    The per-step driver already knows how to refuse a stalled solve — ``newton_krylov``'s
    ``_convergence_check`` does exactly that — but it needs a *concrete* residual, so it disables itself
    under a trace. Every step of this march runs inside ``lax.scan``, which is precisely where it cannot
    fire, and a load path is the worst place to lose the signal: one non-converged step is carried
    forward as the next step's initial state and its history buffers, so a single silent failure
    contaminates the whole remaining path. Measured on a Yeoh phase-field march whose undamped Newton
    overshot into an inverted element: the trajectory came back finite, plausible, and wrong — with a
    grip pinned to 0.4 the displacement reported 0.70.

    So the numbers the check needs are carried OUT of the scan and tested here, where they are concrete.
    Same tolerance the driver itself used (forwarded on ``solve_fn.tolerances``), so this net can only
    catch what the driver would have caught eagerly — it never second-guesses a solve the user
    configured loosely.

    No-op on tracers: under ``jax.grad`` of a runtime-parametric march the norms are themselves traced,
    and the same trade applies as everywhere else in jNO — under a transform the solver's iteration cap
    is all there is.

    ``unchanged`` stands in for ``states`` when the march never held its trajectory (a march that handed
    its frames to the host chunk by chunk): whether every state equals the first one.
    """
    if any(isinstance(v, jax.core.Tracer) for v in (r_end, r_start)):
        LAST_MARCH_STATS.clear()
        LAST_MARCH_STATS.update(
            what=what, coord=coord, steps=None, note="no per-step record: the march was traced (jit/grad/vmap)"
        )
        return
    rtol, atol = getattr(solve_fn, "tolerances", None) or _MARCH_FALLBACK_TOL
    r_end = np.asarray(r_end, dtype=float)
    bound = atol + rtol * np.asarray(r_start, dtype=float)
    # Recorded BEFORE the verdict, so a march that raises below still leaves its per-step record:
    # which steps were close to their bound is exactly what the user needs after that error.
    _record_march(what=what, coord=coord, grid=grid, residual=r_end, bound=bound)
    bad = ~np.isfinite(r_end) | (r_end > bound)
    if not bad.any():
        _check_march_moved(r_end, r_start, bound, rtol, atol, states=states, what=what, unchanged=unchanged)
        return
    k = int(np.argmax(bad))
    tau_k = float(np.asarray(grid)[k]) if np.asarray(grid).size > k else float("nan")
    root_note = (
        "The residual is not finite and the form contains a `jno.np.root`: a per-point root that does not "
        "converge returns NaN at that point, so check its x0 and maxiter, and that its residual has a real root "
        "there. "
        if has_root and not np.isfinite(r_end[k])
        else ""
    )
    raise RuntimeError(
        f"fem.solve: the {what} did not converge at step {k + 1} of {int(r_end.size)} ({coord}={tau_k:.6g}): "
        f"residual norm {r_end[k]:.3e} against the tolerance atol + rtol*||r(u_prev)|| = {bound[k]:.3e} "
        f"(atol={atol:g}, rtol={rtol:g}). That step is NOT a root, and every later step inherited "
        "it as its starting state — the whole trajectory past this point is unreliable. "
        + root_note
        + (advice or _LOADPATH_ADVICE)
    )


def _check_march_moved(r_end, r_start, bound, rtol, atol, *, states=None, what="load-path march", unchanged=None):
    """Raise if no step of the march took a single Newton update — the trajectory IS its initial state.

    ``atol`` is an ABSOLUTE floor, and a weak form carries whatever residual scale its units give it. A
    melt-pool momentum balance written in SI (rho = 7000, a surface traction of a few Pa over a 20 um
    edge) has a step residual of ~1e-4, so an ``atol`` a user reasonably calls "loose" sits ABOVE it.
    Newton's first convergence test then passes at the incoming iterate, the driver returns without
    updating anything, and every step of the march does the same: the answer comes back finite,
    plausibly shaped, and exactly equal to the initial condition.

    That is the one failure this net could not see before, because it is not a non-convergence — every
    step is "converged" by the test it was given. What gives it away is that the residual at the solved
    state is BIT-IDENTICAL to the one at the incoming state, on every step at once: a solve that moved
    the iterate cannot reproduce its own starting residual exactly. Measured on a 2-D melt pool driven
    by a 1 Pa thermocapillary traction at ``atol=1e-2``: 20 steps, ``r_start == r_end == 1.4e-4``
    throughout, and a reported peak velocity of exactly 0.0 m/s.

    Deliberately requires ALL steps to be untouched. A march that solves anywhere has done real work,
    and a step that legitimately begins at a root is ordinary (a settled tail, an unloaded interval) —
    only a march that never moved at all is reporting its input back as an answer.
    """
    r_start = np.asarray(r_start, dtype=float)
    r_end = np.asarray(r_end, dtype=float)
    if r_start.size == 0 or not (r_end == r_start).all():
        return
    peak = float(np.max(r_start))
    if not (peak > 0.0):  # a genuinely exact root at every step -- nothing was there to solve
        return
    # The residual signature alone is not enough, because a step may legitimately BEGIN at a root: an
    # arc-length predictor on a linear path lands on the solution, so Newton correctly takes no update
    # and r_end == r_start at machine precision (measured 1.07e-12 .. 2.68e-12 over four steps). What
    # distinguishes that from the pathology is the TRAJECTORY -- the claim being made here is that it is
    # the initial state. So the states decide, and without them there is no evidence to raise on.
    if unchanged is not None:
        if not unchanged:
            return
    elif states is None:
        return
    else:
        s = np.asarray(states)
        if isinstance(states, jax.core.Tracer) or s.size == 0 or not np.all(s == s[0]):
            return
    raise RuntimeError(
        f"fem.solve: the {what} returned its INITIAL STATE unchanged — no step took a single Newton "
        f"update. Every step's residual passed the convergence test at the incoming iterate "
        f"(largest step residual {peak:.3e}, against atol + rtol*||r(u_prev)|| = {float(np.max(bound)):.3e}), "
        f"so the driver returned without solving and the trajectory is the initial condition. The "
        f"tolerance is above this form's residual scale, not the solution: tighten atol well below "
        f"{peak:.3e} (atol={atol:g}, rtol={rtol:g}), or non-dimensionalise the weak form so its "
        f"residual is O(1). This is NOT a converged answer."
    )


def _pilot_schedule(
    path,
    limits,
    tau_pts,
    u0,
    buffers0,
    sbuffers0,
    step_once,
    param_args,
    dtype,
    op=None,
    solve_fn=None,
    root_of=None,
    cached=None,
    tau_prev0=0.0,
):
    """March EAGERLY with rejection; return ``(schedule, states)`` — the accepted τ values and the
    solution at each of them.

    A step is rejected when the per-step solve fails to converge or when any limited field moved more
    than its tolerance. Rejection halves the step; a comfortable step grows it.

    The step is **compiled once** and reused across attempts. Left uncompiled, every attempt paid its
    own trace and compile: measured on the phase-field SENT problem, an eager step cost ~5x the same
    step inside the replay scan, which made the pilot most of the adaptive run.

    Compiling it costs the eager convergence check, though — ``newton_krylov`` skips its guard under a
    trace, by design, because the test cannot concretise there. So the rejection signal is *returned*
    rather than raised: the compiled step hands back the residual norm and the tolerance it was judged
    against, and this loop compares them concretely. That is the more explicit arrangement anyway; the
    exception it replaces was being caught by type.
    """
    lo, hi = float(tau_pts[0]), float(tau_pts[-1])
    span = hi - lo
    if span <= 0:
        return np.asarray(tau_pts, dtype=float), [u0]

    import jax as _jax

    def _attempt(u_prev, bufs, sbufs, tau_k, tau_prev, pargs):
        """One step plus the numbers the acceptance test needs — all inside one compiled program.

        Both norms are for the SAME equation (the step's own, with the pre-roll buffers), one at the
        incoming iterate and one at the solved state, so the caller can judge the step by both a
        reduction and the driver's absolute floor -- see ``_accept_bound``.

        It must be the function the driver actually ROOT-FINDS, not ``op.residual``. Under
        ``field.bounds(lo, hi)`` those differ: the driver solves the min-map, and on an active bound the
        bare residual is non-zero *by construction* (it is the constraint multiplier), so it never falls
        however well the step solved. Scoring against it made every step of a bounded march look
        unconverged, and since a rejection only shrinks the step -- which cannot release a bound -- the
        pilot cut to its floor and blamed an unstable branch. Measured on the 3-D SENT march, which
        died at τ=0 with the limit satisfied (overshoot ×0)."""
        args = {"__history__": bufs, "__surface_history__": sbufs, "__loadpath__": {}, "__tau_prev__": tau_prev, **pargs}
        _res = lambda uu: op.residual(uu, args, tau_k)  # noqa: E731
        root_fn, u_ref = root_of(_res, u_prev, pargs)
        r_before = jnp.linalg.norm(jnp.asarray(root_fn(u_ref)))
        u, nb, nsb = step_once(u_prev, bufs, sbufs, tau_k, {}, pargs, tau_prev=tau_prev)
        r_after = jnp.linalg.norm(jnp.asarray(root_fn(u)))
        return u, nb, nsb, r_before, r_after

    # `cached` (the march's per-operator cache) keeps the compiled attempt across solves, as for the scan.
    _attempt_c = (
        (cached or (lambda _name, build: build()))("attempt", lambda: _jax.jit(_attempt)) if op is not None else _attempt
    )
    dtau = float(path.dt0) if path.dt0 is not None else span / max(1, len(tau_pts) - 1)
    dtau_min = span * 1e-8
    shrink, grow = float(path.shrink), float(path.grow)
    max_steps = int(path.max_steps)

    _rtol_a, _atol_a = getattr(solve_fn, "tolerances", None) or _MARCH_FALLBACK_TOL
    root_of = root_of if root_of is not None else (lambda res, up, pargs=None: (res, up))

    def _accept_bound(r_before):
        """How small ``||r_after||`` must be for a trial step to count as solved.

        It needs the ABSOLUTE term, and that is the whole subtlety. A pure reduction test
        (``r_after <= tol * r_before``) is self-defeating here: shrinking the step leaves the previous
        state closer to equilibrium at the new τ, so ``r_before`` falls with ``dtau`` and the bar drops
        with it. Every cut then makes acceptance strictly HARDER, and a step rejected once spirals to
        the floor and reports an unstable branch whatever the real cause was — observed on the SENT
        march, which died at τ=0 with the limit satisfied (overshoot ×0) purely on this test.

        So it is the same ``atol + rtol*r`` the driver itself uses, at the driver's own tolerances: this
        gate can then only accept what the driver would call converged, and it cannot ask for a residual
        smaller than the solve was ever going to deliver."""
        return _atol_a + _rtol_a * max(r_before, 0.0)

    def _changed_too_much(u_new, u_old):
        """The largest per-limit overshoot ratio (<= 1 means every field is inside its bound)."""
        worst = 0.0
        for idx, tol in limits:
            d = np.abs(np.asarray(u_new) - np.asarray(u_old))
            d = float(d.max()) if idx is None else float(d[idx].max())
            worst = max(worst, d / max(tol, 1e-300))
        return worst

    # The first point of the declared grid is a solved step in the fixed march too (the virgin state at
    # the starting load), so the schedule starts there and no acceptance test applies to it.
    u, bufs, sbufs = u0, buffers0, sbuffers0
    u, bufs, sbufs, _rb0, _ra0 = _attempt_c(
        u, bufs, sbufs, jnp.asarray(lo, dtype), jnp.asarray(tau_prev0, dtype), param_args
    )
    schedule, states = [lo], [u]
    tau = lo
    attempts = 0
    while tau < hi - 1e-12 * max(1.0, abs(hi)):
        if attempts >= max_steps:
            raise RuntimeError(
                f"jno.fem: adaptive load stepping used its budget of max_steps={max_steps} attempts and "
                f"reached only τ={tau:.6g} of {hi:.6g}. Raise max_steps, or loosen `limit`."
            )
        attempts += 1
        dt = min(dtau, hi - tau)
        trial = tau + dt
        try:
            u_try, bufs_try, sbufs_try, r_before, r_after = _attempt_c(
                u, bufs, sbufs, jnp.asarray(trial, dtype), jnp.asarray(tau, dtype), param_args
            )
            ratio = _changed_too_much(u_try, u)
            # The compiled step cannot raise on non-convergence (the guard needs a concrete value and
            # there is none under a trace), so the two residual norms come back and the test happens
            # here — as a REDUCTION, which is the only scale-free way to ask it.
            converged = bool(np.all(np.isfinite(np.asarray(u_try)))) and float(r_after) <= _accept_bound(float(r_before))
        except RuntimeError:  # a driver that still raises eagerly (a non-compiled solve_fn) -- same signal
            ratio, converged = np.inf, False
        if converged and ratio <= 1.0:
            u, bufs, sbufs = u_try, bufs_try, sbufs_try
            tau = trial
            schedule.append(tau)
            states.append(u)
            if ratio < 0.5:  # comfortably inside the bound -- reach for a bigger step
                dtau = min(dtau * grow, span)
            continue
        dtau = dt * shrink
        if dtau < dtau_min:
            raise RuntimeError(
                f"jno.fem: adaptive load stepping cut the step to {dtau:.3g} (below the floor {dtau_min:.3g}) "
                f"at τ={tau:.6g} and still could not keep the solution change within `limit` "
                f"(overshoot x{ratio:.3g}). That is the signature of an UNSTABLE branch, not of a step "
                "that is merely too big: under load control a snap-back has no nearby equilibrium, so no "
                "amount of load-step refinement finds one. Loosen `limit` to accept the jump, or drive "
                "the path by arc length instead of by the load: fem.solve(tau=jno.solve.arclength(ds=...)), "
                "which solves for the load factor and can turn around. Note arc-length does not yet "
                "compose with nonlinear=jno.solve.staggered(...) -- an alternate-minimization energy "
                "(phase-field fracture) still has no instrument here."
            )
    return np.asarray(schedule, dtype=float), states
