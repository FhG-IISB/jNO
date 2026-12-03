"""The problems of a partitioned coupling, one adapter per solver kind (``jno.fem``, ``jno.fdm``, ``jno.fvm``).

Based on:
    Bungartz, H.-J. et al. (2016). preCICE - A fully parallel library for multi-physics surface coupling.
    Computers & Fluids 141, 250-258 (the participant / interface-data model).

A participant answers the questions the coupling driver asks of every problem, whatever its discretisation:

- which unknowns are its own (``owns``), so an interface condition can be split by who it belongs to;
- the interface a boundary tag of its mesh carries (``interface``);
- a *data field* on its mesh, a nodal field the driver fills between solves with what the other participants
  said (``data``), and the problem rebuilt with conditions that read it (``rebuild``);
- a solve with given data (``solve``);
- the value of one of its own expressions at its interface nodes (``sample``): a value is evaluated there, a
  flux is read from the discretisation's own discrete flux (the boundary-face rule of a finite volume, the
  boundary stencil of a finite difference, the consistent reaction of a finite element).
"""

from __future__ import annotations

import numpy as np

from .._strong_form import _iter, _map_children, _unwrap
from ..utils.sets import unique_values
from .transfer import Interface


def _derivative_nodes():
    from ..trace import Hessian, Jacobian

    return (Jacobian, Hessian)


def has_derivative(expr, owns) -> bool:
    """Does ``expr`` differentiate an unknown that ``owns`` claims (a flux-type expression)?"""

    def walk(n):
        n = _unwrap(n)
        if isinstance(n, _derivative_nodes()) and mentions(n.target, owns):
            return True
        return any(walk(c) for c in _iter(n))

    return walk(expr)


def mentions(expr, owns) -> bool:
    """Does ``expr`` contain an unknown that ``owns`` claims?"""

    def walk(n):
        n = _unwrap(n)
        if owns(n):
            return True
        return any(walk(c) for c in _iter(n))

    return walk(expr)


def evaluate_at(expr, points, leaf, normals=None, t=None, domain=None):
    """``expr`` at ``points`` ``(m, dim)``: every unknown ``leaf`` claims is replaced by the ``(m, c)`` values it
    returns, the spatial coordinates read ``points``, a normal reads ``normals`` and the time ``t``. For value
    expressions (no derivative of an unknown) of any participant, at its interface nodes."""
    import jax.numpy as jnp

    from .._fvm.trace import _is_normal
    from .._strong_form import _context_leaf, _iter_variables
    from ..trace_evaluator import TraceEvaluator

    m = int(points.shape[0])
    leaves = {}

    def rewrite(node):
        n = _unwrap(node)
        value = leaf(n)
        if value is not None:
            tag = f"cpl_leaf_{len(leaves)}"
            leaves[tag] = jnp.asarray(value).reshape(m, -1)
            return _context_leaf(tag, None, domain)
        if isinstance(n, _derivative_nodes()):
            raise NotImplementedError("coupling: a derivative here is read from the discretisation, not evaluated.")
        return _map_children(n, rewrite)

    expr = rewrite(expr)
    context = {"__time__": jnp.full((m, 1), 0.0 if t is None else t)}
    for v in _iter_variables(expr):
        if v.tag in leaves or v.tag in context:
            continue
        if _is_normal(v):
            if normals is None:
                raise ValueError("coupling: this expression reads a normal, which the interface does not carry.")
            context[v.tag] = jnp.asarray(normals)
        elif getattr(v, "axis", "spatial") == "spatial":
            context[v.tag] = jnp.asarray(points)
        elif getattr(v, "axis", None) == "temporal":
            context[v.tag] = jnp.full((m, 1), 0.0 if t is None else t)
    context.update(leaves)
    return TraceEvaluator(params={}).evaluate(expr, context=context, var_bindings={})


def _tracing(*args):
    """Is this call inside a trace (a compiled program, a gradient), or are any of ``args`` traced?"""
    import jax
    import jax.numpy as jnp

    leaves = jax.tree_util.tree_leaves(args)
    return isinstance(jnp.zeros(()) + 0, jax.core.Tracer) or any(isinstance(x, jax.core.Tracer) for x in leaves)


def _compiled(cache, key, run, *args):
    """``run(*args)``: compiled once per ``key`` and reused when called eagerly; inside a trace (a coupling window
    compiled whole, a gradient) called directly, since the enclosing program compiles it anyway. A cached jitted
    closure traced first inside another program and then called eagerly ran one input buffer short under JAX 0.10.1
    ("Execution supplied 822 buffers but compiled program expected 823"; git-bug 2eb8fac)."""
    import jax

    if _tracing(*args):
        return run(*args)
    fn = cache.get(key)
    if fn is None:
        fn = cache[key] = jax.jit(run)
    return fn(*args)


class Participant:
    """What the driver needs of one problem; subclasses implement it per discretisation."""

    kind = "?"
    #: Can it receive a flux condition (a Neumann data field)? A side that cannot takes the value condition.
    takes_flux = True

    def __init__(self, problem):
        self.problem = problem
        self.domain = problem.domain
        self.points = np.asarray(self.domain.mesh_connectivity["points"], dtype=float)
        self.dim = int(getattr(self.domain, "dimension", self.points.shape[1]))
        self.points = self.points[:, : self.dim]
        self._interfaces = {}

    def __repr__(self):
        return f"<{self.kind} participant>"

    # -- structure ------------------------------------------------------------------------------------
    def owns(self, node) -> bool:
        raise NotImplementedError

    def interface(self, tag, measure=None) -> Interface:
        key = (tag, measure if isinstance(measure, (str, type(None))) else id(measure))
        if key not in self._interfaces:
            self._interfaces[key] = Interface.of(self.domain, tag, measure)
        return self._interfaces[key]

    def constraints(self):
        raise NotImplementedError

    def rebuild(self, extra):
        """The problem with the ``extra`` conditions appended to its own."""
        raise NotImplementedError

    # -- data -------------------------------------------------------------------------------------------
    def data(self, name):
        """A new nodal data field on this mesh: ``(node, setter)``. ``node`` goes into a condition; the setter
        takes ``(values, problem)`` (one value per mesh node) and returns what :meth:`solve` needs for it."""
        raise NotImplementedError

    def nodal(self, iface, values):
        """Interface-node values ``(m,)`` spread to a full nodal field (zero off the interface); traceable."""
        import jax.numpy as jnp

        values = jnp.asarray(values).reshape(-1)
        return jnp.zeros(self.points.shape[0], values.dtype).at[jnp.asarray(iface.nodes)].set(values)

    def essential(self, problem=None) -> bool:
        """Does the problem hold an essential (value) condition of its own? A steady problem without one, given
        only fluxes on its interfaces, is singular (a floating subdomain)."""
        raise NotImplementedError

    def transient(self, problem=None) -> bool:
        raise NotImplementedError

    def autonomous(self) -> bool:
        """Do the problem's own conditions and coefficients leave time alone (no explicit ``t`` outside a time
        derivative)? Then, with its interface data held over a window, a window gives the same result at any
        start time, and one compiled window march serves them all."""
        from ..trace import Hessian, Jacobian, TemporalDerivative, Variable

        def walk(n):
            n = _unwrap(n)
            if isinstance(n, (TemporalDerivative, Jacobian, Hessian)):
                return walk(n.target)
            if isinstance(n, Variable):
                return getattr(n, "axis", None) == "temporal"
            return any(walk(c) for c in _iter(n))

        return not any(walk(c) for c in self.constraints())

    def march(self, problem, state, t0, window, data, time=None, params=None, flux=None):
        """``(end, frames)``, or ``(end, frames, means)`` when ``flux`` is given and taken: the state after the window ``[t0, t0 + window]`` from ``state``, the data held
        over it, the states at the problem's own steps from the window's start, ``(n_steps + 1, n)`` (a flux it
        sends is, failing ``means``, their mean over the window), or ``None`` when it sends its end state's flux.
        ``flux`` (a list of ``(expr, tag, interface)``) asks an explicit or IMEX march for the window mean of each
        flux as its own scheme integrates it, over its stages; ``means`` is the list of them (nodal values like
        :meth:`sample`'s). ``params`` (``{layer_id: value}``) gives
        trainable parameters their (possibly traced) values, as in :meth:`solve`."""
        raise NotImplementedError

    stage_flux = False  # does march(flux=) return the stage quadrature of the flux?

    @staticmethod
    def _frames(traj, means=None):
        """``(end, frames)`` of a window's trajectory ``(n_steps + 1, n)``, and ``means`` when given."""
        return (traj[-1].reshape(-1), traj) if means is None else (traj[-1].reshape(-1), traj, means)

    def initial(self, problem):
        """The state its initial condition gives."""
        raise NotImplementedError

    def _span(self, t0, window):
        return (0.0, float(window)) if self.autonomous() else (float(t0), float(t0) + float(window))

    # -- solving and reading back -----------------------------------------------------------------------
    def trainables(self, problem) -> set:
        """The layer ids of the parameters ``problem`` reads (what ``params=`` may name)."""
        raise NotImplementedError

    def param_nodes(self, problem):
        """``[(layer_id, node)]`` of the trainable parameters ``problem`` reads (with an optimizer): the arguments of a
        coupled solve's trace node, each evaluating to the value ``params=`` takes."""
        raise NotImplementedError

    def solve(self, problem, data, x0=None, params=None):
        """The steady state with the interface ``data`` (what :meth:`data`'s setters return). ``params``
        (``{layer_id: value}``) gives the problem's trainable parameters their values; data and parameters are
        traced inputs, so the solve runs under ``jax.jit`` and differentiates by both."""
        raise NotImplementedError

    def sample(self, problem, state, expr, tag, iface, data=None, params=None):
        """``expr`` (one of this participant's own expressions) at the interface nodes, ``(m,)``; ``data`` the
        participant's current interface data (its boundary conditions read them), ``params`` as in :meth:`solve`."""
        raise NotImplementedError


class _StrongForm(Participant):
    """``jno.fdm`` and ``jno.fvm``: unknowns are ``domain.unknown()`` fields, data fields are nodal parameters."""

    def owns(self, node) -> bool:
        from ..trace import ModelCall

        n = _unwrap(node)
        return isinstance(n, ModelCall) and any(n.model is w for w in self.problem.unknowns)

    def constraints(self):
        return list(self.problem._constraints)

    def essential(self, problem=None) -> bool:
        p = problem or self.problem
        return bool(getattr(p, "_dirichlet", None)) or bool(getattr(p, "_pins", None))

    def transient(self, problem=None) -> bool:
        return bool(getattr(problem or self.problem, "_transient", False))

    def data(self, name):
        import jax.numpy as jnp

        import jno

        node = jno.np.parameter((self.points.shape[0],), name=name)  # no optimizer: data, the solve stays eager
        self.__dict__.setdefault("_data_nodes", {})[node.model.layer_id] = node

        def setter(values, problem=None):
            return {node.model.layer_id: jnp.asarray(values)}

        return node, setter

    def trainables(self, problem) -> set:
        return set(problem._trainable_params())

    def param_nodes(self, problem):
        return [(lid, problem._trainable_arg(n)) for lid, n in problem._trainable_params().items()]

    def _scope(self, problem, data, params=None):
        """``extra_params`` for ``data`` (``{layer_id: values}``) and ``params`` (``{layer_id: value}`` of trainable
        parameters): each one's module holding its (possibly traced) value."""
        nodes = self.__dict__.get("_data_nodes", {})
        scope = {lid: problem._trainable_module(nodes[lid], v) for lid, v in data.items()}
        if params:
            trainable = problem._trainable_params()
            missing = sorted(set(params) - set(trainable))
            if missing:
                raise ValueError(f"coupling: params= names layer ids {missing}, which are not trainable in this problem.")
            scope.update({lid: problem._trainable_module(trainable[lid], v) for lid, v in params.items()})
        return scope

    def solve(self, problem, data, x0=None, params=None):
        """One steady solve with the data as traced inputs of a solve compiled once per problem: a new value of the
        interface data is a new argument, not a new program (a module swap would change the problem's fingerprint
        and recompile: measured 1.4 s per coupling iteration on a 246-cell slab, against milliseconds)."""
        import jax
        import jax.numpy as jnp

        from .. import solve as _solve

        params = params or {}
        keys, pkeys = tuple(sorted(data)), tuple(sorted(params))

        def run(values, pvalues, x0):
            # a direct solve: exact to round-off, so the coupling can converge below an iterative solver's
            # tolerance, and robust on the traced path (matrix-free BiCGStab diverged on fdm flux rows there)
            scope = self._scope(problem, dict(zip(keys, values)), dict(zip(pkeys, pvalues)))
            return jnp.asarray(problem._steady_solve(x0=x0, extra_params=scope, linear=_solve.lu()))

        if x0 is not None and "_probe_state" not in problem.__dict__ and not isinstance(x0, jax.core.Tracer):
            # traced inside the compiled solve, the start cannot decide the Jacobian's stencil: record it concretely
            problem._probe_state = np.asarray(x0, dtype=float).reshape(-1)
        x0 = jnp.zeros(problem._Ntot) if x0 is None else jnp.asarray(x0).reshape(-1)  # one signature: no retrace
        cache = problem.__dict__.setdefault("_cpl_solve", {})
        return _compiled(cache, (keys, pkeys), run, [data[k] for k in keys], [params[k] for k in pkeys], x0).reshape(-1)


class FDMParticipant(_StrongForm):
    """A ``jno.fdm`` problem: data and parameters are traced inputs of its solve, as for jno.fvm."""

    kind = "fdm"

    def march(self, problem, state, t0, window, data, time=None, params=None, flux=None):
        """One window, with the data held over it (read through ``_override``, as jno.fvm's march reads them). Its
        steps are direct solves, as :meth:`solve` is: exact to round-off, so the coupling and its gradient are not
        limited by a Krylov tolerance."""
        import jax
        import jax.numpy as jnp

        from .. import solve as _solve

        span = self._span(t0, window)
        warmed = problem.__dict__.setdefault("_cpl_warmed", set())
        if (span, repr(time)) not in warmed and _tracing(state, data, params):
            # every structural decision of the march (linearity, sparsity, time variance, the time coefficients) made
            # on concrete values and cached, so the traced march reuses them: jno.fdm's own traced solve does the same
            with jax.ensure_compile_time_eval():
                problem._march(time=time, x0=jnp.asarray(self.initial(problem)), span=span, linear=_solve.lu())
        warmed.add((span, repr(time)))
        problem._override = self._scope(problem, data, params)
        try:
            x0 = jnp.asarray(state).reshape(-1)
            traj = problem._march(time=time, x0=x0, span=span, linear=_solve.lu())
        finally:
            problem._override = None
        traj = jnp.asarray(traj)
        return self._frames(traj.reshape(traj.shape[0], -1))

    def initial(self, problem):
        import jax.numpy as jnp

        if getattr(problem, "_time_order", 1) == 2:
            raise NotImplementedError("coupling: a u.tt problem marches [u; v]; its windows are not coupled yet.")
        return jnp.asarray(problem._initial_state()).reshape(-1)

    def rebuild(self, extra):
        import jno

        return jno.fdm(self.constraints() + list(extra))

    def sample(self, problem, state, expr, tag, iface, data=None, params=None):
        import jax.numpy as jnp

        u = jnp.asarray(state).reshape(-1)
        idx = np.asarray(iface.nodes)
        if has_derivative(expr, self.owns):  # the boundary stencil the flux conditions use
            import jax

            with jax.ensure_compile_time_eval():  # mesh work (normals, the stencil), concrete inside a trace too
                nodes, _ = problem._node_normals(tag)
                nodes = np.asarray(nodes, dtype=int)
                skeleton = problem._flux_skeleton(expr, nodes)
                k = problem._flux_owner(expr, nodes)
            scope = self._scope(problem, data or {}, params)
            out = problem._flux_row_fn(skeleton, scope, problem._ncomp[k])(u, None)
            out = jnp.asarray(out)
            return out[idx] if out.ndim == 1 else out[idx, 0]
        fields = u.reshape(problem._nf, problem._N).T  # (N, nf)

        def leaf(n):
            for k, w in enumerate(problem.unknowns):
                if self.owns(n) and _unwrap(n).model is w:
                    return fields[idx][:, list(problem._blocks_of(k))]
            return None

        return jnp.asarray(evaluate_at(expr, iface.points, leaf, domain=self.domain)).reshape(idx.size, -1)[:, 0]


class FVMParticipant(_StrongForm):
    kind = "fvm"

    def rebuild(self, extra):
        import jno

        return jno.fvm(self.constraints() + list(extra), centering=self.problem.graph.centering)

    def _flux_rows(self, problem, expr, tag, iface):
        """``rows(state, data, params)``: ``expr`` on the tag's boundary faces with the problem's own boundary rule
        (face values and normal derivatives as its fluxes see them), then lumped to the nodes:
        ``q_i = Σ_f a_fi F_f / Σ_f a_fi`` with ``a_fi = ∫_f φ_i dμ``, so ``Σ_i w_i q_i = Σ_f ∫_f F dμ`` exactly."""
        import jax.numpy as jnp

        faces = np.asarray(problem._region_faces(tag))
        A = jnp.asarray(self._attachment(problem, faces, iface))
        # how its boundary rule treats each condition is decided on concrete values, once; a problem sampled
        # before it was ever solved (a coupling's probe reads its initial state) has not decided it yet
        problem._decide_condition_affinity(problem._concrete_scope())

        def rows(state, data, params):
            return (A @ self._face_values(problem, state, expr, faces, data, params)) / A.sum(axis=1)

        return rows

    def sample(self, problem, state, expr, tag, iface, data=None, params=None):
        """:meth:`_flux_rows` at ``state``, compiled once per expression."""
        import jax.numpy as jnp

        data, params = data or {}, params or {}
        keys, pkeys = tuple(sorted(data)), tuple(sorted(params))
        rows = self._flux_rows(problem, expr, tag, iface)
        cache = problem.__dict__.setdefault("_cpl_sample", {})

        def run(state, values, pvalues):
            return rows(state, dict(zip(keys, values)), dict(zip(pkeys, pvalues)))

        args = (jnp.asarray(state), [data[k] for k in keys], [params[k] for k in pkeys])
        return _compiled(cache, (id(expr), tag, keys, pkeys), run, *args)

    stage_flux = True

    def march(self, problem, state, t0, window, data, time=None, params=None, flux=None):
        """One window, compiled once per window length: the data and the window's start time are traced inputs
        (the march reads the data through ``_override``, and the start as a shift of the clock a problem that reads
        time marches on, ``_time_shift``: it marches ``[0, window]``). An explicit or IMEX scheme with ``cfl=`` decides its
        substeps inside the program, from the state at the window's start, so every window runs the same one.
        ``flux`` (a list of ``(expr, tag, interface)``): the march also takes the window mean of each flux as its
        scheme integrates it over its stages (see :meth:`Participant.march`)."""
        import jax.numpy as jnp

        params = params or {}
        keys, pkeys = tuple(sorted(data)), tuple(sorted(params))
        span = (0.0, float(window))
        timed = not self.autonomous()
        state = jnp.asarray(state).reshape(-1)
        flux = list(flux or [])
        rows = [self._flux_rows(problem, e, tag, iface) for e, tag, iface in flux]
        sizes = [int(iface.weights.size) for _, _, iface in flux]

        def run(values, pvalues, x0, start):
            d, p = dict(zip(keys, values)), dict(zip(pkeys, pvalues))
            problem._override = self._scope(problem, d, p)
            problem._time_shift = start if timed else None
            try:
                if not rows:
                    traj = jnp.asarray(problem._march(time=time, x0=x0, span=span))
                    return traj.reshape(traj.shape[0], -1)
                f = lambda U, t: jnp.concatenate([r(U, d, p) for r in rows])  # noqa: E731
                traj, acc = problem._march(time=time, x0=x0, span=span, flux=f)
            finally:
                problem._override, problem._time_shift = None, None
            traj = jnp.asarray(traj)
            return traj.reshape(traj.shape[0], -1), acc / float(window)

        args = ([data[k] for k in keys], [params[k] for k in pkeys], state, jnp.asarray(t0 if timed else 0.0, state.dtype))
        fkey = tuple((id(e), tag) for e, tag, _ in flux)
        cache = problem.__dict__.setdefault("_cpl_march", {})
        out = _compiled(cache, (keys, pkeys, span, repr(time), fkey, timed), run, *args)
        if not rows:
            return self._frames(out)
        traj, mean = out
        return self._frames(traj, list(jnp.split(mean, np.cumsum(sizes)[:-1])))

    def initial(self, problem):
        import jax.numpy as jnp

        if getattr(problem, "_time_order", 1) == 2:
            raise NotImplementedError("coupling: a u.tt problem marches [u; v]; its windows are not coupled yet.")
        return jnp.asarray(problem._initial_values(problem._params_scope())).reshape(-1)

    def _face_values(self, problem, state, expr, faces, data, params=None):
        import jax.numpy as jnp

        g = problem.graph
        q = problem._split_dofs(state)
        qb = [qk[problem.ops.b_owner] for qk in q]
        ev = problem._evaluator(q, qb, None, problem._params_scope(self._scope(problem, data, params)))
        for i in range(problem.ops.boundary_passes):
            ev.solve_boundary(first=i == 0)
        if g.centering == "vertex":
            # A pinned (Dirichlet) vertex carries no normal derivative of its own: its row is the pin, so the
            # boundary rule never solves one. Read it from the vertex's least-squares gradient, exact for linear
            # fields (a conservative reaction would be better; see the commit).
            for k, cells, _ in problem._pins:
                Gk = problem.ops.cell_gradient(ev.q[k], ev.qb[k])
                gnk = jnp.einsum("fcd,fd->fc", Gk[problem.ops.b_owner], problem.ops.bn)
                mask = jnp.asarray(np.isin(np.asarray(g.b_owner), np.asarray(cells)))[:, None]
                ev.gn[k] = jnp.where(mask, gnk, ev.gn[k])
        return jnp.asarray(ev.rows_of(ev.values(expr, ("bfaces", faces)), ("bfaces", faces)))[:, 0]  # (n_faces,)

    def _attachment(self, problem, faces, iface):
        """``a_fi``: how much of boundary face ``f`` belongs to interface node ``i``."""
        import scipy.sparse as sp

        key = ("attach", tuple(faces[:4]), faces.size, id(iface))
        cache = self.__dict__.setdefault("_attach", {})
        if key in cache:
            return cache[key]
        g = problem.graph
        local = {int(n): i for i, n in enumerate(iface.nodes)}
        rows, cols, vals = [], [], []
        if g.centering == "vertex":  # a half-face belongs to its vertex
            from .transfer import _measure_fn

            mu = _measure_fn(iface.measure)(np.asarray(g.b_centroid[faces], float))
            for j, f in enumerate(faces):
                rows.append(local[int(g.b_owner[f])])
                cols.append(j)
                vals.append(float(np.linalg.norm(g.b_area[f])) * float(mu[j]))
        else:  # a facet's weight splits over its nodes as ∫_f φ_i dμ
            for j, f in enumerate(faces):
                nodes = [local[int(n)] for n in g.b_nodes[f]]
                sub = Interface.from_facets(
                    np.asarray(nodes), iface.points[nodes], np.arange(len(nodes))[None, :], iface.measure
                )
                for a, w in zip(nodes, sub.weights):
                    rows.append(a)
                    cols.append(j)
                    vals.append(w)
        A = sp.csr_matrix((vals, (rows, cols)), shape=(iface.points.shape[0], faces.size)).toarray()
        cache[key] = A
        return A


class FEMParticipant(Participant):
    kind = "fem"

    def owns(self, node) -> bool:
        from ..trace import TrialFunction

        n = _unwrap(node)
        n = getattr(getattr(n, "model", None), "__dict__", {}).get("_unknown_symbol") or n  # a `d.unknown()` field
        if not isinstance(n, TrialFunction):
            return False
        keys = getattr(self.problem, "_block_field_keys", None) or getattr(self.problem, "_trial_field_keys", None)
        return keys is not None and getattr(n, "field_key", None) in keys

    def constraints(self):
        return list(self.problem._constraints or [])

    def essential(self, problem=None) -> bool:
        return any(str(c).startswith("dirichlet") for c in (problem or self.problem).classification)

    def transient(self, problem=None) -> bool:
        return (problem or self.problem)._mode == "transient"

    def rebuild(self, extra):
        import jno

        return jno.fem(self.constraints() + list(extra), **(getattr(self.problem, "_fem_kwargs", None) or {}))

    def data(self, name):
        import jno

        node = jno.np.parameter(self.domain.variational_symbols()[0], name=name)  # a P1 field, valued at solve time
        node.model._runtime_field = True  # an essential value reads it per solve too, not frozen at build
        self.__dict__.setdefault("_data_names", set()).add(name)

        def setter(values, problem=None):
            import jax.numpy as jnp

            return {name: jnp.asarray(values)}

        return node, setter

    def _names(self, problem):
        """``{layer_id: name}`` of the runtime parameters the problem's forms read (trainable ones and data)."""
        exprs = getattr(problem._op, "runtime_parameter_exprs", None) or getattr(problem._op, "param_exprs", {})
        return {getattr(getattr(_unwrap(e), "model", None), "layer_id", None): n for n, e in exprs.items()}

    def trainables(self, problem) -> set:
        return set(self._names(problem)) - {None}

    def param_nodes(self, problem):
        exprs = getattr(problem._op, "runtime_parameter_exprs", None) or getattr(problem._op, "param_exprs", {})
        out = []
        for e in exprs.values():
            model = getattr(_unwrap(e), "model", None)
            if getattr(model, "_opt_fn", None) is not None:  # trainable: it has an optimizer (data have none)
                out.append((model.layer_id, e))
        return out

    def _args(self, problem, data, params=None, with_data=True):
        """The runtime arguments of the problem's forms: the data by their field names, the trainable parameters
        (``{layer_id: value}``) by the names the forms know them by, and every other parameter at its stored value,
        as a strong-form problem reads it (fem.solve wants a value for each one; fem.eval reads a missing one as 0).
        ``with_data=False`` leaves the data fields out."""
        import jax.numpy as jnp

        args = dict(data)
        if params:
            names = self._names(problem)
            missing = sorted(set(params) - set(names))
            if missing:
                raise ValueError(f"coupling: params= names layer ids {missing}, which this jno.fem problem does not read.")
            args.update({names[lid]: v for lid, v in params.items()})
        data_names = self.__dict__.get("_data_names", set())
        exprs = getattr(problem._op, "runtime_parameter_exprs", None) or getattr(problem._op, "param_exprs", {})
        for name, e in exprs.items():
            if name in args or (not with_data and name in data_names):
                continue
            value = getattr(getattr(getattr(_unwrap(e), "model", None), "module", None), "value", None)
            if value is not None:
                args[name] = jnp.asarray(value)
        return args

    def solve(self, problem, data, x0=None, params=None):
        """A direct solve, as the strong-form participants' and this one's window steps: exact to round-off, so the
        coupling converges below an iterative solver's tolerance (fem's default BiCGStab stalled a coupling with a
        floating fem middle at 2e-8)."""
        import jax.numpy as jnp

        from .. import solve as _solve

        op = getattr(problem, "_op", None)
        mf = getattr(op[0] if isinstance(op, tuple) and op else op, "matrix_free", False)
        # an unstored operator (jno.fem(matrix_free=True)) has nothing to factor: a Krylov solve to round-off level
        linear = _solve.bicgstab(tol=1e-13) if mf else _solve.lu()
        kw = {"precond": __import__("jno").precond.jacobi()} if mf else {}
        out = problem.solve(linear=linear, **kw, **self._args(problem, data, params))
        out = out.fn() if hasattr(out, "fn") else out
        return jnp.asarray(out).reshape(-1)

    def march(self, problem, state, t0, window, data, time=None, params=None, flux=None):
        """One window of the FEM's own time block: its step solvers (a direct step, composed once per scheme), a
        window copy of the block from ``state``, and the data as the runtime arguments. Going through
        ``fem.solve`` composed new step solvers on every call, a new compiled-march key each time (0.5 s a window,
        90 % of a contact coupling)."""
        import jax.numpy as jnp

        from .. import solve as _solve
        from ..utils.solver.backend_blocks import _block_time_grid, _default_transient_integrate, window_block
        from ..utils.solver.solver_api import compose_transient_step_solvers

        block = problem._op
        cache = problem.__dict__.setdefault("_cpl_steppers", {})
        key = repr(time)
        if key not in cache:
            cache[key] = compose_transient_step_solvers(None, _solve.lu(), None, problem, block, time)
        lin_s, nonlin_s = cache[key]
        win = window_block(block, self._span(t0, window), jnp.asarray(state).reshape(-1), who="coupling")
        args = {k: jnp.asarray(v) for k, v in self._args(problem, data, params).items()}
        grid = _block_time_grid(win)
        if time is not None:
            ys = time.integrate(win, args, grid, linear_solve=lin_s, nonlinear_solve=nonlin_s)
        else:
            ys = _default_transient_integrate(win, args, grid, linear_solve=lin_s, nonlinear_solve=nonlin_s)
        ys = jnp.asarray(ys)
        return self._frames(ys.reshape(ys.shape[0], -1))

    def initial(self, problem):
        import jax.numpy as jnp

        return jnp.asarray(problem._op.state0).reshape(-1)

    def _field_nodal(self, problem, state, field):
        """A scalar P1 field's nodal values from the DOF vector."""
        import jax.numpy as jnp

        sl = problem.blocks[problem.block_index(field)]
        vals = jnp.asarray(state).reshape(-1)[sl.start : sl.stop]
        if vals.size != self.points.shape[0]:
            raise NotImplementedError(
                "coupling: an interface reads a jno.fem field as P1 nodal values; this field has "
                f"{vals.size} DOFs on a mesh of {self.points.shape[0]} nodes (higher order or vector)."
            )
        return vals

    def weak_terms(self, problem):
        """The problem's own weak terms (those with a test function): their free residual at a state is the
        consistent reaction, whose interface rows are the natural flux ``∫ N φ_i``."""
        from ..trace import TestFunction

        def has_test(n):
            n = _unwrap(n)
            return isinstance(n, TestFunction) or any(has_test(c) for c in _iter(n))

        return [c for c in self.constraints() if has_test(c)]

    def split_terms(self, problem):
        """``(stiffness, mass)``: the weak terms without their ``u.t`` parts, and those parts with ``u.t`` read as
        ``u``. The free residual of the first at ``u`` is ``K u``, of the second at ``w`` the mass action ``M w`` (``M``
        before any essential row is eliminated, which the block's own is not). ``fem.eval`` on the weak terms as
        they are does not read ``u.t`` as zero but as a small spurious value, so a transient flux needs the split."""
        from ..utils.solver.time_route import _strip_temporal_trial_derivative
        from ..utils.solver.weak_form import _apply_sign, _contains_temporal_derivative, _split_additive_terms

        stiff, mass = [], []
        for c in self.weak_terms(problem):
            for sign, sub in _split_additive_terms(problem.domain, getattr(c, "expr", c)):
                term = _apply_sign(problem.domain, sign, sub)
                if _contains_temporal_derivative(sub):
                    mass.append(_strip_temporal_trial_derivative(term))
                else:
                    stiff.append(term)
        return stiff, mass

    def check_step_flux(self, problem, time):
        """Raise unless a flux read from this problem's steps is exact: backward Euler (the default step, or
        ``jno.solve.theta(1)``) on a mass that does not depend on the state."""
        from ..utils.solver.timeschemes import _ThetaScheme

        block = problem._op
        theta = float(block.metadata.get("theta", 1.0)) if getattr(block, "metadata", None) else 1.0
        if time is not None:
            theta = time.theta if isinstance(time, _ThetaScheme) else None
        if theta != 1.0 or getattr(block, "mass_residual", None) is not None or getattr(block, "time_order", 1) == 2:
            raise NotImplementedError(
                "coupling: a transient jno.fem problem sends a flux read from its backward Euler steps "
                "(M (u_n - u_{n-1})/dt + K u_n at the interface rows); this one steps with "
                f"{time if time is not None else 'its assembled scheme'} or has a state-dependent mass. Use "
                "backward Euler (jno.solve.theta(1.0)) and a mass without the unknown, or give the flux side "
                "to the other problem (dirichlet=...)."
            )

    def sample(self, problem, state, expr, tag, iface, data=None, params=None, prev=None):
        """As :meth:`Participant.sample`. A flux of a transient problem is the reaction of its backward Euler step
        and needs the state ``prev = (u_{n-1}, dt)`` that step started from: it is ``M (u_n - u_{n-1})/dt + K u_n``
        (the mass action is the ``u.t`` part of the residual). Without ``prev`` only the ``K u_n`` part is read
        (the flux at a start state, whose time derivative is not known)."""
        import jax.numpy as jnp

        from ..utils.solver.backend_blocks import _algebraic_rows

        if has_derivative(expr, self.owns):
            # the natural flux, read as the consistent reaction ∫ N φ_i over the interface, per unit weight
            transient = self.transient(problem)
            terms, mass = self.split_terms(problem) if transient else (self.weak_terms(problem), [])
            total = terms[0]
            for c in terms[1:]:
                total = total + c
            # the problem's own weak terms never read the interface data (those are in the received conditions):
            # only the parameters are arguments (read as 0 when missing: a trainable conductivity's reaction was 0)
            args = self._args(problem, {}, params, with_data=False)
            r = jnp.asarray(problem.eval(total, jnp.asarray(state), args=args or None))
            if prev is not None and transient and mass:
                before, dt = prev
                rate = (jnp.asarray(state).reshape(-1) - jnp.asarray(before).reshape(-1)) / dt
                r = r + jnp.asarray(problem.eval(mass, rate, args=args or None))
                # The step's own equations drop the mass rows and columns of the essential nodes (they carry no
                # time derivative): the free rows beside such a node never see its change. The heat that goes
                # into them is the node's, so it is counted with the reaction: the total over the interface is
                # then exactly the heat the problem took in, and a receiver that gives it back conserves it.
                block = problem._op
                M = block.M if block.M is not None else block.mass(block.t0, args or {})
                free = jnp.where(_algebraic_rows(M, M.shape[0], r.dtype), 0.0, 1.0)
                r = r + jnp.asarray(problem.eval(mass, free, args=args or None)) * rate * (1.0 - free)
            field = self._flux_field(expr)
            sl = problem.blocks[problem.block_index(field)]
            # loads ∫ N φ_i -> the density whose loads they are (the interface mass, not the lumped weights,
            # so a linear flux comes back exactly)
            return jnp.asarray(iface.project(r[sl.start : sl.stop][iface.nodes]))

        def leaf(n):
            if self.owns(n):
                return self._field_nodal(problem, state, _unwrap(n))[iface.nodes]
            return None

        return jnp.asarray(evaluate_at(expr, iface.points, leaf, domain=self.domain)).reshape(-1)

    def _flux_field(self, expr):
        """The field whose flux ``expr`` is: the one it differentiates (a thermal stress also reads T, undifferentiated)."""
        found = []

        def collect(n):
            n = _unwrap(n)
            if self.owns(n):
                found.append(n)
            for c in _iter(n):
                collect(c)

        def walk(n):
            n = _unwrap(n)
            if isinstance(n, _derivative_nodes()):
                collect(n.target)
                return
            for c in _iter(n):
                walk(c)

        walk(expr)
        keys = {getattr(f, "field_key", None) for f in found}
        if len(keys) != 1:
            raise NotImplementedError("coupling: a jno.fem flux on an interface must be the flux of one field.")
        return found[0]


class SpectralParticipant(_StrongForm):
    """A ``jno.spectral`` problem. Its interface is the face nodes of its unknown's grid; what it sends is read from
    its own basis (a flux is the spectral normal derivative), and to another spectral side its data cross by
    spectral interpolation along the face (:meth:`spectral_interp`), so two spectral sides keep spectral accuracy
    whatever their node counts. Data to or from a mesh side cross by the usual maps over its face nodes."""

    kind = "spectral"

    def __init__(self, problem):
        self.problem = problem
        self.domain = problem.domain
        grids = {problem._grid_of(u) for u in problem.unknowns}
        if len(grids) != 1:
            raise NotImplementedError("coupling: a jno.spectral problem with unknowns on several grids is not coupled yet.")
        self.grid = grids.pop()
        self.points = np.asarray(self.grid.points, dtype=float)
        self.dim = self.grid.ndim
        self._interfaces = {}
        self._faces = {}

    def _face(self, tag):
        from .._spectral.domain import FACE_NAMES, region_points

        hit = self._faces.get(tag)
        if hit is None:
            region = self.problem._region_of(tag)
            names = FACE_NAMES.get(self.dim, ())
            axis = next((i for i, pair in enumerate(names) if region in pair), None)
            if axis is None:
                raise ValueError(f"coupling: a spectral interface is a face of the box (left, right, ...); got {region!r}.")
            pts, idx, _ = region_points(self.grid, region)
            hit = self._faces[tag] = (axis, np.asarray(idx), np.asarray(pts))
        return hit

    def interface(self, tag, measure=None):
        key = (tag, measure if isinstance(measure, (str, type(None))) else id(measure))
        if key not in self._interfaces:
            axis, idx, pts = self._face(tag)
            others = [i for i in range(self.dim) if i != axis]
            shape = tuple(self.grid.shape[i] for i in others)
            local = np.arange(idx.size).reshape(shape)
            if len(others) == 1:
                facets = np.stack([local[:-1], local[1:]], axis=1)
            else:
                a, b = local[:-1, :-1].ravel(), local[1:, :-1].ravel()
                c, d = local[1:, 1:].ravel(), local[:-1, 1:].ravel()
                facets = np.stack([a, b, c, d], axis=1)
            self._interfaces[key] = Interface.from_facets(idx, pts, facets, measure)
        return self._interfaces[key]

    def spectral_interp(self, tag, points):
        """``(m, n_face)``: the face values' spectral interpolant at ``points`` (the other side's interface nodes)."""
        axis, idx, _ = self._face(tag)
        others = [i for i in range(self.dim) if i != axis]
        pts = np.asarray(points, dtype=float)
        H = None
        for i in others:
            L = self.grid.axes[i].interp_matrix(pts[:, i])
            H = L if H is None else np.einsum("mi,mj->mij", H, L).reshape(pts.shape[0], -1)
        return H

    def march(self, problem, state, t0, window, data, time=None, params=None):
        import jax.numpy as jnp

        span = self._span(t0, window)
        problem._override = self._scope(problem, data, params)
        try:
            traj = problem._march(time=time, x0=jnp.asarray(state).reshape(-1), span=span)
        finally:
            problem._override = None
        traj = jnp.asarray(traj)
        return self._frames(traj.reshape(traj.shape[0], -1))

    def initial(self, problem):
        import jax.numpy as jnp

        return jnp.asarray(problem._initial_state()).reshape(-1)

    def rebuild(self, extra):
        import jno

        return jno.spectral(self.constraints() + list(extra))

    def solve(self, problem, data, x0=None, params=None):
        import jax.numpy as jnp

        from .. import solve as _solve

        scope = self._scope(problem, data, params)
        x0 = None if x0 is None else jnp.asarray(x0).reshape(-1)
        linear = _solve.dense() if problem._Ntot <= 4096 else None
        return jnp.asarray(problem._steady_solve(x0=x0, extra_params=scope, linear=linear)).reshape(-1)

    def sample(self, problem, state, expr, tag, iface, data=None, params=None):
        import jax.numpy as jnp

        scope = {
            **problem._params_scope(self._scope(problem, data or {}, params)),
            **problem._inject(jnp.asarray(state).reshape(-1)),
        }
        vals = problem._evaluate_on(expr, self.grid, scope, None, {})
        return jnp.asarray(vals)[np.asarray(iface.nodes), 0]


class FEMHighOrderParticipant(FEMParticipant):
    """A ``jno.fem`` problem whose one scalar field is of order >= 2 (P2, the GLL spectral elements Q_k): its
    interface is the field's own nodes on the tagged edges (:class:`EdgeInterface`), what it sends is read with the
    edge's Lagrange basis (:meth:`edge_interp`) and a flux by the field's nodal quadrature, and what it receives
    is a value per field node. It takes the VALUE condition of a Dirichlet-Neumann pair (a received flux would
    need a data field in the field's own space). 2-D."""

    takes_flux = False

    def __init__(self, problem):
        super().__init__(problem)
        if self.dim != 2:
            raise NotImplementedError(
                "coupling: a high-order (order >= 2) jno.fem side couples in 2-D only so far (its interface edges "
                "carry the field's nodes; faces in 3-D are not built). Use a P1 field for this side."
            )
        self.points = np.asarray(problem.field_points[0], dtype=float)[:, : self.dim]
        self._order = int(problem._native_field_orders[0])
        self._cells = np.asarray(problem._native_cells_all[0])

    def _reference_edges(self):
        """Per reference edge of the cell: its local nodes in order, with their positions ``s`` in [0, 1]."""
        import basix

        from ..utils.solver.fem_lagrange import _lagrange_basix, basix_cell

        cell, _tdim = basix_cell(self.problem._native_cell_type)
        X = np.asarray(_lagrange_basix(cell, self._order).points, float)
        V = np.asarray(basix.geometry(cell), float)
        out = []
        for a, b in basix.topology(cell)[1]:
            d = V[b] - V[a]
            t = (X - V[a]) @ d / (d @ d)
            on = np.linalg.norm(X - V[a] - t[:, None] * d[None, :], axis=1) < 1e-10
            on &= (t > -1e-10) & (t < 1 + 1e-10)
            idx = np.flatnonzero(on)
            order = np.argsort(t[idx])
            out.append((idx[order], t[idx][order]))
        return out

    def interface(self, tag, measure=None):
        from scipy.spatial import cKDTree

        from .transfer import EdgeInterface

        if measure is not None:
            raise NotImplementedError("coupling: a high-order jno.fem side takes no interface measure= yet.")
        key = (tag, None)
        if key in self._interfaces:
            return self._interfaces[key]
        facets = self.domain.tag_facets(tag)
        if facets is None:
            raise ValueError(f"interface: the domain has no boundary facets tagged {tag!r}.")
        mesh_pts = np.asarray(self.domain.mesh_connectivity["points"], dtype=float)[:, : self.dim]
        tree = cKDTree(self.points)
        dist, vnode = tree.query(mesh_pts[unique_values(facets)])
        vmap = dict(zip(unique_values(facets).tolist(), vnode.tolist()))
        wanted = {frozenset((vmap[int(a)], vmap[int(b)])) for a, b in np.asarray(facets)}
        found = {}
        for loc, s_ref in self._reference_edges():
            ends = self._cells[:, [loc[0], loc[-1]]]
            for c in range(self._cells.shape[0]):
                k = frozenset(ends[c].tolist())
                if k in wanted and k not in found:
                    found[k] = (self._cells[c, loc], s_ref)
        if len(found) != len(wanted):
            raise ValueError(
                f"coupling: {len(wanted) - len(found)} of the {len(wanted)} edges tagged {tag!r} are not edges of the "
                "high-order field's cells (a hanging node?)."
            )
        nodes = unique_values(np.concatenate([g for g, _ in found.values()]))
        pos = {int(n): i for i, n in enumerate(nodes)}
        edges = [np.array([pos[int(n)] for n in g]) for g, _ in found.values()]
        s = [sr for _, sr in found.values()]
        iface = EdgeInterface.from_edges(nodes, self.points[nodes], edges, s)
        self._interfaces[key] = iface
        return iface

    def sample(self, problem, state, expr, tag, iface, data=None, params=None):
        import jax.numpy as jnp

        vals = super().sample(problem, state, expr, tag, iface, data, params)
        if not has_derivative(expr, self.owns):
            return vals
        # Where the interface meets the rest of the boundary (the end nodes of its polyline), the reaction also holds
        # what that boundary imposes: a Dirichlet row's constraint force, or its own flux load. Measured: 0.87 off
        # at a Dirichlet corner, which the edge's Lagrange basis then carried along the whole interface (1e-3 at
        # every degree). Their density is the edge's interpolant through its other nodes instead.
        ends, coeff, others = self._end_fix(iface)
        if ends.size == 0:
            return vals
        v = jnp.asarray(vals)
        return v.at[jnp.asarray(ends)].set(jnp.sum(jnp.asarray(coeff) * v[jnp.asarray(others)], axis=1))

    def _end_fix(self, iface):
        """``(ends, coeff, others)``: each polyline end node, and the weights of its edge's other nodes that
        interpolate a value there. Cached on the interface."""
        from .transfer import _lagrange_values

        hit = iface.__dict__.get("_end_fix")
        if hit is not None:
            return hit
        count = np.zeros(iface.points.shape[0], dtype=int)
        for e in iface.edges:
            count[e[[0, -1]]] += 1
        ends, coeff, others = [], [], []
        for e, se in zip(iface.edges, iface.s):
            for j in (0, len(e) - 1):
                if count[e[j]] == 1 and len(e) > 2:
                    keep = [m for m in range(len(e)) if m != j]
                    ends.append(int(e[j]))
                    coeff.append(_lagrange_values(se[keep], se[j]))
                    others.append(e[keep])
        hit = (
            np.asarray(ends, dtype=np.int64),
            np.asarray(coeff) if coeff else np.zeros((0, 0)),
            np.asarray(others, dtype=np.int64) if others else np.zeros((0, 0), dtype=np.int64),
        )
        object.__setattr__(iface, "_end_fix", hit)
        return hit

    def edge_interp(self, tag, points):
        """``(m, n_iface)``: this side's interface values read at ``points`` with each edge's Lagrange basis."""
        return self.interface(tag).interp(points).toarray()

    def data(self, name):
        import jno

        n = int(self.points.shape[0])
        node = jno.np.parameter((n,), name=name)  # one value per field node; no optimizer: data
        node.model._runtime_field = True  # an essential value reads it per solve (gathered at its boundary nodes)
        self.__dict__.setdefault("_data_names", set()).add(name)

        def setter(values, problem=None):
            import jax.numpy as jnp

            return {name: jnp.asarray(values)}

        return node, setter

    def _field_nodal(self, problem, state, field):
        import jax.numpy as jnp

        sl = problem.blocks[problem.block_index(field)]
        vals = jnp.asarray(state).reshape(-1)[sl.start : sl.stop]
        if vals.size != self.points.shape[0]:
            raise NotImplementedError(
                f"coupling: the high-order field has {vals.size} DOFs on {self.points.shape[0]} nodes (a vector field?)."
            )
        return vals


def participant(problem) -> Participant:
    """The adapter for a ``jno.fem``, ``jno.fdm``, ``jno.fvm`` or ``jno.spectral`` problem."""
    from .._fem import FEM
    from .._fvm.trace import _TraceFVM
    from .._spectral.trace import _TraceSpectral
    from ..fdm import _TraceFDM

    if isinstance(problem, _TraceSpectral):
        return SpectralParticipant(problem)
    if isinstance(problem, FEM):
        orders = list(getattr(problem, "_native_field_orders", None) or ())
        vecs = list(getattr(problem, "_block_vecs", None) or ())
        if (
            len(orders) == 1
            and orders[0] >= 2
            and (not vecs or vecs[0] == 1)
            and getattr(problem, "_native_cells_all", None) is not None
        ):
            return FEMHighOrderParticipant(problem)
        return FEMParticipant(problem)
    if isinstance(problem, _TraceFVM):
        return FVMParticipant(problem)
    if isinstance(problem, _TraceFDM):
        return FDMParticipant(problem)
    raise TypeError(f"coupling: {type(problem).__name__} is not a jno.fem, jno.fdm or jno.fvm problem.")
