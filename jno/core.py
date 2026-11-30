import functools
import gc
import os
import time
import weakref
from typing import Any, Dict, List, Optional, Tuple, Union, cast

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import paramax as _paramax
from jax.experimental import mesh_utils
from jax.sharding import Mesh, NamedSharding
from jax.sharding import PartitionSpec as P

from . import bayesian as jno_bayesian
from .architectures.lora import (
    LoRAWrapper as _LoRAWrapper,
)
from .architectures.lora import (
    apply_lora as _apply_lora,
)
from .architectures.lora import (
    lora_trainable_filter as _lora_trainable_filter,
)
from .architectures.lora import (
    merge_lora as _merge_lora,
)
from .architectures.lora import (
    partial_lora_trainable_filter as _partial_lora_trainable_filter,
)
from .domain import DomainData, domain
from .domain.domain_class import _is_lazy_source
from .trace import (
    AugLagConstraint,
    BinaryOp,
    Choice,
    Constraint,
    Flow,
    FunctionCall,
    Hessian,
    IntegralTime,
    Jacobian,
    Model,
    ModelCall,
    OperationCall,
    OperationDef,
    Placeholder,
    TensorTag,
    Tracker,
    TunableModule,
    TunableModuleCall,
    Variable,
    _iter_placeholder_children,
    collect_operations,
    collect_tags,
    cse,
    fuse_laplacian,
    get_primary_tag,
    refuse_point_index,
)
from .trace_compiler import TraceCompiler
from .trace_evaluator import TraceEvaluator, mark_pointwise_targets
from .tuner import ArchSpace, DeviceConfig, Tuner
from .utils import (
    LearningRateSchedule,
    get_logger,
    get_seed,
    statistics,
)
from .utils import beacon as _beacon
from .utils.adaptive.callbacks import Callback as _CallbackBase
from .utils.config import get_wandb_run, wandb_alert, wandb_commit, wandb_log, wandb_log_model

# A solve that reuses its compiled step should compile nothing: every other program it runs belongs to the program set
# kept with the step. JAX reports each trace and backend compile; their seconds are summed here (process-wide, cheap)
# and a reusing solve that spent more than this on them says so -- a program made anew per solve, by construction a
# bug, shows up the first time it costs anything rather than as a slow run nobody explains.
RECOMPILE_REPORT_SECONDS = 1.0
# How many problem structures (a stage's frozen/trained split, its settings) a core keeps compiled: see `_program_set`.
PROGRAM_SETS = 4
_COMPILE_SECONDS = [0.0]
# The key of a step's info dict under which it returns what it evaluated beside its rows (`make_step_fn` extra_exprs).
_STEP_EXTRAS = "__step_extras__"
_COMPILE_EVENTS = ("/jax/core/compile/jaxpr_trace_duration", "/jax/core/compile/backend_compile_duration")


def _count_compile_seconds(event, seconds, **_kw):
    if event in _COMPILE_EVENTS:
        _COMPILE_SECONDS[0] += float(seconds)


jax.monitoring.register_event_duration_secs_listener(_count_compile_seconds)


def _expression_involves_model(expr: "Placeholder", lid: int) -> bool:
    """Return True if any ModelCall in the expression tree has layer_id == lid."""
    seen: set = set()

    def visit(node) -> bool:
        nid = id(node)
        if nid in seen:
            return False
        seen.add(nid)
        if isinstance(node, (ModelCall, Flow)):
            return node.model.layer_id == lid or any(visit(a) for a in node.args if isinstance(a, Placeholder))
        if isinstance(node, BinaryOp):
            return visit(node.left) or visit(node.right)
        if isinstance(node, FunctionCall):
            return any(visit(a) for a in node.args if isinstance(a, Placeholder))
        if isinstance(node, OperationDef):
            return visit(node.expr)
        # Tracker — walk its inner expression (.expr, not .target)
        if isinstance(node, Tracker):
            return visit(node.expr)
        # Jacobian / Hessian / NetworkGradient — all carry a .target child
        target = getattr(node, "target", None)
        if target is not None and isinstance(target, Placeholder):
            return visit(target)
        return False

    return visit(expr)


def _auto_gram_terms(constraints, fm) -> list:
    """Build gram_terms from all constraints that involve model *fm*.

    Uses ``FunctionCall.reduces_axis`` (truthy) to strip any axis-reducing
    wrapper — ``.mse``, ``.mae``, or a user-defined ``jno.np.mean(...)`` —
    so the raw (vector-valued) residual is passed to ``.grad(fm)``.
    Tracker constraints are skipped; they are monitoring-only expressions
    and must not contribute to the energy Gram matrix.
    """
    gram_terms = []
    for expr in constraints:
        inner = expr.expr if isinstance(expr, OperationDef) else expr
        # Trackers are monitoring-only — never contribute to the Gram
        if isinstance(inner, Tracker):
            continue
        # Strip any axis-reducing wrapper via FunctionCall.reduces rather
        # than checking the name string (which would miss custom reductions).
        if isinstance(inner, FunctionCall) and inner.reduces:
            raw = inner.args[0]
        else:
            raw = inner
        if _expression_involves_model(raw, fm.layer_id):
            gram_terms.append((raw.grad(fm), 1.0))
    return gram_terms


def _tree_signature(tree):
    """``(treedef, ((shape, dtype), ...))`` — what a traced argument looks like to ``jax.jit``.

    Two arguments with the same signature produce the same jaxpr, which is exactly the condition
    under which a compiled program may be reused. Values are deliberately absent: they are what
    changes between solves.
    """
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    return (
        str(treedef),
        tuple((getattr(x, "shape", None), str(getattr(x, "dtype", type(x).__name__))) for x in leaves),
    )


def _reparam_scalar_constants(models):
    """Scalar constants captured in the closures of every ``paramax.Parameterize`` transform.

    A reparameterization lives in the STATIC half of the partition, so a Python value its transform
    closes over is a trace-time constant. Mutating that value between ``solve()`` calls -- the
    idiom every continuation schedule reaches for, ``beta = [1.0]`` and then ``beta[0] = 2.0`` --
    changes what the program should compute while changing nothing ``_step_program_key`` can see:
    not the tree, not a shape, not a dtype. The cached executable is reused and the gradient is
    taken at the OLD value, while ``crux.eval`` recompiles and reports the new one.

    Measured on a one-parameter core with ``constrain(lambda r: box[0] * r)`` and ``sgd(1.0)``:
    mutating ``box`` from 1 to 10 and re-solving moved the stored parameter 1.5 -> 0.5, which is
    exactly the step the stale ``box = 1`` program prescribes, while the reported physical value
    read 5.0. Right-looking numbers, wrong optimisation, and nothing raised.

    Only SCALARS are read, and that limit is the point rather than an oversight: an array in one of
    these namespaces is usually a baked table (the patch filter's neighbour lists are megabytes of
    them), and hashing those every step would cost more than the recompile this cache exists to
    avoid. So a mutated numpy array, and a mutated attribute on an object, both still slip through --
    the trace-time-constant contract holds, and this narrows it to the case that bites in practice.

    Reading referenced globals is deliberately over-broad: a module-level scalar the transform never
    meant to depend on still enters the key, so mutating it costs a recompile it did not need. That
    is a wasted compile, not a wrong answer, and it is the right side to err on.
    """

    def _scalars(v, out):
        if isinstance(v, (bool, int, float)):
            out.append(float(v))
        elif isinstance(v, (list, tuple)) and 0 < len(v) <= 8 and all(isinstance(e, (bool, int, float)) for e in v):
            out.extend(float(e) for e in v)

    out: list = []
    for leaf in jax.tree_util.tree_leaves(models, is_leaf=lambda x: isinstance(x, _paramax.Parameterize)):
        if not isinstance(leaf, _paramax.Parameterize):
            continue
        fn = leaf.fn
        # BOTH capture routes, because which one a schedule uses is an accident of where it was
        # written. `def physical(r)` at module scope reads `beta` as a GLOBAL (empty `__closure__`);
        # the same function nested inside a builder reads it as a free variable. Reading only
        # closures misses every script in this repo, all of which declare the cell at module level.
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                _scalars(cell.cell_contents, out)
            except ValueError:  # an empty cell -- the closure is still being built
                continue
        g = getattr(fn, "__globals__", None) or {}
        code = getattr(fn, "__code__", None)
        for name in getattr(code, "co_names", ()) or ():
            if name in g:
                _scalars(g[name], out)
    return tuple(out)


def _optimizer_states_match(a, b) -> bool:
    """Whether two optax states have the same tree, leaf shapes and dtypes.

    The test for "this is the same optimizer over the same parameters", and so for whether a state
    carried over from a previous :meth:`core.solve` can be reused instead of re-initialised.
    """
    leaves_a, def_a = jax.tree_util.tree_flatten(a)
    leaves_b, def_b = jax.tree_util.tree_flatten(b)
    if def_a != def_b:
        return False
    for x, y in zip(leaves_a, leaves_b):
        if getattr(x, "shape", None) != getattr(y, "shape", None):
            return False
        if getattr(x, "dtype", None) != getattr(y, "dtype", None):
            return False
    return True


def _cpu_device():
    """Return a CPU JAX device.

    Raises RuntimeError if no CPU backend is available (``JAX_PLATFORMS=cuda`` alone): host-side data staging
    needs a CPU device, so the message names ``JAX_PLATFORMS=cuda,cpu``.
    """
    from .utils.solver.placement import _host_devices

    cpu_devs = _host_devices()
    if not cpu_devs:
        raise RuntimeError(
            "No CPU JAX device found. Set JAX_PLATFORMS=cuda,cpu (or cpu) "
            "so that domain data can be staged on the host before training."
        )
    return cpu_devs[0]


def _find_temporal_variable(expr: Placeholder):
    """Walk an expression tree and return the first temporal Variable, or None."""
    from .trace import Variable as _Variable

    seen: set = set()

    def visit(node):
        if node is None or id(node) in seen:
            return None
        seen.add(id(node))
        if isinstance(node, _Variable) and getattr(node, "axis", "spatial") == "temporal":
            return node
        for attr in ("target", "left", "right", "expr", "operation"):
            child = getattr(node, attr, None)
            if isinstance(child, Placeholder):
                hit = visit(child)
                if hit is not None:
                    return hit
        for attr in ("args", "variables", "options"):
            for child in getattr(node, attr, []):
                if isinstance(child, Placeholder):
                    hit = visit(child)
                    if hit is not None:
                        return hit
        return None

    return visit(expr)


_TRIVIAL_DOMAIN = None


def _trivial_domain():
    """A tiny placeholder domain for a **parameter-only fit** — a loss that references no domain Variable, e.g.
    a pure data fit ``(pred(params) - obs).mse`` (an inverse problem, or an ILT loss over a solver wrapped as a
    ``jno.fn``). There are no collocation coordinates to sample, so any domain works; this just satisfies the
    collocation machinery. Built once and reused (read-only)."""
    global _TRIVIAL_DOMAIN
    if _TRIVIAL_DOMAIN is None:
        from .geometry.shape import shape

        _TRIVIAL_DOMAIN = shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain()
    return _TRIVIAL_DOMAIN


def _infer_domain_from_constraints(constraints: List[Placeholder], info: Optional[dict] = None):
    """Walk the constraint trees and return the domain core should collocate on, or ``None`` when
    there is nothing to collocate (a parameter-only fit — the caller supplies a trivial domain).

    Only a ``Variable`` / ``TensorTag`` is a *collocation* reference: it is a coordinate core draws
    samples from. A solve node's domain (``fem.solve()`` / ``jno.fdm([...]).solve()``) is merely the
    mesh its PDE is discretized on — the loss reads no coordinate from it. So a data-misfit loss over
    two solves on two meshes is **not** ambiguous, and must not be rejected as if it were.

    ``info``, when given, is populated with ``{"over_solves": bool}`` so the caller can tell a
    deliberate parameter-only fit over one or more solves from a loss that references no domain at
    all (where a missing Variable is more likely to be a mistake worth warning about).

    Raises ``ValueError`` only when more than one distinct *collocation* domain is found — the
    caller must then pass ``domain=`` explicitly.
    """
    domains: list = []  # preserve insertion order for nicer error messages
    sampled: list = []  # the subset of `domains` core must actually draw coordinates from
    seen_domains: set = set()
    seen_sampled: set = set()
    seen_nodes: set = set()

    def visit(node):
        if node is None or id(node) in seen_nodes:
            return
        seen_nodes.add(id(node))
        # Any node may carry a domain: a Variable/TensorTag records the domain it was sampled from, and
        # a solve node (e.g. `fem.solve()` / `jno.fdm([...]).solve()`) records the domain it discretizes,
        # so a pure data-misfit loss `(solve() - obs).mse` — whose Variables are hidden inside the solve —
        # still resolves its domain from the graph, with no explicit `domain=` needed.
        d = getattr(node, "_domain", None)
        if d is not None:
            if id(d) not in seen_domains:
                seen_domains.add(id(d))
                domains.append(d)
            if isinstance(node, (Variable, TensorTag)) and id(d) not in seen_sampled:
                seen_sampled.add(id(d))
                sampled.append(d)
        # Generic descent: visit every instance attribute that holds a
        # Placeholder (or a list/dict of them).  This covers GroupedAssembly
        # and any future Placeholder subclass without enumerating attr names.
        try:
            attr_vals = vars(node).values()
        except TypeError:
            return
        for v in attr_vals:
            if isinstance(v, Placeholder):
                visit(v)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, Placeholder):
                        visit(item)
            elif isinstance(v, dict):
                for item in v.values():
                    if isinstance(item, Placeholder):
                        visit(item)

    for expr in constraints:
        visit(expr)

    if not constraints:
        raise ValueError("jno.core requires at least one constraint.")
    if info is not None:
        info["over_solves"] = bool(domains) and not sampled
    if len(domains) == 1:
        return domains[0]
    if len(sampled) == 1:
        return sampled[0]  # several domains in the graph, but only one is collocated -> unambiguous
    if not sampled:
        # Nothing to collocate: either no domain in the graph at all, or the only domains are the
        # meshes one or more solves are discretized on -- a parameter-only fit (an inverse problem,
        # an ILT loss). The loss reads no coordinates, so which domain drives the epoch loop is
        # irrelevant and several solve domains are NOT an ambiguity. Caller uses a trivial domain.
        return None
    raise ValueError(
        f"Cannot infer domain: constraints collocate on {len(sampled)} distinct "
        f"domains ({sampled!r}). All constraints must share a single domain."
    )


def _references_interface(node):
    """True if a constraint's trace references an ``interface_*`` / ``n_interface_*`` tag — i.e. it is an
    interface *condition* (value ``uA(iface)-uB(iface)`` or flux ``k*uA.d(n)-...``), not a subdomain solve."""
    seen: set = set()
    stack = [node]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        tag = getattr(n, "tag", None)
        if isinstance(tag, str) and (tag.startswith("interface_") or tag.startswith("n_interface_")):
            return True
        for attr in ("_expr", "left", "right", "operand"):  # views + binary/unary ops
            c = getattr(n, attr, None)
            if c is not None:
                stack.append(c)
        for attr in ("args", "variables"):  # op children + Jacobian diff-vars (a normal lives here)
            seq = getattr(n, attr, None)
            if seq:
                stack.extend(a for a in seq if a is not None)
        cv = getattr(n, "_coord_vars", None)  # `.bind(x=xif, y=yif)` stashes coords here, not in the trace
        if isinstance(cv, dict):
            stack.extend(cv.values())
    return False


def _detect_subdomains(constraints):
    """If the list is a domain-decomposition problem — ≥2 subdomain solves (a ``jno.fdm([...])`` /
    ``jno.fem([...])`` whose PDE coordinates live on a ``domain.region(name, poly)``) plus optional
    **interface-condition** residuals — return ``(subdomains, interface_conditions)``; else ``None`` (a
    normal loss/PINN core). Subdomains are duck-typed (``region_geometry`` + ``pinned_solver``); interface
    conditions are residuals referencing an ``interface_*`` tag (value ``uA(iface)-uB(iface)`` / flux
    ``k*uA.d(n)-...``), the coupling declared in the same jNO constraint syntax as everything else."""
    subs, ifaces, other = [], [], []
    for c in constraints:
        if getattr(c, "region_geometry", None) is not None and hasattr(c, "pinned_solver"):
            subs.append(c)
        elif _references_interface(c):
            ifaces.append(c)
        else:
            other.append(c)
    return (subs, ifaces) if (len(subs) >= 2 and not other) else None


def _active_model_lids(exprs):
    """Return layer_ids of Model nodes reachable without crossing stop_gradient.

    Used by substep training to determine which models have non-zero gradient
    potential for a given subset of constraints.
    """
    return set(_reachable_models(exprs))


def _refuse_collocation_on_parametric_shape(constraints):
    """A loss that samples a domain whose shape has `jno.np.parameter`s in its coordinates would sample
    the REFERENCE geometry whatever the design: the points are drawn once, at the parameters' initial
    values, and nothing moves them. Refused by name until collocation follows the stretch (the solvers
    that do -- jno.fem, jno.peec -- consume their domain inside their own solve, not here)."""
    from .geometry import parametric as _par
    from .utils.solver.solver_helper import iter_children as _iter_children_core

    seen, bad = set(), {}

    def walk(node):
        if id(node) in seen or not isinstance(node, Placeholder):
            return
        seen.add(id(node))
        if isinstance(node, Variable) and getattr(node, "axis", "spatial") == "spatial":
            dom = getattr(node, "_domain", None)
            plan = getattr(dom, "_shape_plan", None) or getattr(dom, "__dict__", {}).get("_lazy_plan")
            if plan is not None and getattr(plan, "_node", None) is not None and _par.has_params(plan._node):
                bad[id(dom)] = getattr(node, "tag", "?")
        for c in _iter_children_core(node) or ():
            walk(c)

    for c in constraints or ():
        walk(c)
    if bad:
        raise NotImplementedError(
            f"jno.core: a loss samples the domain variable(s) {sorted(set(bad.values()))} of a shape with "
            "`jno.np.parameter`s in its coordinates. Collocation points are drawn at the parameters' "
            "initial values and do not move with the design, so this loss would see the reference geometry "
            "whatever the parameters. Solve on that domain with jno.fem or jno.peec (which follow it) and "
            "put their readouts in the loss, or build the shape with numbers."
        )


def _reachable_models(exprs) -> Dict[int, Any]:
    """Map ``layer_id -> Model`` for every Model reachable without crossing stop_gradient.

    The model objects themselves (not just their ids) are what ``Placeholder.eval()``
    needs, to tell a frozen parameter (safe: baked into the assembly as a constant)
    from a trainable one (unsafe: its trained weights live in the core that trained it).
    """
    active: dict = {}
    seen: set = set()

    def _walk(node):
        if id(node) in seen:
            return
        seen.add(id(node))
        # stop_gradient boundary — everything inside is frozen, skip
        if isinstance(node, FunctionCall) and node.fn is jax.lax.stop_gradient:
            return
        if isinstance(node, (ModelCall, Flow)):
            active[node.model.layer_id] = node.model
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    _walk(arg)
            return
        if isinstance(node, Model):
            active[node.layer_id] = node
            return
        if isinstance(node, BinaryOp):
            _walk(node.left)
            _walk(node.right)
        elif isinstance(node, FunctionCall):
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    _walk(arg)
        elif isinstance(node, OperationCall):
            _walk(node.operation.expr)
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    _walk(arg)
        else:
            for attr in ("target", "expr"):
                child = getattr(node, attr, None)
                if isinstance(child, Placeholder):
                    _walk(child)
            for seq_attr in ("args", "variables"):
                for child in getattr(node, seq_attr, []):
                    if isinstance(child, Placeholder):
                        _walk(child)

    for expr in exprs:
        _walk(expr)
    return active


def _parse_substep_spec(spec):
    """Normalise one substep entry → (indices: list[int], n_steps: int).

    Accepts:
      [0, 1]           → ([0, 1], 1)   plain index list, 1 step
      ([0, 1], 2)      → ([0, 1], 2)   index list + step count
    """
    if isinstance(spec, (list, tuple)):
        if len(spec) == 2 and isinstance(spec[1], int) and not isinstance(spec[0], int):
            return list(spec[0]), int(spec[1])
        return [int(i) for i in spec], 1
    raise TypeError(f"substep must be a list or ([list], int) tuple, got {type(spec)}")


# Phase 16 — Composite keys for Bayesian states.
#
# ``opt_states`` and ``bayesian_handles`` use **composite string keys** of
# the form ``"<lid>.<group_idx>"`` for every Bayesian / VI handle, even when
# a layer has just one group (then ``group_idx == 0``).  Optax states use
# bare ``"<lid>"`` keys.  A single layer can therefore carry:
#
#   * ``opt_states["1"]``        — optax state (body of a Pattern B layer)
#   * ``opt_states["1.0"]``      — first Bayesian/VI group on layer 1
#   * ``opt_states["1.1"]``      — second Bayesian/VI group on layer 1 (Pattern D)
#
# The two helpers below parse composite keys uniformly.  Bare optax keys
# satisfy ``_lid_of("1") == 1`` and ``_group_idx_of("1") is None``.
#
# Patterns this scheme unblocks:
#   B — masked Bayesian + global optax       (Phase 15 → re-implemented here)
#   D — multiple disjoint Bayesian groups    (Phase 16)
#   E — mixed VI + MCMC on disjoint masks    (Phase 16, with strict matching)
def _lid_of(k: str) -> int:
    """Layer id from a composite ``"<lid>.<group_idx>"`` or bare ``"<lid>"`` key."""
    return int(k.split(".")[0])


def _group_idx_of(k: str) -> Optional[int]:
    """Group index from a composite key.  ``None`` for bare optax keys."""
    parts = k.split(".")
    if len(parts) < 2:
        return None
    return int(parts[1])


def _bay_key(lid: int, group_idx: int = 0) -> str:
    """Build a composite Bayesian/VI key.  Group 0 is the default for
    single-group layers."""
    return f"{lid}.{group_idx}"


def _rows_share_work(rows, objectives) -> bool:
    """Whether any expression in ``rows`` shares a node with ``objectives`` that is neither a parameter (a
    ``ModelCall`` of a ``jno.np.parameter``) nor a literal -- i.e. work both would compute."""
    from ._fem import _walk

    if not rows or not objectives:
        return False

    def heavy(e):
        out = set()
        for n in _walk(e):
            t = type(n).__name__
            if t == "Literal" or (t == "ModelCall" and getattr(getattr(n, "model", None), "_parameter_name", None)):
                continue
            out.add(id(n))
        return out

    obj = set().union(*(heavy(e) for e in objectives))
    return any(heavy(r) & obj for r in rows)


def _extract_user_name(orig_expr) -> str | None:
    """Return the user-supplied ``.name()`` label from a constraint/tracker expression, or None.

    A ``jno.le``/``jno.ge`` wrapper is unwrapped first. ``jno.le(g_ang.name("g_ang"), 1.0)`` is the
    natural way to write a named bound, and without this the label is lost and every diagnostic can
    only say "inequality row 2" -- which is exactly the row a feasibility report most needs to name.
    """
    from .trace import Constraint as _Constraint

    if isinstance(orig_expr, _Constraint):
        inner = _extract_user_name(getattr(orig_expr, "expr", None))
        if inner:
            return inner
    name = getattr(orig_expr, "_user_name", None)
    if name:
        return name
    if isinstance(orig_expr, OperationDef):
        inner = orig_expr.expr
        name = getattr(inner, "_user_name", None)
        if name:
            return name
        if isinstance(inner, Tracker):
            return getattr(inner.expr, "_user_name", None)
    elif isinstance(orig_expr, Tracker):
        return getattr(orig_expr.expr, "_user_name", None)
    return None


def _one_value(residual, sense: str) -> FunctionCall:
    """``residual`` as a constraint row, refused when traced if it holds more than one value: a row is reduced by
    its mean, so an array-valued ``jno.le(v, b)`` would bound the average of ``v``, not every entry."""

    def check(v):
        if jnp.size(v) != 1:
            raise ValueError(
                f"jno.core: the constraint jno.{sense}(...) evaluates to {tuple(jnp.shape(v))} values, and a row "
                "bounds ONE value (it would otherwise bound their mean). For a bound on every entry give "
                f"jno.{sense}(expr, bound, margin=...): a smooth maximum that lies at most `margin` above the "
                "largest entry. For a bound on a total or an average, reduce it yourself (`.sum`, `.mean`)."
            )
        return v

    return FunctionCall(check, [residual], name="row")


class _RebuildWatch(_CallbackBase):
    """Stops a training stretch at the first epoch where a watched domain's ``when`` holds, and keeps
    the parameter values it held at -- what the rebuild builds the shape at."""

    def __init__(self, domains):
        from ._fem import _walk

        self.domains = list(domains)
        self._fns = []
        for d in self.domains:
            when = d._rebuild_spec["when"]
            mcs = {m.model.layer_id: m for m in _walk(when) if type(m).__name__ == "ModelCall"}
            fn = jax.jit(lambda tab, _w=when: TraceEvaluator(tab).evaluate(_w, context={}))
            self._fns.append((d, mcs, fn))
        self.arm()

    def arm(self):
        self.fired, self.modules, self.values, self.epochs_run = [], {}, {}, 0

    def holding(self, modules):
        """The watched domains whose condition holds with the parameter modules ``{layer_id: module}``
        (a parameter not in it keeps its own)."""
        out = []
        for d, mcs, fn in self._fns:
            tab = {lid: modules.get(lid, mc.model.module) for lid, mc in mcs.items()}
            hold = np.asarray(fn(tab))
            if hold.size != 1:
                raise ValueError(
                    f"domain.rebuild(when=...): the condition gave {hold.size} values; it must be ONE. "
                    "Reduce it first, e.g. `d.cell_aspect().max > 6`."
                )
            if bool(hold.reshape(())):
                out.append(d)
        return out

    # docstring-from: jno.utils.adaptive.callbacks.Callback.on_epoch_end
    def on_epoch_end(self, *, epoch, trainable, **kwargs) -> bool:
        """Called at the end of every outer training step.

        Keyword Args:
            epoch (int): Current epoch number (0-indexed).
            trainable: Trainable parameter pytree (Equinox partition).
            opt_states: ``dict[str, optax.OptState]`` per-model optimizer states.
            rng: Current JAX PRNG key.
            total_loss: Scalar total loss (JAX array, still on device).
            individual_losses: Per-constraint losses (JAX array).
            log: Logger instance (when called from ``core.solve``).

        Returns:
            ``True`` to request early termination of the training loop,
            ``False`` (default) to continue.
        """
        self.fired = self.holding(trainable)
        if self.fired:
            # copies: the training loop donates these buffers to its next step
            self.modules = {
                lid: jax.tree_util.tree_map(lambda a: jnp.copy(a) if isinstance(a, jax.Array) else a, m)
                for lid, m in trainable.items()
            }
            self.values = {lid: np.asarray(getattr(m, "value", m)) for lid, m in self.modules.items()}
            self.epochs_run = int(epoch) + 1
            return True
        return False


def _release_idle_solver_memory() -> None:
    """Between two compiled programs: free the factors of the extra cuDSS slots a program left behind (a form
    solved more than once in it). Each solve keeps its factors for its own adjoint, so inside a program they
    are needed; after it they only pile up, across the gradient, a hook's Jacobian and an evaluation, until the
    card runs out (measured: 12 slots on two forms in one MMA step). A no-op unless that path was used."""
    from .utils.solver import linear as _lin

    if _lin._LDL_PLANS:
        _lin.release_idle_ldl()


def _with_poisoned_gates(fn):
    """``fn``, traced with poisoned residual gates (``solver_api.poison_gates``): a solve that fails its residual
    check gives NaN instead of a host callback, so the compiled program can be stored in the persistent cache.
    The caller checks every output with :func:`_raise_if_step_not_finite`."""
    from .utils.solver.solver_api import poison_gates

    @functools.wraps(fn)
    def traced(*args, **kwargs):
        with poison_gates():
            return fn(*args, **kwargs)

    return traced


def _raise_if_step_not_finite(epoch, total_loss, losses, grads, jac=None):
    """Raise when a step traced with poisoned gates returned a non-finite loss, gradient or constraint Jacobian."""
    parts = {"loss": [total_loss, losses], "gradient": jax.tree_util.tree_leaves(grads), "constraint Jacobian": [jac]}
    bad = [name for name, vals in parts.items() if any(v is not None and not bool(jnp.all(jnp.isfinite(v))) for v in vals)]
    if bad:
        raise RuntimeError(
            f"jno.core.solve: step {epoch} gave a non-finite {', '.join(bad)}. Inside the compiled step a linear "
            "solve that fails its residual check returns NaN (instead of calling back to the host, which would keep "
            "the program out of the persistent compile cache), so this is a solve that did not converge, or a "
            "genuine NaN in the problem. Evaluate the objective and constraints with crux.eval([...]) at the current "
            "parameters to have the failing solve named, with its residual."
        )


def _trainable_filter(models, flax_mods):
    """``{layer_id: filter}``: which arrays of each model train, from its ``Model`` state (frozen, LoRA, a
    parameter mask). Shared by ``core.solve`` and ``jno.info``, so the report says what training does."""
    filter_spec = {}
    for lid, model in models.items():
        fm = flax_mods.get(lid)
        if fm is not None and fm._lora_config is not None:
            # LoRA modes:
            # 1) fm._frozen=True  -> freeze everything; only LoRA adapters trainable.
            #    (freeze().lora() or freeze().mask(M).lora() both land here — base
            #    params outside LoRA-wrapped layers are frozen too.)
            # 2) otherwise        -> partial LoRA: adapters trainable, wrapped bases
            #    frozen, every other param stays trainable (mask(M).lora() case).
            if fm._frozen:
                filter_spec[lid] = _lora_trainable_filter(model)
            else:
                filter_spec[lid] = _partial_lora_trainable_filter(model)
        elif fm is not None and fm._frozen:
            # Whole model frozen – no arrays trainable
            filter_spec[lid] = jax.tree_util.tree_map(lambda leaf: False, model)
        elif fm is not None and fm._trainable_param_mask is not None:
            # Partial mask — only leaves marked True in the mask are trained.
            # Non-array leaves (e.g. activation functions kept as module
            # attributes) are always False so equinox does not misinterpret
            # them as sub-filter callables.
            filter_spec[lid] = jax.tree_util.tree_map(
                # Only train floating/complex arrays; integer/bool arrays
                # (e.g. RNG/state tensors in wrapped modules) must stay frozen.
                lambda arr, m: bool(m) if eqx.is_inexact_array(arr) else False,
                model,
                fm._trainable_param_mask,
            )
        else:
            # Normal – every array trainable, non-arrays (e.g. activation
            # functions stored as attributes) must be False, not the
            # original value — equinox interprets callables in the
            # filter spec as sub-filters.
            filter_spec[lid] = jax.tree_util.tree_map(
                # Gradients are defined only for inexact dtypes.
                lambda leaf: True if eqx.is_inexact_array(leaf) else False,
                model,
            )
    return filter_spec


def _parameter_counts(models, filter_spec, flax_mods, lora_counts):
    """``[(name, policy, trainable, frozen, lora)]`` per model, from :func:`_trainable_filter`."""
    rows = []
    for lid, model in models.items():
        fm = flax_mods.get(lid)
        if fm is None:
            continue
        mname = fm.name or type(fm.module).__name__
        m_total = sum(param.size for param in jax.tree_util.tree_leaves(model) if eqx.is_array(param))
        fspec = filter_spec.get(lid)
        if fspec is not None:
            m_train = sum(
                param.size
                for param, f in zip(
                    jax.tree_util.tree_leaves(model),
                    jax.tree_util.tree_leaves(fspec),
                )
                if eqx.is_array(param) and f is True
            )
        else:
            m_train = m_total
        policy = "LoRA" if fm._lora_config else ("frozen" if fm._frozen else "full fine-tune")
        if fm._trainable_param_mask is not None and fm._lora_config:
            policy = "LoRA + partial base"
        rows.append((mname, policy, m_train, m_total - m_train, lora_counts.get(lid, 0)))
    return rows


class core:
    """core solver using traced operations."""

    def __init__(
        self,
        constraints: List[Placeholder],
        mesh: Optional[Tuple[int, ...]] = (1, 1),
        resume_from: Optional[str] = None,
        *,
        domain: Optional[domain] = None,
    ):
        """
        Initialize core solver.

        The random seed is read from config — ``JNO_SEED`` (env), else
        ``[jno] seed`` in ``.jno.toml`` / ``~/.jno/config.toml``, else ``42``
        (via ``jno.get_seed``); it is not a constructor argument.

        Args:
            constraints: List of constraint expressions defining the problem to solve.
                Each constraint represents an equation or condition that should be
                minimized during training (e.g., PDE residuals, boundary conditions,
                data fitting terms).

            domain: Optional domain override.  When omitted (``None``), the
                domain is auto-discovered by walking ``constraints`` for the
                unique ``Variable`` / ``TensorTag`` the loss collocates on.

                A **parameter-only fit** needs no domain of its own: an inverse
                loss like ``(fem.solve() - u_obs).mse`` reads no collocation
                coordinate (its Variables live inside the solve, consumed by the
                assembler), so it is inferred automatically — including when the
                loss spans several solves on *different* meshes.  Passing a
                placeholder ``jno.domain.from_array({"_": np.zeros((1, 1))})``
                is no longer necessary; it remains accepted and equivalent.

                Pass ``domain=`` explicitly only to override the choice — e.g.
                to collocate on a sensor point-cloud rather than the PDE mesh,
                or when the loss genuinely samples two domains (which raises).

            mesh: Shape of the device mesh for hybrid parallelism as a tuple (batch, model).
                Controls how computation is distributed across multiple GPUs/TPUs.

                - First dimension (batch): Number of devices for data parallelism.
                Data is split across these devices, each takes a share of the samples
                (or of a single sample's points). Parameters are replicated on all devices.

                - Second dimension (model): Number of devices for model parallelism.
                Model parameters are sharded across these devices.
                Use when model is too large to fit on a single device.

                Examples:
                    - (1, 1): the default -- expanded to (n_devices, 1), data parallelism
                      over every device ``jax.devices()`` returns
                    - (2, 1): Pure data parallelism on 2 GPUs - 2x throughput
                    - (1, 2): Pure model parallelism on 2 GPUs - fit 2x larger models
                    - (4, 1): Data parallelism on 4 GPUs - 4x throughput
                    - (2, 2): Hybrid parallelism on 4 GPUs - 2x data, 2x model
                    - (4, 2): Hybrid parallelism on 8 GPUs - 4x data, 2x model

                Note: batch * model must equal the total number of available devices;
                any other shape logs a warning and falls back to (n_devices, 1). To run on
                one device, make only that one visible to JAX (e.g. ``CUDA_VISIBLE_DEVICES``).

                Recommendations:
                    - Model fits on 1 GPU: Use (n_devices, 1) for maximum throughput
                    - Model doesn't fit on 1 GPU: Use (1, n_devices) for model sharding
                    - Large model + large data: Use hybrid, e.g., (2, 2) on 4 GPUs

                Default: (1, 1), expanded to (n_devices, 1): pure data parallelism over
                every visible device. Each training array is split over its samples, else
                over the points of a single sample, else replicated.

            resume_from: Path to a checkpoint directory written by
                :class:`~jno.utils.callbacks.CheckpointCallback`.  When
                provided, model parameters, optimizer states, and the RNG
                key are restored from the latest checkpoint at the start
                of the next ``solve()`` call.  Requires the optional
                ``orbax-checkpoint`` package.
        """
        self.log = get_logger()
        # `jno.le(...).auglag()` is one entry for the user and two rows for the core: the constraint
        # itself (reported, and seen by callbacks) and its multiplier penalty (added to the loss).
        if isinstance(constraints, (list, tuple)):
            from .trace import AugLagConstraint as _ALC

            constraints = [r for c in constraints for r in ((c, c.penalty) if isinstance(c, _ALC) else (c,))]
        self.constraints: List[Placeholder] = constraints

        # Domain-decomposition coupling: `jno.core([A, B, ...])` where each item is a subdomain solve
        # (`jno.fdm([...])` carrying a named region via `domain.region(...)`) — couple by overlapping
        # Schwarz instead of PINN training. `.solve()` delegates to the coupling driver.
        # A jno.peec network and the jno.fem problem it heats are coupled by their references (`em.loss`
        # in the heat source, the FEM field in sigma) and solved by `heat.solve()` / `em.solve()`, not
        # listed here: a core is for losses. Listing them is refused with the spelling that works.
        from .utils.solver.electrothermal import detect_pair

        if detect_pair(constraints) is not None:
            raise TypeError(
                "jno.core: a jno.peec network and a jno.fem problem are not losses. A pair coupled through "
                "`em.loss` is solved by solving either: `T = heat.solve()` (the converged field) and "
                "`sol = em.solve()` (the network there). Put their readouts in jno.core to optimise -- "
                "`jno.core([sol.L / L0 + jno.np.max(T) / T0, jno.le(...)])`."
            )

        # Problems on their OWN meshes (`jno.fem`, `jno.fdm`, `jno.fvm`, no shared-mesh region) joined by
        # interface conditions that mix their unknowns: a partitioned coupling, solved by `.solve(coupling=...)`.
        from ._coupling.driver import detect as _detect_coupled

        self._coupled = _detect_coupled(constraints)
        if self._coupled is not None:
            self.domain = self._coupled[0][0].domain
            self.models = {}
            self._module_refs = {}
            self._dd_subdomains = None
            return

        _detected = _detect_subdomains(constraints)
        self._dd_subdomains = None
        if _detected is not None:
            self._dd_subdomains, self._dd_interfaces = _detected
            self.domain = self._dd_subdomains[0].domain
            self.models = {}
            self._module_refs = {}
            return

        # An empty-constraint core is eval-only (no training); its domain is
        # supplied per call to eval(). Only infer a domain when constraints
        # exist, so `jno.core([]).eval([expr], domain=dom)` works without a
        # domain at construction. Training with no constraints is rejected in
        # solve() instead.
        if domain is not None:
            self.domain = domain
        elif constraints:
            _info: Dict[str, Any] = {}
            self.domain = _infer_domain_from_constraints(constraints, _info)
            if self.domain is None:  # no domain Variable -> a parameter-only fit (e.g. an ILT/data-fit loss)
                # A fit whose only domains are solve meshes is unambiguous and intentional -- do not
                # warn there, or the warning fires on every correct inverse problem.
                if not _info.get("over_solves"):
                    self.log.warning(
                        "No domain Variable found in the constraints — treating this as a parameter-only fit "
                        "and using a trivial domain. If the loss was meant to sample a domain, ensure it "
                        "references a Variable or pass domain= explicitly."
                    )
                self.domain = _trivial_domain()
        else:
            self.domain = None
        _refuse_collocation_on_parametric_shape(constraints)
        self.models: Dict[int, Any] = {}
        self._trained_ops: Dict[int, Any] = {}
        self.training_logs: List[Dict[str, jnp.ndarray]] = []
        self.dots: List = []
        self.all_ops: List[OperationDef] = []
        self._resume_from: Optional[str] = resume_from
        # WeakKeyDictionary so entries die when the op expression is GC'd,
        # preventing both id() recycling bugs and unbounded cache growth.
        # Structure: op → {min_consecutive: eqx.filter_jit(compiled_fn)}
        self._eval_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()

        super().__init__()

        self._total_epochs = 0
        # optax states from the last solve(). A second solve() CONTINUES the first, so these are
        # carried over rather than re-initialised -- see the note where they are used.
        self._opt_states: Optional[Dict[str, Any]] = None
        seed = int(get_seed())
        self.seed = seed
        self.rng = jax.random.PRNGKey(seed)
        self.log.info(f"RNG seed: {seed}")

        self.log.info("Initializing Model/s and compiling constraints")

        # If any constraint references a PDEformer-2 backbone, build its PDE
        # graph automatically from the symbolic expressions before compile().
        try:
            from .architectures.pdeformer2_bridge import maybe_attach_pdeformer2_graphs

            maybe_attach_pdeformer2_graphs(self.constraints, self.domain)
        except ImportError:
            pass  # jax_pdeformer2 / networkx not installed → silently skip

        # Early validation: temporal Variables require a time-dependent domain.
        # Without this, compilation succeeds and the failure surfaces later as
        # a cryptic KeyError on '__time__' deep in trace_evaluator.
        if not getattr(self.domain, "_is_time_dependent", False):
            for expr in self.constraints:
                tvar = _find_temporal_variable(expr)
                if tvar is not None:
                    raise ValueError(
                        f"Constraint uses a temporal Variable (tag='{tvar.tag}', axis='temporal') "
                        f"but the domain is not time-dependent. Pass time=(t0, t1, n_t) when "
                        f"constructing the domain, e.g. jno.domain.line(time=(0.0, 1.0, 50))."
                    )

        self.compile(mesh)

        self.log.info(f"Using {len(self.devices)} device(s): {self.devices}")

        return None

    def _setup_parallelism(self, mesh_shape: Optional[Tuple[int, ...]]):
        """Setup device mesh and sharding specifications."""
        self.devices = jax.devices()
        n_devices = len(self.devices)

        # Default mesh: all devices for data parallelism, no model parallelism
        if mesh_shape is None or mesh_shape == (1, 1):
            mesh_shape = (n_devices, 1)  # Pure data parallelism by default

        if mesh_shape[0] * mesh_shape[1] != n_devices:
            self.log.warning(f"mesh_shape {mesh_shape} doesn't match {n_devices} devices -> default back to (n_devices, 1)")
            mesh_shape = (n_devices, 1)

        self.mesh = Mesh(
            mesh_utils.create_device_mesh(mesh_shape, devices=self.devices),
            axis_names=("batch", "model"),
        )

        # Params sharded along model axis (replicated if model dim is 1)
        self.param_sharding = NamedSharding(self.mesh, P(None, "model"))
        # Data sharded along batch axis
        self.data_sharding = NamedSharding(self.mesh, P("batch", None))

        self.log.info(f"Device mesh: {self.mesh} (shape: {mesh_shape})")
        return None

    def _shard_params(self, params: Dict) -> Dict:
        """Apply sharding to model parameters."""

        model_dim = self.mesh.shape["model"]

        if model_dim > 1:
            self.log.info("Parameters sharded across devices")

        # Use P() (fully replicated) for all non-sharded arrays.
        # Important: P() is canonical — JAX's optimizer outputs use P(),
        # so using P(None,) or P(None, None) here would cause a sharding
        # mismatch on the next step and trigger a recompilation.
        replicated = P()

        def shard_leaf(x):
            # Handle JAX arrays
            if isinstance(x, (jnp.ndarray, jax.Array)):
                if model_dim == 1:
                    spec = replicated
                else:
                    if x.ndim <= 1:
                        spec = replicated
                    else:
                        spec = P(*([None] * (x.ndim - 1)), "model")
                return jax.device_put(x, NamedSharding(self.mesh, spec))
            # Handle numpy arrays (convert first)
            elif isinstance(x, np.ndarray):
                x = jnp.array(x)
                if model_dim == 1:
                    spec = replicated
                else:
                    if x.ndim <= 1:
                        spec = replicated
                    else:
                        spec = P(*([None] * (x.ndim - 1)), "model")
                return jax.device_put(x, NamedSharding(self.mesh, spec))
            return x

        return jax.tree_util.tree_map(shard_leaf, params)

    def _host_batch(self, host_context: Dict, indices) -> Dict:
        """One mini-batch gathered on the host and moved to device — the single slice path.

        Indices are **sorted**: a lazy source (h5py, zarr) only accepts fancy indexing with strictly
        increasing indices, and the on-device path already sorts (`trace_compiler.py`). Sorting
        reorders samples *within* a batch, which a mean-reduced loss does not see, but it does make a
        run non-bitwise-identical to one recorded before this existed.
        """
        idx = np.sort(np.asarray(indices))
        n = int(idx.shape[0])
        out = {}
        for k, v in host_context.items():
            if k == "__time__":
                out[k] = v
            elif int(v.shape[0]) == 1:
                # A leading-dim-1 tag broadcasts across the batch. Read the single row from a lazy
                # source first, so the broadcast happens on a materialized array.
                row = np.asarray(v[0:1]) if _is_lazy_source(v) else v
                out[k] = np.broadcast_to(row, (n,) + tuple(row.shape[1:]))
            else:
                out[k] = np.asarray(v[idx])
        return self._shard_data(jax.device_put(out))

    def _shard_data(self, data: Dict) -> Dict:
        """Place training data on the device mesh, split over its ``"batch"`` axis.

        A context array is ``(B, T, N, D)``: samples, time slices, points, features. It is split along
        the axis that has the work in it:

        * **samples** ``B`` when there are at least as many as devices and they divide evenly -- operator
          learning, where each device takes its share of the functions;
        * otherwise **points** ``N``, when they divide evenly -- a PINN, whose single sample holds all the
          collocation points. Each device then evaluates the residual on ``N/n`` points and the loss's
          mean is one all-reduce (GSPMD inserts it; a term that couples points gets the collectives it
          needs, so the answer is unchanged but for reduction order);
        * otherwise the array is **replicated**, and the log says which tag and why.

        This used to tile a PINN's single sample to one copy per device and split the copies, so every
        device held and evaluated ALL the points: measured on 8 simulated devices, a (1, 1, 4096, 2)
        ``interior`` became (8, 1, 4096, 2) with a full (1, 1, 4096, 2) on each device -- eight GPUs doing
        one GPU's work. The shared ``__time__`` array is replicated.
        """
        n = int(self.mesh.shape["batch"])
        notes = self.__dict__.setdefault("_placement_notes", {})

        def spec_for(key, x):
            if key == "__time__":
                return P(*([None] * x.ndim))
            if n == 1:  # one device: the placement it always had (a size-1 axis splits nothing)
                return P("batch", *([None] * (x.ndim - 1)))
            if x.ndim == 1:
                return P("batch") if x.shape[0] % n == 0 else P()
            if x.shape[0] >= n and x.shape[0] % n == 0:
                return P("batch", *([None] * (x.ndim - 1)))
            if x.ndim >= 3 and x.shape[2] % n == 0:
                return P(None, None, "batch", *([None] * (x.ndim - 3)))
            return None  # replicated, with a note

        def shard_leaf(key, x):
            if isinstance(x, np.ndarray):
                x = jnp.asarray(x)
            if isinstance(x, jnp.ndarray):
                if x.ndim == 0:
                    return x
                spec = spec_for(key, x)
                if spec is None:
                    if key not in notes:
                        notes[key] = (
                            f"data-parallel: '{key}' {tuple(x.shape)} is replicated on all {n} devices -- neither "
                            f"its {x.shape[0]} sample(s) nor its {x.shape[2] if x.ndim >= 3 else '-'} point(s) divide "
                            f"by {n}; a count that does lets every device take a share of the work"
                        )
                        self.log.info(notes[key])
                    spec = P()
                return jax.device_put(x, NamedSharding(self.mesh, spec))
            return x

        return {k: shard_leaf(k, v) for k, v in data.items()}

    def _replicate_for_devices(self, data: Dict, n_devices: int) -> Dict:
        """Kept for callers; no longer tiles.

        Tiling a sample to one copy per device made every device process all of the data (see
        :meth:`_shard_data`, which now splits the points of a single sample instead). A leading axis
        shorter than the device count is left as it is and placed by :meth:`_shard_data`."""
        return data

    def wrap_constraints(self, constraints: List) -> List:
        """Auto-wrap raw expressions in :class:`OperationDef`, so every constraint is a compiled operation.

        Args:
            constraints: the constraint list (expressions, operations, inequality constraints).

        Returns:
            list: the wrapped constraints, in order.
        """
        from .trace.views import _VIEW_TYPES

        wrapped: List[Any] = []
        for expr in constraints:
            if isinstance(expr, _VIEW_TYPES):
                expr = expr._expr  # a typed view (`u.x`, `(...).integrate()` on a bound field) is its Placeholder
            if isinstance(expr, (OperationDef, OperationCall)):
                wrapped.append(expr)
            elif isinstance(expr, Hessian) and isinstance(expr.target, (OperationDef, OperationCall)):
                wrapped.append(expr)
            elif isinstance(expr, Placeholder):
                wrapped.append(OperationDef(expr))
            else:
                wrapped.append(expr)
        return wrapped

    def collect_unique_operations(self, constraints: List) -> List:
        """Collect all unique operations from constraints."""
        all_ops = []
        seen_ops = set()
        for expr in constraints:
            for op in collect_operations(expr):
                if op.op_id not in seen_ops:
                    seen_ops.add(op.op_id)
                    all_ops.append(op)
        return all_ops

    def _multipliers_now(self, trainable) -> Optional[np.ndarray]:
        """The Lagrange multiplier of every constraint row, in ``_inequality_idx`` order, or None.

        An ``.auglag()`` row's is read from its ``[lam, mu]`` parameter, an MMA row's from the dual of
        MMA's last subproblem; both are multipliers of the loss as descended. NaN where none exists yet.
        """
        rows = getattr(self, "_inequality_idx", None)
        if not rows:
            return None
        from jax.flatten_util import ravel_pytree

        out = np.full(len(rows), np.nan)
        mma = getattr(self, "_mma_cb", None)
        if mma is not None and mma.multipliers is not None:
            out[:] = mma.multipliers
        for j, i in enumerate(rows):
            lid = self._auglag_lid.get(i)
            if lid is not None and lid in trainable:
                out[j] = float(jax.device_get(ravel_pytree(trainable[lid])[0][0]))
        return out

    def _collect_flax_modules(self) -> Dict[int, Model]:
        """Return ``{layer_id: Model}`` for every model in the problem."""
        from .trace_compiler import TraceCompiler

        result = {}
        for op in self.all_ops:
            for layer, _ in TraceCompiler.collect_dense_layers(op.expr):
                if isinstance(layer, Model) and layer.layer_id not in result:
                    result[layer.layer_id] = layer
        return result

    def set_optimizer(self, opt_fn, *, scale=None):
        """Set the same optimizer (and LR scale) on **all** models.

        Useful after ``core.load()`` when original Python variables are
        no longer connected to the loaded expression tree.

        Args:
            opt_fn: Optimizer factory with the rate baked in, e.g. ``optax.adam(1e-3)``.
            scale: Optional ``LearningRateSchedule`` / ``dlrs(...)`` / float that
                multiplies the optimizer's learning rate (see :meth:`Model.scale`).
        """
        for fm in self._collect_flax_modules().values():
            fm.optimizer(opt_fn)
            if scale is not None:
                fm.scale(scale)
        return self

    def get_constraint_tags(self, constraints: List) -> List[str]:
        """The primary domain tag (point set) each constraint is evaluated on.

        Args:
            constraints: the wrapped constraints.

        Returns:
            list[str]: one tag per constraint.
        """
        tags = []
        for expr in constraints:
            tag = get_primary_tag(expr)
            tags.append(tag if tag is not None else "default")
        return tags

    @staticmethod
    def _strip_reduction_for_resampling(expr: Placeholder) -> Placeholder:
        """Unwrap terminal reduction calls to recover pointwise residuals.

        If the constraint is ``residual.mse`` (or similar reduction),
        resampling needs the unreduced ``residual`` field to score points.

        Also handles ``weight * residual.mse`` patterns produced by adaptive
        loss balancers: walks through ``BinaryOp`` multiplication nodes and
        strips the reduction from the operand that contains it.

        Transparently unwraps ``OperationDef`` envelopes that
        ``wrap_constraints`` adds around every constraint expression.
        """
        # Unwrap OperationDef envelope if present.
        wrapped_in_opdef = isinstance(expr, OperationDef)
        if wrapped_in_opdef:
            node = cast(Placeholder, getattr(expr, "expr"))
        else:
            node = expr

        # Walk through BinaryOp wrappers (e.g. w0 * pde.mse) to find the
        # operand that carries the pointwise reduction.
        if isinstance(node, BinaryOp) and node.op == "*":
            left_stripped = core._strip_reduction_inner(node.left)
            right_stripped = core._strip_reduction_inner(node.right)
            # Prefer the operand whose strip actually changed something
            # (i.e. it had a reduction to unwrap).
            if left_stripped is not node.left:
                result = left_stripped
            elif right_stripped is not node.right:
                result = right_stripped
            else:
                # Neither side had a reduction — nothing to strip
                result = node
        else:
            result = core._strip_reduction_inner(node)

        # Re-wrap so the compiled expression list stays consistent.
        if wrapped_in_opdef and result is not node:
            return OperationDef(result)
        return expr if result is node else result

    @staticmethod
    def _strip_reduction_inner(node: Placeholder) -> Placeholder:
        """Peel off terminal FunctionCall nodes that reduce an axis."""
        while isinstance(node, FunctionCall) and getattr(node, "reduces", False) and len(node.args) == 1:
            node = node.args[0]
        return node

    def compute_tensor_dims(self, domain) -> Dict[str, Tuple]:
        """Input dimensions for each context entry, used to initialise the models.

        Args:
            domain: the domain whose context arrays are measured.

        Returns:
            dict: tag to its dimension tuple.
        """
        tensor_dims = {}
        if hasattr(domain, "context"):
            for name, tensor in domain.context.items():
                if isinstance(tensor, dict) or not hasattr(tensor, "shape"):
                    continue
                tensor_dims[name] = tensor.shape[
                    2:
                ]  # was 1 but I think 2 is right for the (B, T, ...) shape of context tensors
        return tensor_dims

    def _populate_missing_context_tags(self, domain) -> None:
        """Populate missing tags on a new eval domain.

        For tags originally created via ``domain.variable(..., sample=...)``,
        prefer re-sampling from the provided domain so the points reflect that
        domain's geometry. If a tag cannot be re-sampled there, fall back to
        copying the already-materialized context from ``self.domain``. Existing
        tags on the provided domain are never overwritten.
        """
        if self.domain is None or domain is self.domain:
            return

        source_context = getattr(self.domain, "context", None)
        target_context = getattr(domain, "context", None)
        if not source_context or target_context is None:
            return

        sample_records = getattr(self.domain, "sample_dict", None) or []
        for record in sample_records:
            if isinstance(record, dict):
                source_tag = record.get("source_tag")
                resolved_tag = record.get("resolved_tag", source_tag)
                sample = record.get("sample")
                resampling_strategy = record.get("resampling_strategy")
                normals = bool(record.get("normals", False))
                reverse_normals = bool(record.get("reverse_normals", False))
                view_factor = bool(record.get("view_factor", False))
            else:
                source_tag = record[0] if len(record) > 0 else None
                resolved_tag = source_tag
                sample = record[1] if len(record) > 1 else None
                resampling_strategy = record[2] if len(record) > 2 else None
                normals = bool(record[3]) if len(record) > 3 else False
                reverse_normals = False
                view_factor = bool(record[4]) if len(record) > 4 else False

            if source_tag is None or resolved_tag in target_context:
                continue

            if source_tag in getattr(domain, "_mesh_pool", {}) and isinstance(sample, tuple):
                try:
                    domain.variable(
                        source_tag,
                        sample=sample,
                        resampling_strategy=resampling_strategy,
                        normals=normals,
                        reverse_normals=reverse_normals,
                        view_factor=view_factor,
                    )
                    continue
                except Exception as exc:
                    self.log.warning(
                        f"Falling back to copied context for '{resolved_tag}': could not sample on provided domain ({exc})"
                    )

        # Carried over by reference, read-only: a copy would duplicate the training data once per eval domain.
        # A per-sample tag (leading axis = the training domain's samples) whose count differs from this domain's
        # cannot be paired with its samples, so it is left out; an expression that reads it fails with the tag's name.
        n_src = int(getattr(self.domain, "total_samples", 1) or 1)
        n_dst = int(getattr(domain, "total_samples", 1) or 1)
        per_sample = getattr(self.domain, "_param_tags", set())

        def _shared(x):
            if _is_lazy_source(x):
                return x
            v = np.asarray(x).view()
            v.flags.writeable = False
            return v

        for tag, value in source_context.items():
            if tag in target_context:
                continue
            if (
                tag in per_sample
                and n_src > 1
                and n_dst != n_src
                and getattr(value, "ndim", 0) >= 1
                and int(value.shape[0]) == n_src
            ):
                continue
            if isinstance(value, dict):
                target_context[tag] = jax.tree_util.tree_map(_shared, value)
            else:
                target_context[tag] = _shared(value)

        if hasattr(self.domain, "_param_tags") and hasattr(domain, "_param_tags"):
            domain._param_tags.update(tag for tag in self.domain._param_tags if tag in domain.context)

    def prepare_domain_data(self, domain) -> DomainData:
        """Convert domain data to JAX arrays for training."""
        if domain is None:
            raise ValueError("domain required")

        self._populate_missing_context_tags(domain)

        context = {}
        # List of tags that are MESH METADATA and should never be batched
        metadata_tags = [
            "JxW",
            "flat_cells",
            "global_areas",
            "N_flat",
            "dN_dx_flat",
            "dirichlet_nodes",
            "cells",
            "quad_points",
            "boundary_nodes",
            "surface_data",
            "v_grads_JxW_flat",
            "__time__",
        ]
        if hasattr(domain, "context"):
            for tag, arr in domain.context.items():
                # If it's a nested dictionary (like our VPINN surface_data), map safely
                if isinstance(arr, dict):
                    # 1. Convert leaves to JAX arrays pinned to CPU — GPU placement happens in solve()
                    arr = jax.tree_util.tree_map(lambda x: jax.device_put(x, _cpu_device()), arr)
                    # 2. Add the batch dimension [None, ...] to every array in the dict, FEM/static metadata dicts must stay unbatched
                    if tag in metadata_tags:
                        context[tag] = arr
                    else:
                        context[tag] = jax.tree_util.tree_map(lambda x: x[None, ...], arr)
                    # 3. Skip the rest of the loop for dictionaries!
                    continue
                    # Standard behavior for everything else (preserves backward compatibility)
                # Pin to CPU JAX array — GPU placement happens in solve()
                # A lazy source (h5py / zarr / memmap) passes straight through UNREAD -- this
                # `device_put` is the single point where a context entry would be materialized, and
                # reading a lazy handle here would defeat the whole point of attaching one. It is
                # sliced per batch instead, in `_host_batch`.
                if _is_lazy_source(arr):
                    context[tag] = arr
                    continue

                if not isinstance(arr, np.ndarray):  # a host array is already on the host: pinning it would copy it
                    arr = jax.device_put(arr, _cpu_device())

                if tag in metadata_tags:
                    context[tag] = arr
                elif hasattr(arr, "ndim") and arr.ndim >= 2:
                    context[tag] = arr
                else:
                    context[tag] = arr[None, ...]

        return DomainData(
            context=context,
            dimension=domain.dimension,
        )

    # Vpinn helpers
    def _is_marked_weak(self, node) -> bool:
        return isinstance(node, Placeholder) and bool(getattr(node, "_is_weak_expr", False))

    def _materialize_marked_weak(self, node, parent_is_weak: bool = False):
        from .utils.solver.weak_form import assemble_weak_form

        if node is None:
            return None

        is_weak = self._is_marked_weak(node)

        # Recurse through ordinary wrappers first.
        if isinstance(node, BinaryOp):
            left = self._materialize_marked_weak(node.left, parent_is_weak=is_weak)
            right = self._materialize_marked_weak(node.right, parent_is_weak=is_weak)
            if left is not node.left or right is not node.right:
                rebuilt_binary = BinaryOp(node.op, left, right)
                if is_weak:
                    setattr(rebuilt_binary, "_is_weak_expr", True)
                    setattr(
                        rebuilt_binary,
                        "_weak_root_id",
                        getattr(node, "_weak_root_id", None),
                    )
                node = rebuilt_binary

        elif isinstance(node, FunctionCall):
            new_args: List[Any] = []
            changed = False
            for a in node.args:
                if isinstance(a, Placeholder):
                    na = self._materialize_marked_weak(a, parent_is_weak=is_weak)
                    changed = changed or (na is not a)
                    new_args.append(na)
                else:
                    new_args.append(a)
            if changed:
                rebuilt_function = FunctionCall(node.fn, new_args, node._name, node.reduces_axis, node.kwargs)
                if is_weak:
                    setattr(rebuilt_function, "_is_weak_expr", True)
                    setattr(
                        rebuilt_function,
                        "_weak_root_id",
                        getattr(node, "_weak_root_id", None),
                    )
                node = rebuilt_function

        elif isinstance(node, OperationDef):
            new_expr = self._materialize_marked_weak(node.expr, parent_is_weak=is_weak)
            if new_expr is not node.expr:
                rebuilt_opdef = OperationDef(new_expr)
                rebuilt_opdef.name = getattr(node, "name", None)
                if is_weak:
                    setattr(rebuilt_opdef, "_is_weak_expr", True)
                    setattr(
                        rebuilt_opdef,
                        "_weak_root_id",
                        getattr(node, "_weak_root_id", None),
                    )
                node = rebuilt_opdef

        elif isinstance(node, Tracker):
            new_expr = self._materialize_marked_weak(node.expr, parent_is_weak=is_weak)
            if new_expr is not node.expr:
                rebuilt_tracker = Tracker(new_expr, interval=node.interval, reduce=node.reduce)
                if is_weak:
                    setattr(rebuilt_tracker, "_is_weak_expr", True)
                    setattr(
                        rebuilt_tracker,
                        "_weak_root_id",
                        getattr(node, "_weak_root_id", None),
                    )
                node = rebuilt_tracker

        # Replace only the OUTERMOST marked weak subtree, after wrapper recursion.
        if self._is_marked_weak(node) and not parent_is_weak:
            return assemble_weak_form(self.domain, node)

        return node

    # Training
    def _make_loss_fn(
        self,
        compiled_constraints_fn,
        batchsize,
        frozen,
        static,
        checkpoint_gradients=False,
        min_consecutive=1,
        n_extra=0,
    ):
        """Create loss function — evaluates ALL constraints in one combined call.

        ``n_extra``: the last ``n_extra`` outputs of ``compiled_constraints_fn`` are no rows but expressions evaluated
        beside them (sharing their solves), not differentiated: ``loss_fn`` then returns ``(total, (losses, extras))``.
        """
        # Only build a mask when `jno.le`/`jno.ge` is actually in use. With no inequality
        # constraints the aggregate stays the plain `jnp.mean(losses)` it has always been --
        # identical code, not merely an equivalent formula -- so nothing downstream shifts by an
        # ulp. It also keeps this correct for callers that compile a SUBSET of the constraints
        # (substeps, `compiled_constraints_fn=`), where a full-length mask would not broadcast.
        objective_mask = getattr(self, "_objective_mask", None) if getattr(self, "_inequality_idx", None) else None
        n_objective = float(int(np.asarray(objective_mask).sum())) if objective_mask is not None else 0.0
        penalty_mask = getattr(self, "_penalty_mask", None) if getattr(self, "_penalty_idx", None) else None
        # Point-axis mini-batch size, set by solve(points=...). Read once here (not inside loss_fn) so
        # it stays a Python static through the trace, exactly like `batchsize`.
        points = getattr(self, "_points", None)

        def loss_fn(trainable, context, rng):
            full_models = eqx.combine(trainable, frozen, static)
            full_models = _paramax.unwrap(full_models)

            if checkpoint_gradients:
                _fn, _bs, _pts = compiled_constraints_fn, batchsize, points

                # Equinox wrapper avoids JAX export false-positives in type stubs.
                @eqx.filter_checkpoint
                def _remat_eval(models, ctx, key):
                    return _fn(
                        models,
                        ctx,
                        batchsize=_bs,
                        key=key,
                        min_consecutive=min_consecutive,
                        points=_pts,
                    )

                all_residuals = _remat_eval(full_models, context, rng)
            else:
                # One call → one JAX function → XLA applies CSE across constraints
                all_residuals = compiled_constraints_fn(
                    full_models,
                    context,
                    batchsize=batchsize,
                    key=rng,
                    min_consecutive=min_consecutive,
                    points=points,
                )

            # all_residuals is a list of (B, T, ...) arrays — one per constraint
            if n_extra:
                extras = [jax.lax.stop_gradient(r) for r in all_residuals[-n_extra:]]
                all_residuals = all_residuals[:-n_extra]
            losses = jnp.stack([jnp.mean(r) for r in all_residuals])
            aux = (losses, extras) if n_extra else losses
            if objective_mask is None:
                return jnp.mean(losses), aux
            # `jno.le`/`jno.ge` entries are evaluated and differentiated with everything else --
            # they stay in `losses`, which is what reaches the optimiser hook -- but they are held
            # out of the scalar being descended. Summing a constraint into the objective would make
            # it a soft penalty on top of whatever the constrained optimiser does in the dual.
            obj = jnp.where(objective_mask, losses, 0.0)
            total = jnp.sum(obj) / n_objective
            if penalty_mask is not None:
                # Augmented-Lagrangian penalties: summed, not averaged with the objective rows, so
                # d(total)/d(lambda) is the violation itself and the multiplier update reads it exactly.
                total = total + jnp.sum(jnp.where(penalty_mask, losses, 0.0))
            return total, aux

        return loss_fn

    @staticmethod
    def _sample_batch_sizes(op, ctx) -> frozenset:
        """the sample-batch sizes the compiled function sees for ``op`` alone in context ``ctx`` (its tags' leading
        axes). Expressions with equal sizes evaluated in one program have the shapes each has alone."""
        from .trace import collect_tags
        from .trace_compiler import CONTEXT_METADATA_TAGS

        tags = collect_tags(op)
        return frozenset(
            int(arr.shape[0])
            for tag, arr in ctx.items()
            if tag in tags and tag != "__time__" and tag not in CONTEXT_METADATA_TAGS and getattr(arr, "ndim", 0) >= 1
        )

    def _program_set(self, key):
        """The program set of a solve whose step program is described by ``key`` (`_step_program_key`): the step and
        every program made with it (`_cache` in `solve`). A core keeps the sets of its last ``PROGRAM_SETS`` problem
        structures, so a run that switches between stages (freeze one block, train another, and back) compiles each
        stage once; sets of an earlier compiled problem (a rebuild recompiled its rows) are dropped at once, since
        they can never run again and hold that discretisation's constants."""
        sets = self.__dict__.setdefault("_program_sets", [])
        rows = self.compiled_constraints_fn
        sets[:] = [s for s in sets if s.get("__rows__") is rows]
        found = None if key is None else next((s for s in sets if s["__key__"] == key), None)
        if found is None:
            found = {"__key__": key, "__rows__": rows}
            if key is not None:  # an undescribable step is never reused, so not kept
                sets.append(found)
                while len(sets) > PROGRAM_SETS:
                    sets.pop(0)
                    self.log.info(
                        f"jno.core: more than {PROGRAM_SETS} problem structures in one run; the least recently used "
                        "one's programs are dropped (a return to it compiles again)."
                    )
        else:
            sets.remove(found)
            sets.append(found)  # most recently used last
        self._jit_program_cache = found
        return found

    def _make_track_fn(self, compiled_trackers, batchsize, frozen, static):
        """Create tracking function that evaluates monitored expressions.

        Returns a JIT-friendly function that evaluates *all* trackers.
        Interval-based gating is handled by the Python training loop.
        """

        def track_fn(trainable, context, rng):
            full_models = eqx.combine(trainable, frozen, static)
            full_models = _paramax.unwrap(full_models)
            results = []
            for _, fn in compiled_trackers:
                results.append(fn(full_models, context, batchsize=batchsize, key=rng))
            return results

        return track_fn

    def _step_program_key(self, trainable, opt_states, context, per_model_opts, settings):
        """A hashable description of the step program, or ``None`` if it cannot be described.

        ``None`` means "do not reuse": a signature that cannot be built must never compare equal to
        one that can, or a changed configuration would silently run the previous executable.

        Optimizers enter by ``(layer id, type name)``. That catches a swapped optimizer but not a
        changed learning rate on the same one, which is the standard ``jax.jit`` closure-staleness
        contract -- states live on the core, so a genuinely fresh run means a fresh core.

        The one place that contract had to be narrowed is a ``constrain()`` transform's own closure:
        see :func:`_reparam_scalar_constants`. A continuation schedule mutates a scalar there between
        solves, and nothing else in this key moves when it does.
        """
        try:
            opts = tuple(sorted((str(k), type(v).__name__) for k, v in dict(per_model_opts).items()))
            return (
                _tree_signature(trainable),
                _tree_signature(opt_states),
                _tree_signature(context),
                opts,
                tuple(settings),
                id(self.compiled_constraints_fn),
                _reparam_scalar_constants(self.models),
            )
        except Exception as exc:  # noqa: BLE001 — an undescribable configuration simply does not cache
            if os.environ.get("JNO_DEBUG_STEP_KEY") == "1":
                self.log.info(f"step program key unavailable ({type(exc).__name__}: {exc}); not caching")
            return None

    def make_step_fn(
        self,
        per_model_opts,
        batchsize,
        frozen,
        static,
        lr_schedules,
        group_lr_schedules=None,
        checkpoint_gradients=False,
        min_consecutive=1,
        compiled_constraints_fn=None,
        bayesian_handles=None,
        extra_exprs=(),
        extra_reduce=None,
    ):
        """Build a single JIT-compiled training step.

        Returns a function with signature::

            step(trainable, opt_states, rng, context, epoch, prev_losses)
                -> (trainable, opt_states, rng, next_epoch, total_loss, individual_losses)

        The training loop is a plain Python ``for`` loop which:
        * enables buffer donation at every step boundary,
        * allows host-resident data to be streamed per step,
        * makes progress logging trivial (no ``io_callback``).

        Args:
            batchsize: mini-batch size (``None`` for full batch).
            frozen: the frozen half of the partitioned parameters (``eqx.partition``).
            static: the static (non-array) half.
            group_lr_schedules: per-parameter-group schedules ``{layer_id_str: [(mask, schedule), ...]}`` set
                with ``model.mask(...).scale(...)``.
            min_consecutive: minimum number of consecutive time steps per constraint evaluation.
            per_model_opts: ``{layer_id_str: optax_chain}`` per-model optimizers.
            lr_schedules: ``{layer_id_str: LearningRateSchedule}``.
            checkpoint_gradients: Wrap constraint evaluations in ``jax.checkpoint``.
            compiled_constraints_fn: Override the default combined constraint function.
                Used by ``substeps`` to supply per-substep compiled functions.
            bayesian_handles: Optional ``{layer_id_str: _KernelHandle}`` for
                models configured with ``.bayesian()``.  Their per-step update
                runs a blackjax MCMC kernel instead of the optax chain.
            extra_exprs: evaluated in the step's forward pass with the constraints (sharing its solves), not
                differentiated; returned in the info dict under ``_STEP_EXTRAS``, through ``extra_reduce`` if given.
                The trackers ride here, instead of a program of their own that runs the forward pass again.
        """
        extra_exprs = list(extra_exprs)
        if extra_exprs and compiled_constraints_fn is not None:
            raise ValueError("make_step_fn: extra_exprs are compiled with the core's own constraints only.")
        _compiled_fn = compiled_constraints_fn if compiled_constraints_fn is not None else self.compiled_constraints_fn
        if extra_exprs:
            _compiled_fn = TraceCompiler.compile_multi_expression(list(self._constraint_exprs) + extra_exprs, self.all_ops)
        n_extra = len(extra_exprs)
        loss_fn = self._make_loss_fn(
            _compiled_fn,
            batchsize,
            frozen,
            static,
            checkpoint_gradients=checkpoint_gradients,
            min_consecutive=min_consecutive,
            n_extra=n_extra,
        )

        bayesian_handles = bayesian_handles or {}
        # ``per_model_opts`` and ``bayesian_handles`` use disjoint key
        # spaces under the composite-key scheme (Phase 16):
        #   * ``per_model_opts["<lid>"]``         — optax states (bare keys)
        #   * ``bayesian_handles["<lid>.<gi>"]``  — Bayesian/VI handles
        # A layer can have ENTRIES IN BOTH (Pattern B / D / E); each
        # entry's state lives at its own composite key in ``opt_states``,
        # so no wrapper is needed and the two loops below iterate
        # independently without unwrapping.
        opt_keys = sorted(per_model_opts.keys())
        bay_keys = sorted(bayesian_handles.keys())
        base_epoch = self._total_epochs
        _group_lr = group_lr_schedules or {}  # {k: [(mask, sched), ..., (None, global_sched)]}

        def step(trainable, opt_states, rng, context, start_epoch, prev_losses):
            rng, step_rng = jax.random.split(rng)

            def loss_wrapper(p):
                return loss_fn(p, context, step_rng)

            (total_loss, _aux), grads = jax.value_and_grad(loss_wrapper, has_aux=True)(trainable)
            individual_losses, extras = _aux if n_extra else (_aux, None)

            # ── per-model optimizer step (optax models only) ──
            for k in opt_keys:
                lid = int(k)
                model_grads = grads[lid]
                model_params = trainable[lid]

                updates, new_state = per_model_opts[k].update(
                    model_grads,
                    opt_states[k],
                    model_params,
                    value=total_loss,
                    grad=model_grads,
                    value_fn=lambda p, _lid=lid: loss_fn({**trainable, _lid: p}, context, step_rng)[0],
                )

                # Update LR — either per-group (masked chain) or single global.
                # _build_opt_chain wraps every optimizer with inject_hyperparams,
                # exposing the LR as state.hyperparams["learning_rate"].
                if k in _group_lr:
                    # new_state is a tuple: (masked_g0, masked_g1, ..., masked_default)
                    # Each MaskedState has .inner_state = InjectStatefulHyperparamsState
                    for i, sched in enumerate(_group_lr[k]):
                        lr_val = sched(base_epoch + start_epoch, individual_losses)
                        new_state[i].inner_state.hyperparams["learning_rate"] = jnp.asarray(
                            lr_val,
                            dtype=new_state[i].inner_state.hyperparams["learning_rate"].dtype,
                        )
                else:
                    lr_val = lr_schedules[k](base_epoch + start_epoch, individual_losses)
                    new_state.hyperparams["learning_rate"] = jnp.asarray(
                        lr_val, dtype=opt_states[k].hyperparams["learning_rate"].dtype
                    )

                trainable = {
                    **trainable,
                    lid: optax.apply_updates(model_params, updates),
                }
                opt_states = {**opt_states, k: new_state}

            # ── per-model Bayesian step (blackjax kernels) ──
            # Set of Bayesian lids — chain-indexed slicing applies to these
            # other Bayesian models inside each chain's logdensity closure.
            _bay_lid_set = {_lid_of(_k) for _k in bay_keys}

            # Per-step kernel info, accumulated across the Bayesian Gibbs
            # cycle and returned alongside losses so the outer loop can
            # buffer divergences / acceptance / energy alongside samples.
            bayesian_info: Dict[str, Dict[str, jnp.ndarray]] = {}

            def _pos_of(_state, _kind):
                # K-leading current position of a kernel state.  SG-MCMC
                # states ARE the position; HMC-family states carry it on
                # ``.position``; VI states carry the variational mean on
                # ``.mu`` (used as a per-step representative — actual VI
                # samples are drawn post-solve from the fitted state).
                if _kind == "vi":
                    return _state.mu
                return _state if _kind == "grad_estimator" else _state.position

            for k in bay_keys:
                lid = _lid_of(k)
                handle = bayesian_handles[k]
                rng, kernel_key = jax.random.split(rng)

                if handle.num_chains == 1:
                    # ── K=1 backward-compat path ──
                    # Closure form bit-identical to pre-multi-chain code
                    # (no extra factory indirection, no chain-index gather).
                    # ``bayesian.step`` recognises K=1 and avoids vmap;
                    # ``init_state`` keeps state without a K axis.  This
                    # preserves JAX donation/sharding/JIT-trace behaviour.
                    def logdensity_fn(p, _lid=lid, _h=handle):
                        full = {**trainable, _lid: p}
                        nll, _ = loss_fn(full, context, step_rng)
                        return -_h.likelihood_scale * nll + _h.prior_fn(p)

                    def grad_estimator(p, minibatch, _lid=lid, _h=handle):
                        def neg_log_post(pp):
                            full = {**trainable, _lid: pp}
                            nll, _ = loss_fn(full, minibatch, step_rng)
                            return -_h.likelihood_scale * nll + _h.prior_fn(pp)

                        return jax.grad(neg_log_post)(p)

                    new_state, new_position, info_dict = jno_bayesian.step(
                        handle,
                        kernel_key,
                        opt_states[k],
                        trainable[lid],
                        logdensity_fn,
                        grad_estimator,
                        context,
                    )
                    trainable = {**trainable, lid: new_position}
                    opt_states = {**opt_states, k: new_state}
                    bayesian_info[k] = info_dict
                    continue

                # ── K>1 multi-chain path ──
                # Snapshot per-chain positions of every Bayesian model
                # from ``opt_states`` (K-leading by construction).
                # Iterating ``bay_keys`` in sorted order gives
                # deterministic Gibbs cycling.
                # K-leading masked-subset positions, keyed by composite
                # Bayesian key.  For Pattern D + K>1 multiple groups on the
                # same layer share trainable[lid] but have distinct kernel
                # states under different composite keys.
                _bay_positions_K = {_bk: _pos_of(opt_states[_bk], bayesian_handles[_bk].kind) for _bk in bay_keys}

                def logdensity_factory(p, k_idx, _lid=lid, _h=handle, _bay=_bay_lid_set, _bp=_bay_positions_K):
                    # For K>1 with multiple Bayesian groups on the same
                    # layer (Pattern D), this group's chain-k logdensity
                    # uses trainable[_lid] for the unmasked complement
                    # (which includes other groups' chain-0 positions —
                    # SAEM-style simplification, mirroring Pattern B's
                    # treatment of the optax body).  Cross-layer Bayesian
                    # models continue to use proper chain-aligned slicing.
                    per_chain = {}
                    for _olid, _ov in trainable.items():
                        if _olid == _lid:
                            per_chain[_olid] = p
                        elif _olid in _bay:
                            # Pick *any* Bayesian handle on _olid for its
                            # chain-k position.  For single-group layers
                            # (the common case) there's exactly one.
                            _other_keys = [_bk for _bk in _bp if _lid_of(_bk) == _olid]
                            if _other_keys:
                                _other_pos = _bp[_other_keys[0]]
                                per_chain[_olid] = jax.tree_util.tree_map(lambda x, _ki=k_idx: x[_ki], _other_pos)
                            else:
                                per_chain[_olid] = _ov
                        else:
                            per_chain[_olid] = _ov
                    nll, _ = loss_fn(per_chain, context, step_rng)
                    return -_h.likelihood_scale * nll + _h.prior_fn(p)

                def grad_estimator_factory(
                    p, minibatch, k_idx, _lid=lid, _h=handle, _bay=_bay_lid_set, _bp=_bay_positions_K
                ):
                    def neg_log_post(pp):
                        per_chain = {}
                        for _olid, _ov in trainable.items():
                            if _olid == _lid:
                                per_chain[_olid] = pp
                            elif _olid in _bay:
                                _other_keys = [_bk for _bk in _bp if _lid_of(_bk) == _olid]
                                if _other_keys:
                                    _other_pos = _bp[_other_keys[0]]
                                    per_chain[_olid] = jax.tree_util.tree_map(lambda x, _ki=k_idx: x[_ki], _other_pos)
                                else:
                                    per_chain[_olid] = _ov
                            else:
                                per_chain[_olid] = _ov
                        nll, _ = loss_fn(per_chain, minibatch, step_rng)
                        return -_h.likelihood_scale * nll + _h.prior_fn(pp)

                    return jax.grad(neg_log_post)(p)

                new_state, new_position, info_dict = jno_bayesian.step(
                    handle,
                    kernel_key,
                    opt_states[k],
                    trainable[lid],
                    logdensity_factory,
                    grad_estimator_factory,
                    context,
                )

                # K>1: trainable keeps chain-0 as the representative for
                # the outer ``value_and_grad`` / ``individual_losses``
                # logging.  Mixed-mode caveat: optax-trained parameters
                # compute gradients against chain 0 of Bayesian models.
                trainable = {**trainable, lid: jax.tree_util.tree_map(lambda x: x[0], new_position)}
                opt_states = {**opt_states, k: new_state}
                bayesian_info[k] = info_dict

            next_epoch = start_epoch + jnp.asarray(1, dtype=start_epoch.dtype)
            if n_extra:
                bayesian_info = {**bayesian_info, _STEP_EXTRAS: extras if extra_reduce is None else extra_reduce(extras)}
            return trainable, opt_states, rng, next_epoch, total_loss, individual_losses, bayesian_info

        return step

    def make_mcmc_scan_fn(
        self,
        bayesian_handles,
        batchsize,
        frozen,
        static,
        compiled_constraints_fn=None,
        checkpoint_gradients=False,
        min_consecutive=1,
        warmup: int = 0,
        keep: int = 0,
        thin: int = 1,
    ):
        """Build a JIT-compatible scan function for the pure-Bayesian fastpath.

        Closes the three performance gaps in pure-Bayesian solves:

        1. No outer ``value_and_grad`` — only the Bayesian kernels compute
           their gradients (the slow-path discards the outer ``grads`` for
           pure-Bayesian anyway).
        2. ``warmup`` steps run inside a ``jax.lax.fori_loop`` (no sample
           accumulation); ``keep * thin`` post-warmup steps run inside a
           single ``jax.lax.scan`` (one XLA program, stacked sample output).
        3. Samples are stacked inside XLA and returned as one
           ``(keep, *param)`` (K=1) / ``(keep, K, *param)`` (K>1) tensor
           per Bayesian lid — one host transfer per scan-call, not one per
           step.

        Signature of the returned function::

            scan_fn(trainable, opt_states, rng, context)
                -> (trainable, opt_states, rng, samples)

        where ``samples`` is a dict keyed by ``bayesian_handles`` keys, each
        entry stacked along a leading axis of length ``keep``.

        Args:
            bayesian_handles: ``{key: _KernelHandle}`` of the Bayesian models.
            batchsize: mini-batch size (``None`` for full batch).
            frozen: the frozen half of the partitioned parameters (``eqx.partition``).
            static: the static (non-array) half.
            compiled_constraints_fn: override of the combined constraint function.
            checkpoint_gradients: wrap constraint evaluations in ``jax.checkpoint``.
            min_consecutive: minimum number of consecutive time steps per constraint evaluation.
            warmup: number of warm-up (discarded) steps.
            keep: number of samples kept.
            thin: steps between kept samples.
        """
        if compiled_constraints_fn is None:
            compiled_constraints_fn = self.compiled_constraints_fn
        loss_fn = self._make_loss_fn(
            compiled_constraints_fn,
            batchsize,
            frozen,
            static,
            checkpoint_gradients=checkpoint_gradients,
            min_consecutive=min_consecutive,
        )
        bay_keys = sorted(bayesian_handles.keys())
        _bay_lid_set = {_lid_of(_k) for _k in bay_keys}

        def _pos_of(_state, _kind):
            if _kind == "vi":
                return _state.mu
            return _state if _kind == "grad_estimator" else _state.position

        def _one_step(trainable, opt_states, rng, context):
            """Single Bayesian Gibbs cycle — no outer value_and_grad."""
            rng, step_rng = jax.random.split(rng)
            step_info: Dict[str, Dict[str, jnp.ndarray]] = {}
            for k in bay_keys:
                lid = _lid_of(k)
                handle = bayesian_handles[k]
                rng, kernel_key = jax.random.split(rng)

                if handle.num_chains == 1:
                    # K=1 OLD-style closures — bit-identical to slow-path.
                    def logdensity_fn(p, _lid=lid, _h=handle):
                        full = {**trainable, _lid: p}
                        nll, _ = loss_fn(full, context, step_rng)
                        return -_h.likelihood_scale * nll + _h.prior_fn(p)

                    def grad_estimator(p, minibatch, _lid=lid, _h=handle):
                        def neg_log_post(pp):
                            full = {**trainable, _lid: pp}
                            nll, _ = loss_fn(full, minibatch, step_rng)
                            return -_h.likelihood_scale * nll + _h.prior_fn(pp)

                        return jax.grad(neg_log_post)(p)

                    new_state, new_position, info_dict = jno_bayesian.step(
                        handle,
                        kernel_key,
                        opt_states[k],
                        trainable[lid],
                        logdensity_fn,
                        grad_estimator,
                        context,
                    )
                    trainable = {**trainable, lid: new_position}
                else:
                    # K>1 chain-indexed factories — keyed by composite
                    # Bayesian key so Pattern D's multi-group-per-layer
                    # case works (each group has its own K-leading state).
                    _bay_positions_K = {_bk: _pos_of(opt_states[_bk], bayesian_handles[_bk].kind) for _bk in bay_keys}

                    def logdensity_factory(p, k_idx, _lid=lid, _h=handle, _bay=_bay_lid_set, _bp=_bay_positions_K):
                        per_chain = {}
                        for _olid, _ov in trainable.items():
                            if _olid == _lid:
                                per_chain[_olid] = p
                            elif _olid in _bay:
                                _ok = [_bk for _bk in _bp if _lid_of(_bk) == _olid]
                                if _ok:
                                    per_chain[_olid] = jax.tree_util.tree_map(lambda x, _ki=k_idx: x[_ki], _bp[_ok[0]])
                                else:
                                    per_chain[_olid] = _ov
                            else:
                                per_chain[_olid] = _ov
                        nll, _ = loss_fn(per_chain, context, step_rng)
                        return -_h.likelihood_scale * nll + _h.prior_fn(p)

                    def grad_estimator_factory(
                        p, minibatch, k_idx, _lid=lid, _h=handle, _bay=_bay_lid_set, _bp=_bay_positions_K
                    ):
                        def neg_log_post(pp):
                            per_chain = {}
                            for _olid, _ov in trainable.items():
                                if _olid == _lid:
                                    per_chain[_olid] = pp
                                elif _olid in _bay:
                                    _ok = [_bk for _bk in _bp if _lid_of(_bk) == _olid]
                                    if _ok:
                                        per_chain[_olid] = jax.tree_util.tree_map(lambda x, _ki=k_idx: x[_ki], _bp[_ok[0]])
                                    else:
                                        per_chain[_olid] = _ov
                                else:
                                    per_chain[_olid] = _ov
                            nll, _ = loss_fn(per_chain, minibatch, step_rng)
                            return -_h.likelihood_scale * nll + _h.prior_fn(pp)

                        return jax.grad(neg_log_post)(p)

                    new_state, new_position, info_dict = jno_bayesian.step(
                        handle,
                        kernel_key,
                        opt_states[k],
                        trainable[lid],
                        logdensity_factory,
                        grad_estimator_factory,
                        context,
                    )
                    # K>1: trainable keeps chain-0 representative.
                    trainable = {**trainable, lid: jax.tree_util.tree_map(lambda x: x[0], new_position)}
                opt_states = {**opt_states, k: new_state}
                step_info[k] = info_dict

            return trainable, opt_states, rng, step_info

        def scan_fn(trainable, opt_states, rng, context):
            """Run ``warmup`` warmup steps (no collection) + ``keep`` outer
            iterations each running ``thin`` inner steps (one sample per
            outer iter).  Returns
            ``(trainable, opt_states, rng, samples, infos)`` where
            ``infos[bay_key][field]`` has leading axis ``keep`` (one
            entry per kept sample) and trailing per-chain shape.
            """
            # --- Phase A: warmup (fori_loop, no sample accumulation) ---
            if warmup > 0:

                def _warmup_body(_i, carry):
                    tr, os_, rg = carry
                    tr, os_, rg, _ = _one_step(tr, os_, rg, context)
                    return tr, os_, rg

                trainable, opt_states, rng = jax.lax.fori_loop(0, warmup, _warmup_body, (trainable, opt_states, rng))

            # --- Phase B: scan over `keep` outer iters × `thin` inner steps ---
            def _outer_body(carry, _):
                tr, os_, rg = carry

                # ``thin`` inner steps total per kept sample.  Run
                # ``thin - 1`` in a fori_loop (positions advance, info
                # discarded), then the final transition out-of-loop so
                # we capture the info that corresponds to the buffered
                # sample.  For ``thin == 1`` the fori_loop is skipped.
                if thin > 1:

                    def _inner_body(_j, c):
                        tr_i, os_i, rg_i, _ = _one_step(c[0], c[1], c[2], context)
                        return tr_i, os_i, rg_i

                    tr, os_, rg = jax.lax.fori_loop(0, thin - 1, _inner_body, (tr, os_, rg))

                tr, os_, rg, info = _one_step(tr, os_, rg, context)

                # Sample = full position per Bayesian/VI lid.  For masked
                # handles the kernel state holds only the masked subset:
                # for K=1, ``tr[lid]`` carries the post-step full
                # reassembled position; for K>1 (Phase 15), the kernel
                # state's K-leading masked positions must be reassembled
                # per chain with the unmasked complement from ``tr``.
                sample = {}
                for k in bay_keys:
                    handle = bayesian_handles[k]
                    lid_k = _lid_of(k)
                    if handle.param_mask is not None:
                        if handle.num_chains == 1:
                            sample[k] = tr[lid_k]
                        else:
                            _state_k = os_[k]
                            _masked_K = _state_k if handle.kind == "grad_estimator" else _state_k.position
                            _unmasked_full = eqx.filter(tr[lid_k], handle.param_mask, inverse=True)
                            sample[k] = jax.vmap(lambda head_k, _u=_unmasked_full: eqx.combine(head_k, _u))(_masked_K)
                    else:
                        sample[k] = _pos_of(os_[k], handle.kind)
                return (tr, os_, rg), (sample, info)

            if keep > 0:
                (trainable, opt_states, rng), (samples, infos) = jax.lax.scan(
                    _outer_body, (trainable, opt_states, rng), None, length=keep
                )
            else:
                samples = {k: jnp.zeros((0,)) for k in bay_keys}
                infos = {k: {} for k in bay_keys}

            return trainable, opt_states, rng, samples, infos

        return scan_fn

    def make_grad_fn(
        self,
        batchsize,
        frozen,
        static,
        checkpoint_gradients=False,
        min_consecutive=1,
        jacobian=None,
        extra_exprs=(),
        extra_reduce=None,
    ):
        """Build a function that computes gradients without an optimizer update.

        Returns a function with signature::

            grad_fn(trainable, rng, context)
                -> (grads, total_loss, individual_losses)

        Used by gradient accumulation to compute gradients on multiple
        micro-batches before averaging and applying a single update.

        Args:
            batchsize: mini-batch size (``None`` for full batch).
            frozen: the frozen half of the partitioned parameters (``eqx.partition``).
            static: the static (non-array) half.
            checkpoint_gradients: wrap constraint evaluations in ``jax.checkpoint``.
            min_consecutive: minimum number of consecutive time steps per constraint evaluation.
            jacobian: ``(rows, lids)`` to also return constraint-row Jacobians for a constrained optimiser
                (MMA): the rows of ``individual_losses`` and the parameter blocks, raveled in that order.
                ``None`` returns only the objective gradient.
            extra_exprs: evaluated in the same forward pass as the rows, sharing its solves, not differentiated, and
                returned after the Jacobian (``None`` without one), through ``extra_reduce`` if given.
        """
        extra_exprs = list(extra_exprs)
        n_extra = len(extra_exprs)
        loss_fn = self._make_loss_fn(
            (
                TraceCompiler.compile_multi_expression(list(self._constraint_exprs) + extra_exprs, self.all_ops)
                if n_extra
                else self.compiled_constraints_fn
            ),
            batchsize,
            frozen,
            static,
            checkpoint_gradients=checkpoint_gradients,
            min_consecutive=min_consecutive,
            n_extra=n_extra,
        )

        def _reduced(extras):
            return extras if extra_reduce is None else extra_reduce(extras)

        def grad_fn(trainable, rng, context):
            rng, step_rng = jax.random.split(rng)

            def loss_wrapper(p):
                return loss_fn(p, context, step_rng)

            (total_loss, _aux), grads = jax.value_and_grad(loss_wrapper, has_aux=True)(trainable)
            if not n_extra:
                return grads, rng, total_loss, _aux
            individual_losses, extras = _aux
            return grads, rng, total_loss, individual_losses, None, _reduced(extras)

        if jacobian is None:
            return grad_fn
        rows, lids = list(jacobian[0]), list(jacobian[1])

        def grad_jac_fn(trainable, rng, context):
            """The objective gradient AND the constraint rows (w.r.t. the blocks ``lids``, raveled in that order)
            from ONE forward pass: one ``jax.vjp``, then its pullback over the stacked seeds (objective first,
            then one per row) in ONE ``lax.map``. A constrained optimiser otherwise ran a second program for its
            Jacobian, with a second forward solve -- a second factorisation of every FEM system per step.

            ``lax.map`` and not a Python loop: each pullback call traces the whole backward graph again (every
            solve's adjoint, every assembly), so a loop put 1 + rows copies of it into the program and the
            compile grew with the number of constraints. The map traces it once and runs it once per seed, in
            sequence, so the peak memory is one backward pass. Not ``vmap`` (or ``lax.map(batch_size=...)``):
            that holds every row's backward pass at once and batches host-callback and sparse solves, whose
            cotangents ``custom_linear_solve`` gets wrong under ``vmap`` (see ``shared_solve.py``)."""
            from jax.flatten_util import ravel_pytree

            rng, step_rng = jax.random.split(rng)

            def loss_wrapper(p):
                with jax.named_scope("jno/core/loss"):
                    total_, aux_ = loss_fn(p, context, step_rng)
                    losses_, extras_ = aux_ if n_extra else (aux_, [])
                    return (total_, losses_), extras_

            (total_loss, losses), pullback, extras = jax.vjp(loss_wrapper, trainable, has_aux=True)
            n = 1 + len(rows)
            seed_total = jnp.zeros((n,) + jnp.shape(total_loss), total_loss.dtype).at[0].set(1)
            seed_rows = np.zeros((n,) + tuple(jnp.shape(losses)))
            for r, i in enumerate(rows):
                seed_rows[(r + 1, i)] = 1.0
            seed_rows = jnp.asarray(seed_rows, losses.dtype)

            def one(seed):
                (g,) = pullback(seed)
                block = jnp.concatenate([leaf.ravel() for lid in lids for leaf in jax.tree_util.tree_leaves(g[lid])])
                return ravel_pytree(g)[0], block

            flat, blocks = jax.lax.map(one, (seed_total, seed_rows))
            grads = ravel_pytree(trainable)[1](flat[0])
            out = (grads, rng, total_loss, losses, blocks[1:] if rows else jnp.zeros((0, 1)))
            return out + (_reduced(extras),) if n_extra else out

        return grad_jac_fn

    def make_apply_fn(
        self,
        per_model_opts,
        lr_schedules,
        group_lr_schedules=None,
    ):
        """Build a function that applies pre-computed gradients via the optimizer.

        Returns a function with signature::

            apply_fn(trainable, opt_states, grads, epoch, prev_losses)
                -> (trainable, opt_states)

        Used together with :meth:`make_grad_fn` for gradient accumulation.

        Args:
            per_model_opts: ``{layer_id_str: optax_chain}`` per-model optimizers.
            lr_schedules: ``{layer_id_str: LearningRateSchedule}``.
            group_lr_schedules: per-parameter-group schedules, as for :meth:`make_step_fn`.
        """
        lid_keys = sorted(per_model_opts.keys())
        base_epoch = self._total_epochs
        _group_lr = group_lr_schedules or {}

        def apply_fn(trainable, opt_states, grads, epoch, prev_losses):
            for k in lid_keys:
                lid = int(k)
                model_grads = grads[lid]
                model_params = trainable[lid]

                updates, new_state = per_model_opts[k].update(
                    model_grads,
                    opt_states[k],
                    model_params,
                )

                # Update LR via inject_hyperparams (see make_step_fn for shape).
                if k in _group_lr:
                    for i, sched in enumerate(_group_lr[k]):
                        lr_val = sched(base_epoch + epoch, prev_losses)
                        new_state[i].inner_state.hyperparams["learning_rate"] = jnp.asarray(
                            lr_val,
                            dtype=new_state[i].inner_state.hyperparams["learning_rate"].dtype,
                        )
                else:
                    lr_val = lr_schedules[k](base_epoch + epoch, prev_losses)
                    new_state.hyperparams["learning_rate"] = jnp.asarray(
                        lr_val,
                        dtype=opt_states[k].hyperparams["learning_rate"].dtype,
                    )

                trainable = {
                    **trainable,
                    lid: optax.apply_updates(model_params, updates),
                }
                opt_states = {
                    **opt_states,
                    k: new_state,
                }

            return trainable, opt_states

        return apply_fn

    def compile(self, mesh: Optional[Tuple[int, ...]] = (1, 1)):
        """Compile the constraint list: wrap, deduplicate and fuse expressions, prepare the domain data,
        and initialise and shard the models.

        Called by :meth:`solve` and :meth:`eval`; call it directly only to compile ahead of time.

        Args:
            mesh: device-mesh shape ``(batch, model)`` for data and model parallelism; ``(1, 1)`` runs
                on one device.
        """
        # === Parallelism ===
        self._setup_parallelism(mesh)

        # === Preprocessing ===
        # Check if its Vpinn and routes accordingly
        constraints_in = [self._materialize_marked_weak(c) for c in self.constraints]
        constraints = self.wrap_constraints(constraints_in)

        # === Collect operations and tags ===
        self.all_ops = self.collect_unique_operations(constraints)

        # === CSE: deduplicate shared sub-expressions ===
        constraints = [cse(c) for c in constraints]
        # === Fuse Σᵢ ∂²u/∂xᵢ² into one Laplacian node ===
        # Runs after CSE so structurally identical targets are already a single
        # object and the per-coordinate terms can be matched by identity; the
        # second CSE re-shares whatever the rewrite introduced.
        constraints = [cse(fuse_laplacian(refuse_point_index(c))) for c in constraints]
        self.all_ops = self.collect_unique_operations(constraints)

        # === Prepare domain data ===
        # An eval-only core (no constraints) may carry no domain yet — it is
        # supplied to eval(). Skip the domain-dependent setup in that case;
        # with no ops there are no models to initialise anyway.
        if self.domain is not None:
            self.domain_data = self.prepare_domain_data(self.domain)
            tensor_dims = self.compute_tensor_dims(self.domain)

            # === Initialize models ===
            self.models, self.rng = TraceCompiler.init_layer_params(
                self.all_ops, self.domain_data.dimension, tensor_dims, self.rng, self.log
            )

            # === Apply sharding to model arrays ===
            self.models = self._shard_params(self.models)

            # The core keeps its OWN copy of every model from here on: `self.models` is what
            # training updates and what eval reads, and `_shard_params` already returns fresh
            # trees, so the objects hanging off the expression (`param.model.module`) are no
            # longer the ones being evaluated. Remember which module object each layer carried
            # when the core last read it -- `solve()` refreshes this at its write-back -- so a
            # swap the core has NOT seen can be caught instead of silently ignored (see
            # `_check_modules_unchanged`).
            self._module_refs = {lid: layer.module for lid, layer in self._collect_flax_modules().items()}
            mark_pointwise_targets(constraints, self._unwrapped_models, self.domain_data.context, self.log)
        else:
            self.domain_data = None
            self.models = {}
            self._module_refs = {}

        # === Compile constraints and trackers ===
        self.compiled_trackers = []
        self._tracker_reduce_fns = []
        self._constraint_exprs = []  # raw expressions for shape tracing
        # Original (pre-wrap, pre-CSE) constraint expressions in the same order
        # as ``_constraint_exprs`` — used by callbacks like residual_stats /
        # hessian_spectrum that accept a ``constraints=`` subset and need to
        # identity-match the user's original Python objects.
        self._user_constraint_exprs = []
        self._tracker_exprs = []
        self._constraint_names: list[str | None] = []
        self._tracker_names: list[str | None] = []
        constraint_exprs = []
        # Indices (into the constraint vector) of entries that are INEQUALITY CONSTRAINTS rather
        # than losses. They are compiled and differentiated with everything else -- a constrained
        # optimiser needs their value and gradient -- but they are left out of the scalar the
        # optimiser descends. See `jno.le` and `_make_loss_fn`.
        self._inequality_idx: list[int] = []
        self._inequality_senses: list[str] = []
        # Rows of `.auglag()` constraints (a subset of the inequality rows: handled by their own
        # multipliers, not by a constrained optimiser), and the rows of their penalties, which are
        # summed into the loss unaveraged so each multiplier reads its exact gradient.
        self._auglag_idx: list[int] = []
        self._penalty_idx: list[int] = []
        # Rows of `jno.eq` constraints (a subset of the `.auglag()` rows): feasible at |g| = 0, not g <= 0.
        self._equality_idx: list[int] = []
        # Row -> layer id of its `.auglag()` multiplier parameter, read for the progress line and logs.
        self._auglag_lid: dict[int, int] = {}

        for orig_expr, expr in zip(self.constraints, constraints):
            inner = expr
            tracker_interval = None
            tracker_reduce = None
            inequality_sense = None
            _bare = expr.expr if isinstance(expr, OperationDef) else expr
            penalty = bool(getattr(_bare, "_auglag_penalty", False))
            if isinstance(expr, OperationDef) and isinstance(expr.expr, Tracker):
                tracker_interval = expr.expr.interval
                tracker_reduce = expr.expr.reduce
                inner = OperationDef(expr.expr.expr)
            elif isinstance(expr, Tracker):
                tracker_interval = expr.interval
                tracker_reduce = expr.reduce
                inner = expr.expr
            elif isinstance(expr, OperationDef) and isinstance(expr.expr, Constraint):
                inequality_sense = expr.expr.sense
                inner = OperationDef(_one_value(expr.expr.residual, expr.expr.sense))
            elif isinstance(expr, Constraint):
                inequality_sense = expr.sense
                inner = _one_value(expr.residual, expr.sense)

            if inequality_sense is not None:
                if isinstance(_bare, AugLagConstraint):
                    self._auglag_idx.append(len(constraint_exprs))
                    self._auglag_lid[len(constraint_exprs)] = _bare.state.model.layer_id
                elif inequality_sense == "eq":
                    raise ValueError(
                        "jno.core: a jno.eq constraint is enforced only by an augmented Lagrangian; "
                        "write jno.eq(g, b).auglag(). MMA and GCMMA take inequalities only."
                    )
                if inequality_sense == "eq":
                    self._equality_idx.append(len(constraint_exprs))
                self._inequality_idx.append(len(constraint_exprs))
                self._inequality_senses.append(inequality_sense)
            if penalty:
                self._penalty_idx.append(len(constraint_exprs))

            if tracker_interval is not None:
                fn_expr = TraceCompiler.compile_traced_expression(inner, self.all_ops)
                self.compiled_trackers.append((tracker_interval, fn_expr))
                self._tracker_reduce_fns.append(tracker_reduce)
                self._tracker_exprs.append(inner)
                self._tracker_names.append(_extract_user_name(orig_expr))
            else:
                constraint_exprs.append(inner)
                self._constraint_exprs.append(inner)
                self._user_constraint_exprs.append(orig_expr)
                _nm = _extract_user_name(orig_expr)
                self._constraint_names.append(f"auglag({_nm})" if penalty and _nm else ("auglag" if penalty else _nm))

        # Compile all normal constraints in ONE combined function so XLA
        # can apply CSE across shared sub-expressions.
        self.compiled_constraints_fn = TraceCompiler.compile_multi_expression(constraint_exprs, self.all_ops)
        self.n_constraints = len(constraint_exprs)
        # A SECOND unit holding only the inequality rows, for the constraint Jacobian.
        #
        # MMA needs a gradient per `jno.le` row, and takes them as one shared `jax.vjp` over the
        # stacked residuals plus one pullback per row (`rowwise_jacobian`). Sharing the forward pass
        # is the right instinct, but every pullback then re-walks the WHOLE tape -- including the
        # objective's, which for a PDE-constrained problem contains a sparse factorisation the
        # constraint rows do not depend on. Its cotangent is zero and JAX runs it anyway.
        #
        # Compiling the inequality rows on their own is correct BY CONSTRUCTION: a Jacobian taken
        # over a function that computes exactly those rows is exactly those rows, whatever the other
        # residuals contain. So no dependency analysis is needed, and a row that genuinely does need
        # the solve still gets it -- shared with the other rows in this unit, since
        # `compile_multi_expression` evaluates them through one `TraceEvaluator`.
        #
        # Measured on a 3-D topology optimisation (7 residuals, 6 of them `jno.le` on mesh geometry
        # and volume): the shared-tape Jacobian cost 214 ms per row, of which only 37 ms was the
        # wasted factorisation -- the rest was re-walking the objective's assembly tape once per row.
        self.compiled_inequality_fn = (
            TraceCompiler.compile_multi_expression([constraint_exprs[_i] for _i in self._inequality_idx], self.all_ops)
            if self._inequality_idx
            else None
        )
        # Whether some inequality row shares work with the objective: a node of both that is neither a
        # parameter nor a literal (a solve, an assembly). Only then does one shared program pay off -- one
        # forward pass serving both; otherwise its pullbacks run the objective's backward pass once per row
        # with a zero cotangent, and the rows' own unit above is cheaper.
        self._ineq_shares_objective = _rows_share_work(
            [constraint_exprs[_i] for _i in self._inequality_idx],
            [e for _i, e in enumerate(constraint_exprs) if _i not in set(self._inequality_idx + self._penalty_idx)],
        )
        # Boolean row selector for the entries the loss is the mean OF. Built once, here, so the
        # step function stays free of Python-level branching.
        _obj = np.ones(self.n_constraints, dtype=bool)
        for _i in self._inequality_idx + self._penalty_idx:
            _obj[_i] = False
        if self._inequality_idx and not _obj.any():
            raise ValueError(
                "jno.core: every entry is an inequality constraint, so there is no objective to "
                "minimise. Add the quantity you want minimised as a plain (unwrapped) entry."
            )
        self._objective_mask = jnp.asarray(_obj)
        _pen = np.zeros(self.n_constraints, dtype=bool)
        _pen[self._penalty_idx] = True
        self._penalty_mask = jnp.asarray(_pen)

        # Keep tag metadata and a pointwise residual function for adaptive
        # resampling. The normal training loss still uses reduced constraints
        # in ``self.compiled_constraints_fn``.
        self._resample_exprs = [self._strip_reduction_for_resampling(expr) for expr in self._constraint_exprs]
        # Derive tags from the *stripped* expressions so that adaptive-weight
        # wrappers (which reference all losses) don't contaminate the tag set.
        self._constraint_tags = self.get_constraint_tags(self._resample_exprs)
        self.compiled_resample_constraints_fn = TraceCompiler.compile_multi_expression(self._resample_exprs, self.all_ops)

        # Clear cached eval JITs — all_ops changed so compiled closures are stale.
        self._eval_cache.clear()

        # self.log.info(f"There are a total of {self.count(self.models)} trainable parameters in the network/s.")
        return None

    def solve(
        self,
        epochs: int = 1000,
        batchsize: Optional[int] = None,
        points: Optional[int] = None,
        checkpoint_gradients: bool = False,
        offload_data: bool = False,
        inner_steps: int = 1,
        accumulation_steps: int = 1,
        min_consecutive: Optional[int] = 1,
        profile: bool = False,
        callbacks: Optional[List] = None,
        substeps: list | None = None,
        log: bool | int | None = None,
        coupling=None,
    ) -> "statistics":
        """Train using per-model optimizers attached via ``model.optimizer()``.

        Every model used in the constraints **must** have an optimizer
        attached before calling ``solve()``.  Models can optionally be
        frozen (``model.freeze()``) or have LoRA enabled
        (``model.lora(rank, alpha)``).

        Args:
            epochs: Number of training epochs.
            batchsize: Mini-batch size over the **sample** axis — the one ``n * domain`` builds
                (``None`` for full-batch). A single un-stacked domain has one sample, so
                ``batchsize`` has nothing to draw from there; use *points* instead. Asking for
                more than the number of stacked samples raises rather than sampling with
                replacement.
            points: Mini-batch size over the **collocation-point** axis (``None`` for all points).
                This is the one to use for a dataset attached with :meth:`jno.domain.from_array`,
                where every training example is a point rather than a stacked domain::

                    crux.solve(epochs=4000, points=1024)      # 1024 of the N data points per step

                Orthogonal to *batchsize*, so the two compose (``batchsize=8, points=1024``).
                Tags holding fewer than *points* points are used whole, and any two tags with the
                **same** point count are sliced identically, so an input field and its target stay
                aligned. ``jno.noise.*`` follows the sub-sampled count automatically.

                Raises when any constraint needs the full point set — a finite-difference
                derivative (whose stencil reads a node's neighbours) or a FEM assembly (which
                integrates over cells). Use ``scheme='automatic_differentiation'`` in that case.
            checkpoint_gradients: If ``True``, wrap each constraint's
                forward pass in ``jax.checkpoint`` (gradient
                checkpointing / activation rematerialisation).  Trades
                ~30 % extra compute for significantly lower activation
                memory.  Default ``False``.
            offload_data: If ``True``, keep the full training dataset in
                host (CPU) memory and stream only the current mini-batch
                to the device each step.  Requires a mini-batch on either
                axis (``batchsize`` below the number of samples, or
                *points*).  Default ``False``.
            inner_steps: Number of gradient steps to fuse into a single
                ``jax.lax.fori_loop`` call, amortising Python dispatch
                overhead.  Must evenly divide *epochs*.  Default ``1``.
            accumulation_steps: Number of micro-batches whose gradients
                are averaged before a single optimizer update.  The
                effective batch size becomes
                ``batchsize * accumulation_steps`` while peak activation
                memory stays proportional to *batchsize*.  Requires a
                mini-batch on either axis (``batchsize`` below the number
                of samples, or *points*).  Default ``1``.
            min_consecutive: Minimum number of consecutive time steps
                fed to each constraint evaluation. ``None`` means use all
                available time steps. Default ``1``.
            profile: If ``True``, capture a JAX profiler trace for a
                short window of steady-state training steps.  The trace
                is written to ``<logger.path>/traces``.  Default
                ``False``.
            callbacks: Optional list of :class:`~jno.utils.callbacks.Callback`
                instances.  ``on_epoch_end`` is called after every outer
                step; ``on_training_end`` is called once after the loop
                finishes.
            substeps: Optional list of substep specs for alternating
                optimisation.  Each entry is either a plain list of constraint
                indices ``[i, j, ...]`` (1 gradient step) or a tuple
                ``([i, j, ...], n)`` (``n`` gradient steps sharing the same
                optimizer state).  Each substep runs sequentially per outer
                epoch and has its own independent optimizer states, so Adam
                momentum accumulates only for actively trained models.
            log: How often the training line is printed: ``None``/``True``
                every tenth of the run (a thousandth above 100k epochs),
                ``N`` every N epochs (and the last), ``False`` never.  A solve
                inside the loss reports its own steps only if it has
                ``log=`` itself (``fem.solve(log=True)``); its lines come
                before the training line of the same epoch.

                Example — HyCo alternating::

                    crux = jno.core(
                        [L_pde, beta * L_int_phy, alpha * L_data, beta * L_int_syn],
                    )
                    crux.solve(1_500, substeps=[[0, 1], [2, 3]])
                    # 1500 outer epochs × 2 substeps = 3000 effective gradient steps
            coupling: for a core of problems on their own meshes with the interface conditions between
                them, how they are coupled (:func:`jno.solve.coupling`; its defaults when ``None``). The
                call then returns each problem's solution instead of training, or, when a coupled problem
                has a trainable parameter, the solutions as trace nodes for a ``jno.core`` loss.

        A domain with a ``rebuild(when=...)`` is watched: after every epoch its condition is read at
        the current parameters, and once it holds the domain and the solvers built on it are rebuilt at
        the current design and training continues (see :meth:`jno.domain.rebuild`). Callbacks then see
        one ``on_solve_begin`` / ``on_training_end`` per stretch of training between rebuilds.

        Returns:
            statistics: Training history with ``.plot()`` convenience.
        """
        self._resolve_starts()  # every `expr.start` of the entries: their values now, before the first step
        watched = self._rebuild_watch()
        if watched and not self.__dict__.get("_in_rebuild_segment", False):
            return self._solve_rebuilding(
                watched,
                epochs,
                dict(
                    batchsize=batchsize,
                    checkpoint_gradients=checkpoint_gradients,
                    offload_data=offload_data,
                    inner_steps=inner_steps,
                    accumulation_steps=accumulation_steps,
                    min_consecutive=min_consecutive,
                    profile=profile,
                    substeps=substeps,
                ),
                callbacks,
            )
        # Partitioned coupling of problems on their own meshes: iterate their solves until the interface
        # conditions hold (jno/_coupling). `coupling=jno.solve.coupling(...)` says how.
        if getattr(self, "_coupled", None) is not None:
            from ._coupling.driver import Coupled, CouplingSpec

            self.coupled = Coupled(*self._coupled, coupling if coupling is not None else CouplingSpec())
            if self.coupled.trainable_nodes():  # trace nodes: a jno.core loss on them trains through the coupling
                return self.coupled.nodes()
            return self.coupled.solve()
        if coupling is not None:
            raise ValueError(
                "jno.core([...]).solve(coupling=...) couples problems on their own meshes; this core holds none. "
                "List the problems and their interface conditions: jno.core([gas, wall, Tg - Ts, ...])."
            )
        # Domain-decomposition coupling: the constraints are subdomain solve problems, not losses —
        # couple them by the inferred method (line Dirichlet-Neumann or overlapping Schwarz), no PINN
        # training. `epochs` maps to the coupling iteration cap (line DN needs a few hundred).
        if getattr(self, "_dd_subdomains", None) is not None:
            from .dd import couple

            return couple(
                [(s, s.region_geometry) for s in self._dd_subdomains],
                interface_conditions=getattr(self, "_dd_interfaces", None),
            ).solve(tol=1e-7, max_iter=int(epochs) if epochs and epochs != 1000 else 400)

        from contextlib import nullcontext

        from jax._src import profiler as _jax_profiler

        _epochs_run = epochs  # lowered where a callback stops the loop early
        _compile_mark = None  # the compile seconds when a reused step was found (`RECOMPILE_REPORT_SECONDS`)

        if not self.constraints:
            raise ValueError(
                "solve() requires at least one constraint. "
                "Pass a non-empty list to jno.core([...]) — typically a "
                "PDE residual .mse, a boundary-condition loss, or a data-fitting term."
            )

        _profiling = _jax_profiler._profile_state.profile_session is not None
        _trace = jax.profiler.TraceAnnotation if _profiling else lambda name, **_: nullcontext()

        batchsize = batchsize if batchsize is not None else self.domain.total_samples

        # Point-axis mini-batching. Stashed on self rather than threaded through every
        # _make_loss_fn call site (bayesian / VI / substeps all build their own loss); it is read
        # once at loss-build time, so it stays a Python static exactly like `batchsize`.
        if points is not None and int(points) < 1:
            raise ValueError(f"points must be >= 1, got {points}.")
        self._points = int(points) if points is not None else None

        # Validate accumulation_steps
        if accumulation_steps < 1:
            raise ValueError(f"accumulation_steps must be >= 1, got {accumulation_steps}")
        # "Full batch" now means neither axis is sub-sampled: `points` splits the collocation points
        # even when there is a single stacked sample, and accumulation is meaningful in that case.
        if accumulation_steps > 1 and batchsize >= self.domain.total_samples and self._points is None:
            self.log.warning(
                "accumulation_steps > 1 has no effect with full-batch training; falling back to accumulation_steps=1"
            )
            accumulation_steps = 1

        # Guard: IntegralTime / TemporalDerivative require min_consecutive >= 2
        def _has_node_type(node, target_type):
            if isinstance(node, target_type):
                return True
            for attr in ("target", "left", "right", "expr"):
                child = getattr(node, attr, None)
                if isinstance(child, Placeholder) and _has_node_type(child, target_type):
                    return True
            for attr in ("args", "variables"):
                for child in getattr(node, attr, []):
                    if isinstance(child, Placeholder) and _has_node_type(child, target_type):
                        return True
            return False

        if min_consecutive is not None and min_consecutive < 2:
            from .trace import TemporalDerivative as _TD  # noqa: PLC0415

            for expr in getattr(self, "_constraint_exprs", []):
                if _has_node_type(expr, IntegralTime):
                    raise ValueError(
                        f"IntegralTime (.integrate(t)) requires min_consecutive >= 2 "
                        f"(trapezoidal integration over a single time step is identically zero). "
                        f"Got min_consecutive={min_consecutive} (the default is 1). "
                        f"Pass min_consecutive=None to use all T time steps, "
                        f"or min_consecutive=2 for the minimum valid windowed integration."
                    )
                if _has_node_type(expr, _TD):
                    raise ValueError(
                        f"TemporalDerivative (.field.bind(t=...).t) requires min_consecutive >= 2 "
                        f"(needs at least two consecutive time steps for a finite difference). "
                        f"Got min_consecutive={min_consecutive}. "
                        f"Pass min_consecutive=None to use all T time steps, or "
                        f"min_consecutive=3 for central differences at interior steps."
                    )

        if (
            min_consecutive == 1
            and getattr(self.domain, "_is_time_dependent", False)
            and not getattr(self, "_min_consec_nudged", False)
        ):
            self.log.info(
                "Time-dependent domain with min_consecutive=1: each step sees a single "
                "time slice. Pass min_consecutive=None (all T) or >=2 for true "
                "spatiotemporal training."
            )
            self._min_consec_nudged = True

        # Validate substeps
        _use_substeps = substeps is not None
        if _use_substeps:
            if accumulation_steps > 1:
                raise ValueError("substeps is not compatible with accumulation_steps > 1.")
            if inner_steps > 1:
                raise ValueError(
                    "substeps is not compatible with inner_steps > 1. Use the n_steps tuple form instead: ([i, j], n)."
                )
            _parsed_substeps = [_parse_substep_spec(s) for s in substeps]
            for si, (indices, _) in enumerate(_parsed_substeps):
                for idx in indices:
                    if idx < 0 or idx >= self.n_constraints:
                        raise ValueError(
                            f"substeps[{si}] references constraint index {idx}, "
                            f"but there are only {self.n_constraints} constraints (indices 0–{self.n_constraints - 1})."
                        )

        # ── Residual-optimizer auto-expansion (engd, lm, dngd, nystrom_ngd, dsgnar) ──
        # Detect ResidualOptimizer sentinels before the _has_before_update_hooks
        # check below so the injected callback is visible to that guard.
        # We do NOT mutate fm._opt_fn — _engd_opt_overrides is threaded to the
        # optimizer-build loop so re-calls to solve() stay idempotent.
        from .optimizers._sentinel import ResidualOptimizer as _ResidualOptimizer

        _engd_opt_overrides: Dict[int, Any] = {}
        for _lid, _fm in self._collect_flax_modules().items():
            if isinstance(_fm._opt_fn, _ResidualOptimizer):
                _sentinel = _fm._opt_fn
                _gts = _sentinel._gram_terms
                if _gts is None:
                    _gts = _auto_gram_terms(self.constraints, _fm)
                if not _gts:
                    raise ValueError(
                        f"{_sentinel._who}: could not auto-detect gram_terms for "
                        f"model (layer_id={_lid}). Pass gram_terms= explicitly to "
                        f"{_sentinel._factory_name}(), or ensure the model appears in at least one loss "
                        "expression passed to jno.core(...)."
                    )
                _cb = _sentinel.build_callback(_gts)
                if callbacks is None:
                    callbacks = [_cb]
                else:
                    callbacks = [_cb] + list(callbacks)
                import optax as _optax_engd

                _engd_opt_overrides[_lid] = _optax_engd.sgd(1.0)

        # ── MMA optimizer auto-expansion ─────────────────────────────────────
        # Same sentinel trick as ENGD, with one difference: MMA solves a SINGLE subproblem over
        # every design variable at once, because they are coupled through the shared constraints.
        # So all the marked models get one callback between them, not one each.
        from .optimizers import MMACallback as _MMACallback
        from .optimizers import MMAOptimizer as _MMAOptimizer

        _prev_mma = getattr(self, "_mma_cb", None)  # its history carries on (`MMACallback.continue_from`)
        self._mma_cb = None
        _mma_blocks = [
            (_lid, _fm._opt_fn)
            for _lid, _fm in sorted(self._collect_flax_modules().items())
            if isinstance(_fm._opt_fn, _MMAOptimizer) and not getattr(_fm, "_frozen", False)
        ]  # a frozen block is no design variable of this solve; its history waits for the solve that trains it
        _plain_ineq = [i for i in getattr(self, "_inequality_idx", []) if i not in getattr(self, "_auglag_idx", [])]
        if _mma_blocks and getattr(self, "_auglag_idx", None):
            raise ValueError(
                "jno.core: an .auglag() constraint cannot be combined with jno.optimizers.mma/gcmma. "
                "MMA handles every jno.le/jno.ge row in its own dual, so the row would be enforced "
                "twice. Drop .auglag() and let MMA take it, or optimise with a non-MMA optimiser."
            )
        if _mma_blocks:
            if not getattr(self, "_inequality_idx", None):
                raise ValueError(
                    "jno.optimizers.mma: no inequality constraints were declared, so MMA has "
                    "nothing to enforce and reduces to an expensive gradient step. Wrap the "
                    "constrained quantities with jno.le(...) / jno.ge(...) in the jno.core list."
                )
            import optax as _optax_mma

            _cb_mma = _MMACallback(_mma_blocks, list(self._inequality_idx))
            # A second solve() continues the first, as the optax states do: MMA's asymptotes and iterates carry over
            # instead of restarting at every call
            _cb_mma.continue_from(_prev_mma)
            self._mma_cb = _cb_mma
            callbacks = [_cb_mma] + list(callbacks or [])
            for _lid, _ in _mma_blocks:
                _engd_opt_overrides[_lid] = _optax_mma.sgd(1.0)
        elif _plain_ineq:
            raise ValueError(
                "jno.core: jno.le/jno.ge constraints were declared but no constrained optimiser "
                "is attached, so they would be evaluated and then ignored. Attach one — e.g. "
                "`param.optimizer(jno.optimizers.mma(move=0.2, lower=..., upper=...))` — or enforce "
                "the constraint with any optimiser through `jno.le(g, b).auglag()`."
            )

        # Guard: on_before_update hook callbacks (e.g. ENGDCallback).
        from .utils.adaptive.callbacks import Callback as _Callback

        _has_before_update_hooks = bool(callbacks) and any(
            type(cb).on_before_update is not _Callback.on_before_update for cb in callbacks
        )
        if _has_before_update_hooks and inner_steps > 1:
            raise ValueError(
                "on_before_update callbacks (e.g. ENGDCallback) are not "
                "compatible with inner_steps > 1: the hook cannot fire inside "
                "the XLA fori_loop. Use inner_steps=1 (the default)."
            )

        # Adaptive resampling metadata
        strategies = getattr(self.domain, "_resampling_strategies", {})
        has_resampling = bool(strategies)
        if has_resampling and inner_steps > 1:
            self.log.warning("Adaptive resampling with inner_steps > 1 is applied at outer-step boundaries only.")

        tag_to_constraint_indices: Dict[str, List[int]] = {}
        # Map each constraint to *every* tag it touches so that resampling
        # strategies always find matching constraints, even when adaptive
        # weights or multi-variable expressions make get_primary_tag fragile.
        resample_exprs = getattr(self, "_resample_exprs", getattr(self, "_constraint_exprs", []))
        for i, expr in enumerate(resample_exprs):
            for tag in collect_tags(expr):
                tag_to_constraint_indices.setdefault(tag, []).append(i)

        def _infer_total_samples(ctx: Dict[str, np.ndarray]) -> int:
            candidates = [
                v.shape[0] for k, v in ctx.items() if k != "__time__" and hasattr(v, "shape") and len(v.shape) >= 1
            ]
            if candidates:
                return int(max(candidates))
            fallback = [v.shape[0] for v in ctx.values() if hasattr(v, "shape") and len(v.shape) >= 1]
            return int(max(fallback)) if fallback else batchsize

        def _collapse_residual_for_tag(residual: jax.Array, n_points: int, n_batch: int) -> Optional[jax.Array]:
            """Reduce residual to shape (B, N) for strategy scoring."""
            arr = jnp.abs(jnp.asarray(residual))

            if arr.ndim == 0:
                return None

            # No explicit batch axis.
            if arr.ndim == 1:
                if arr.shape[0] != n_points:
                    return None
                return jnp.broadcast_to(arr[None, :], (n_batch, n_points))

            has_batch_axis = arr.shape[0] == n_batch
            search_start = 1 if has_batch_axis else 0
            candidate_axes = [ax for ax in range(search_start, arr.ndim) if arr.shape[ax] == n_points]
            if not candidate_axes:
                return None

            # Prefer trailing point axis first (common layouts: B,T,N or B,T,N,C).
            point_axis = candidate_axes[-1]

            if has_batch_axis:
                reduce_axes = tuple(ax for ax in range(arr.ndim) if ax not in (0, point_axis))
                collapsed = jnp.mean(arr, axis=reduce_axes) if reduce_axes else arr
                if point_axis != 1:
                    collapsed = jnp.moveaxis(collapsed, -1, 1)
                return collapsed

            reduce_axes = tuple(ax for ax in range(arr.ndim) if ax != point_axis)
            collapsed = jnp.mean(arr, axis=reduce_axes) if reduce_axes else arr
            return jnp.broadcast_to(collapsed[None, :], (n_batch, n_points))

        def _rebuild_runtime_contexts(
            full_ctx: Dict[str, jax.Array],
            offload_enabled: bool,
            n_devices_local: int,
            total_samples_local: int,
        ):
            """Rebuild per-step runtime context after host-side mutations."""
            if offload_enabled:
                host_ctx = {k: np.asarray(v) for k, v in full_ctx.items()}
                total_samples_local = _infer_total_samples(host_ctx)
                return host_ctx, None, total_samples_local

            replicated_ctx = DomainData(
                context=self._replicate_for_devices(full_ctx, n_devices_local),
                dimension=self.domain_data.dimension,
            )
            sharded_ctx = DomainData(
                context=self._shard_data(replicated_ctx.context),
                dimension=replicated_ctx.dimension,
            )
            return None, sharded_ctx.context, total_samples_local

        # ── 0. Validate offload_data ──
        # `points` counts as sub-sampling here too: with it set, only a slice of each step's points is
        # needed on device, which is exactly the case offloading exists for.
        if (
            offload_data
            and getattr(self, "_points", None) is None
            and (batchsize is None or batchsize >= self.domain.total_samples)
        ):
            # A lazy source is the exception: streaming it is not a throughput choice but the only
            # way to read it at all, so keep offloading on even at full batch.
            if any(_is_lazy_source(v) for v in self.domain_data.context.values()):
                batchsize = batchsize or self.domain.total_samples
            else:
                self.log.warning(
                    "offload_data requires batchsize < total_samples (or points= set); ignoring offload_data for this run."
                )
                offload_data = False

        self.log.info("Paramax auto-unwrap enabled: wrappers are unwrapped before each forward evaluation")

        # ── 1. Collect Model metadata ──
        flax_mods = self._collect_flax_modules()  # {layer_id: Model}

        # Validate: every non-frozen model must have either an optimizer or
        # a Bayesian sampler attached.  A frozen model that has LoRA active
        # is also "effectively trainable" (LoRA overrides freeze) and
        # therefore needs one of the two.
        for lid, fm in flax_mods.items():
            needs_update = (not fm._frozen) or (fm._lora_config is not None)
            has_global_backend = (
                fm._opt_fn is not None or fm._bayesian_cfg is not None or getattr(fm, "_vi_cfg", None) is not None
            )
            # Phase 11: a masked .bayesian() / .vi() / .optimizer() call
            # registers a group entry without setting a global backend.
            # Treat that as a valid backend for the model.
            has_group_backend = any(
                g.get("opt_fn") is not None or g.get("backend") in ("bayesian", "vi") for g in fm._param_groups
            )
            has_backend = has_global_backend or has_group_backend
            if needs_update and not has_backend:
                raise ValueError(
                    f"Model '{fm.name or type(fm.module).__name__}' (layer {lid}) "
                    f"has no optimizer. Attach one with model.optimizer(...), "
                    f"sample its posterior with model.bayesian(...), fit a "
                    f"variational approximation with model.vi(...), or freeze "
                    f"the model with model.freeze().\n"
                    f"Example setup:\n"
                    f"    import jno, optax\n"
                    f"    model = jno.nn.wrap(my_eqx_module)\n"
                    f"    model.optimizer(optax.adam(1e-3))"
                )

        # ── 2. Apply LoRA transforms ──
        models = dict(self.models)
        lora_param_counts: Dict[int, Any] = {}  # Track LoRA params per model for logging
        for lid, fm in flax_mods.items():
            if fm._lora_config is not None:
                self.rng, key = jax.random.split(self.rng)
                n_params_before = sum(param.size for param in jax.tree_util.tree_leaves(models[lid]) if eqx.is_array(param))

                models[lid] = _apply_lora(
                    models[lid],
                    key=key,
                    specs=fm._lora_config,
                    param_mask=getattr(fm, "_lora_param_mask", None),
                )

                model_after = models[lid]
                n_params_after = sum(param.size for param in jax.tree_util.tree_leaves(model_after) if eqx.is_array(param))
                n_lora_params = n_params_after - n_params_before
                lora_param_counts[lid] = n_lora_params

                is_lora = lambda x: isinstance(x, _LoRAWrapper)
                lora_leaves = [
                    leaf
                    for leaf in jax.tree_util.tree_leaves(model_after, is_leaf=is_lora)
                    if isinstance(leaf, _LoRAWrapper)
                ]
                n_lora_layers = len(lora_leaves)

                # Group by (wrapper type, rank, alpha) for reporting
                rank_groups: Dict[tuple, int] = {}
                for ll in lora_leaves:
                    rk = (type(ll).__name__, ll.rank, ll.alpha)
                    rank_groups[rk] = rank_groups.get(rk, 0) + 1

                if len(rank_groups) == 1:
                    (cls_name, r, a), cnt = next(iter(rank_groups.items()))
                    self.log.info(
                        f"LoRA applied to model {lid} ({cls_name}, rank={r}, alpha={a}): "
                        f"{cnt} adapter layers, "
                        f"Params: {n_params_before:,}→{n_params_after:,}"
                    )
                else:
                    parts = [f"{cls_name}(r={r}/a={a})×{cnt}" for (cls_name, r, a), cnt in sorted(rank_groups.items())]
                    self.log.info(
                        f"LoRA applied to model {lid}: {n_lora_layers} layers "
                        f"[{', '.join(parts)}], "
                        f"Params: {n_params_before:,}→{n_params_after:,}"
                    )

                if n_lora_layers == 0:
                    self.log.warning(f"LoRA: No layers were adapted for model {lid}! LoRA has NO EFFECT on this model.")

        # ── 3. Build trainable filter ──
        filter_spec = _trainable_filter(models, flax_mods)

        # ── 4. Three-way partition ──
        trainable, rest = eqx.partition(models, filter_spec)
        frozen_arrays, static = eqx.partition(rest, eqx.is_array)

        # Stash for restore_checkpoint()
        self._last_frozen_arrays = frozen_arrays
        self._last_static = static

        # ── 4b. Log parameter counts ──
        def _count_params(pytree):
            """Count total parameters in a pytree."""
            return sum(param.size for param in jax.tree_util.tree_leaves(pytree) if eqx.is_array(param))

        n_trainable_params = _count_params(trainable)
        n_frozen_params = _count_params(frozen_arrays)
        n_total_params = n_trainable_params + n_frozen_params
        n_lora_params_total = sum(lora_param_counts.values())

        self.log.info("Parameter summary:")
        self.log.info(f"    Trainable parameters:  {n_trainable_params:>12,}")
        self.log.info(f"    Frozen parameters:     {n_frozen_params:>12,}")
        self.log.info(f"    Total parameters:      {n_total_params:>12,}")
        if n_lora_params_total > 0:
            self.log.info(f"    LoRA parameters:       {n_lora_params_total:>12,} (included in trainable)")
            self.log.info(f"    LoRA % of total:       {100.0 * n_lora_params_total / n_total_params:>11.2f}%")

        # ── Per-model policy report ──
        for mname, policy, m_train, m_frozen, m_lora in _parameter_counts(
            models, filter_spec, flax_mods, lora_param_counts
        ):
            self.log.info(f"    [{mname}] policy={policy}  train={m_train:,}  frozen={m_frozen:,}  lora={m_lora:,}")

        # Shard trainable params
        trainable = self._shard_params(trainable)

        # ── 5. Build per-model optimizers and Bayesian kernels ──
        per_model_opts: Dict[str, optax.GradientTransformation] = {}  # {str(lid): optax chain}
        lr_schedules: Dict[str, Any] = {}  # {str(lid): LearningRateSchedule} — global only
        group_lr_schedules: Dict[str, Any] = {}  # {str(lid): [sched_per_masked_group]} — when groups present
        bayesian_handles: Dict[str, Any] = {}  # {str(lid): _KernelHandle} for .bayesian() models
        zeros = jnp.zeros(self.n_constraints)

        _has_bayesian = any(fm._bayesian_cfg is not None for fm in flax_mods.values())
        if accumulation_steps > 1 and _has_bayesian:
            raise ValueError(
                "Combining accumulation_steps>1 with .bayesian() is not supported in this release. "
                "Bayesian models are dispatched through the blackjax kernel; the optax-style "
                "gradient accumulation does not apply to them."
            )

        def _normalize_lr_sched(lr_sched):
            """Coerce supported LR shapes into a ``(t, losses) → scalar`` callable.

            Accepts:
            * jNO ``LearningRateSchedule`` (returned unchanged).
            * Scalars (wrapped as a constant schedule).
            * Optax-style ``(count,) → scalar`` schedules (e.g.
              ``optax.schedules.cosine_decay_schedule(...)``) — wrapped so the
              ``losses`` argument is ignored.

            The train loop calls ``schedule(epoch, individual_losses)``; this
            adapter ensures optax schedules play nicely without a separate code
            path.
            """
            if lr_sched is None or isinstance(lr_sched, LearningRateSchedule):
                return lr_sched
            if isinstance(lr_sched, (int, float)):
                return LearningRateSchedule(float(lr_sched))
            if callable(lr_sched):
                try:
                    lr_sched(0, zeros)
                    return lr_sched  # already a (t, losses) → scalar
                except TypeError:
                    pass
                _raw = lr_sched
                return LearningRateSchedule(lambda t, _losses, _f=_raw: _f(t))
            return lr_sched

        def _build_opt_chain(opt_fn, lr_sched):
            """Wrap the user optimizer with ``optax.inject_hyperparams`` so the
            learning rate lives in the optimizer state as
            ``state.hyperparams["learning_rate"]``.

            Two input shapes are accepted:

            * **Factory** (e.g. ``optax.adam``) — the factory is wrapped
              directly, so the schedule's value is the actual ``learning_rate``
              argument adam sees on every step. ``optax.inject_hyperparams``
              rebuilds the inner optimizer per step (cheap) while persisting
              moment estimates through ``inner_state``.

            * **Pre-built transform** (e.g. ``optax.adam(schedule)``) — the
              transform is used as-is and ``optax.scale(learning_rate)`` is
              chained on top, all under ``inject_hyperparams``. jNO's
              ``learning_rate`` (set via :meth:`Model.scale`) then multiplies
              whatever the user's embedded schedule produces. Useful when callers
              want their own optax schedule but still want jNO to log/adapt a
              global scale.

            See https://github.com/google-deepmind/optax/issues/206 for the
            canonical reasoning behind this pattern.
            """
            if opt_fn is None:
                raise ValueError("Optimizer function cannot be None for trainable models.")

            if lr_sched is None:
                lr_sched = LearningRateSchedule(1e-3)

            initial_lr = float(lr_sched(0, zeros)) if callable(lr_sched) else float(lr_sched)

            # Probe the factory once with a concrete LR to decide between the
            # factory and pre-built-transform branches. A bare ``optax.adam``
            # accepts a positional ``learning_rate``; a fully-bound
            # ``partial(optax.adam, learning_rate=schedule)`` does not (the
            # probe raises ``TypeError``), so we fall through to chain+scale.
            base_transform = None
            if callable(opt_fn) and not isinstance(opt_fn, optax.GradientTransformation):
                try:
                    opt_fn(1.0)
                    is_lr_factory = True
                except TypeError:
                    is_lr_factory = False
                    try:
                        base_transform = opt_fn()
                    except TypeError as exc:
                        raise TypeError(
                            f"Could not instantiate optimizer factory {opt_fn!r}: it neither "
                            "accepts a learning_rate argument nor builds without one."
                        ) from exc
            else:
                is_lr_factory = False
                base_transform = opt_fn

            # Make every optax optimizer compose with jax_enable_x64. optax initialises moment/LR
            # state at float32 by default, which mismatches float64 params under x64 and breaks the
            # state init (make_array_from_callback float32-vs-float64). Since jNO wraps *every*
            # optimizer here, fix it once generically: build the state at float32 (consistent, no
            # init-time clash), then cast its float leaves to the param precision. A no-op under
            # float32, so the default path is unchanged.
            param_dtype = jnp.asarray(0.0).dtype  # JAX default float: float64 under x64, else float32

            if is_lr_factory:

                def _factory(learning_rate):
                    return opt_fn(learning_rate)
            else:
                if not isinstance(base_transform, optax.GradientTransformation):
                    raise TypeError(f"Unsupported optimizer type: {type(base_transform)}")

                def _factory(learning_rate):
                    return optax.chain(base_transform, optax.scale(learning_rate))

            built = optax.inject_hyperparams(_factory, hyperparam_dtype=param_dtype)(learning_rate=initial_lr)

            def _init(params):
                state = built.init(optax.tree_utils.tree_cast(params, jnp.float32))
                # Cast only floating leaves to the param dtype; integer book-keeping
                # fields (e.g. L-BFGS's `count`, used as a scatter index) must stay
                # integer or `x.at[count].set(...)` fails on a float32 indexer.
                return jax.tree.map(
                    lambda t: t.astype(param_dtype) if jnp.issubdtype(t.dtype, jnp.floating) else t,
                    state,
                )

            return optax.GradientTransformation(_init, built.update)

        for lid, fm in flax_mods.items():
            # Skip only if truly frozen with no LoRA override.
            if fm._frozen and fm._lora_config is None:
                continue
            k = str(lid)

            # Split parameter groups by backend tag (Phase 11).  Existing
            # `.mask().optimizer()` entries default to backend="optax" so
            # this is backwards-compatible.
            _non_optax_groups = [g for g in fm._param_groups if g.get("backend") in ("bayesian", "vi")]
            _optax_groups = [g for g in fm._param_groups if g.get("backend", "optax") == "optax"]

            # Bayesian models: route through bayesian_handles only — they
            # are NOT added to per_model_opts.  The step dispatcher checks
            # both dicts; opt_states carries either an optax state (for
            # optax models) or a kernel state (for Bayesian models).
            if fm._bayesian_cfg is not None:
                if fm._param_groups:
                    raise ValueError(
                        f"Model (layer {lid}): cannot combine global .bayesian() with .mask() "
                        "groups.  Either drop the global .bayesian() and use one or more "
                        ".mask(M).bayesian() calls, or drop the masks."
                    )
                handle = jno_bayesian.build_kernel_handle(fm._bayesian_cfg)
                # Composite key: single group → group_idx=0.
                bayesian_handles[_bay_key(lid, 0)] = handle
                _diag_names = [f for f, _ in handle.diagnostic_fields]
                _diag_str = ", ".join(_diag_names) if _diag_names else "none (kernel API has no info object)"
                self.log.info(
                    f"Model {lid}: Bayesian sampling via "
                    f"{getattr(handle.factory, '__name__', handle.factory)!r} "
                    f"(kind={handle.kind}, warmup={handle.warmup}, keep={handle.keep}, thin={handle.thin}, "
                    f"diagnostics={_diag_str})"
                )
                continue

            # VI models: route through the same ``bayesian_handles`` dict
            # (the per-step dispatch in ``make_step_fn`` / ``make_mcmc_scan_fn``
            # branches on ``handle.kind == 'vi'`` internally).  VI handles
            # are excluded from the buffer-collection block and instead
            # produce ``posterior_samples`` via a post-loop draw from the
            # fitted variational distribution.
            if getattr(fm, "_vi_cfg", None) is not None:
                if fm._param_groups:
                    raise ValueError(
                        f"Model (layer {lid}): cannot combine global .vi() with .mask() "
                        "groups.  Use .mask(M).vi(...) instead."
                    )
                handle = jno_bayesian.build_vi_handle(fm._vi_cfg)
                bayesian_handles[_bay_key(lid, 0)] = handle
                self.log.info(
                    f"Model {lid}: variational inference via "
                    f"{getattr(handle.factory, '__name__', handle.factory)!r} "
                    f"(kind=vi, num_samples={handle.vi_num_samples}, "
                    f"posterior_draws={handle.vi_posterior_draws})"
                )
                continue

            # Phase 16: multiple non-optax groups on the same model.  Each
            # group becomes its own composite-keyed handle in
            # ``bayesian_handles`` (``"<lid>.<group_idx>"``).  Pattern B
            # (optax + Bayesian/VI on the same model) coexists via the
            # bare optax key ``"<lid>"`` in ``per_model_opts``.  Pattern D
            # (multiple disjoint Bayesian groups) and Pattern E (mixed
            # VI + MCMC on disjoint masks) both fall out of this scheme.
            if _non_optax_groups:
                # Pattern E strict matching: when a layer mixes VI and
                # MCMC handles on disjoint masks, the MCMC ``keep`` and
                # the VI ``posterior_draws`` must match — they share the
                # layer's per-sample chain index after combination.
                _ng_kinds = []
                _ng_lens = []
                for _g_check in _non_optax_groups:
                    if _g_check["backend"] == "vi":
                        _vh_tmp = jno_bayesian.build_vi_handle(_g_check["vi_cfg"])
                        _ng_kinds.append("vi")
                        _ng_lens.append(("vi", _vh_tmp.vi_posterior_draws))
                    else:
                        _kh_tmp = jno_bayesian.build_kernel_handle(_g_check["bayesian_cfg"])
                        _ng_kinds.append("bayesian")
                        _ng_lens.append(("bayesian", _kh_tmp.keep))
                _has_vi = "vi" in _ng_kinds
                _has_bay = "bayesian" in _ng_kinds
                if _has_vi and _has_bay:
                    _unique_lens = {n for _, n in _ng_lens}
                    if len(_unique_lens) > 1:
                        raise ValueError(
                            f"Model (layer {lid}): Pattern E requires every group's chain "
                            f"length to match across the mixed VI / MCMC groups.  Got: "
                            f"{_ng_lens}.  Set ``keep`` on the MCMC group(s) equal to "
                            f"``posterior_draws`` on the VI group(s), or stick to one "
                            f"backend per layer."
                        )

                # Build one handle per group; key each on (lid, group_idx).
                for _gi, _g in enumerate(_non_optax_groups):
                    if _g["backend"] == "bayesian":
                        handle = jno_bayesian.build_kernel_handle(_g["bayesian_cfg"])
                    else:
                        handle = jno_bayesian.build_vi_handle(_g["vi_cfg"])
                    handle.param_mask = _g["mask"]
                    bayesian_handles[_bay_key(lid, _gi)] = handle
                self.log.info(
                    f"Model {lid}: {len(_non_optax_groups)} masked Bayesian/VI group(s) "
                    f"(Pattern D enabled = {len(_non_optax_groups) > 1}; mixed VI+MCMC = "
                    f"{_has_vi and _has_bay})"
                )

                # If no optax-tagged groups and no global optimiser, the
                # complement of all masks is implicitly frozen — done.
                if not _optax_groups and fm._opt_fn is None:
                    continue
                # Otherwise fall through to the optax block.  Pattern B:
                # the optax chain's default mask excludes EVERY masked
                # subset owned by a Bayesian/VI group.

            # Phase 15 (Pattern B): the per-group optax chain also triggers
            # when only ``_non_optax_groups`` are present together with a
            # global ``fm._opt_fn`` — the default optax transform covers
            # the *unmasked complement* of the Bayesian group.
            _pattern_b = bool(_non_optax_groups) and fm._opt_fn is not None
            if (_optax_groups or _pattern_b) and fm._lora_config is None:
                # ── Per-group optimizer via chained optax.masked transforms ──
                # Build one masked transform per group, plus a "default" for
                # any trainable params not covered by an explicit group.
                global_opt_fn = fm._opt_fn
                global_lr = _normalize_lr_sched(fm._lr if fm._lr is not None else LearningRateSchedule(1e-3))

                if global_opt_fn is None:
                    raise ValueError(
                        f"Model (layer {lid}) has parameter groups but no global optimizer. "
                        f"Call  model.optimizer(optax.adam)  as a fallback for ungrouped params."
                    )

                masked_transforms = []
                group_scheds = []

                # Align each user-supplied group mask to the *trainable* tree,
                # where frozen/static leaves are represented as None.
                group_masks_norm = []
                for g in _optax_groups:
                    gmask_norm = jax.tree_util.tree_map(
                        lambda p, m: bool(m) if p is not None else False,
                        trainable[lid],
                        g["mask"],
                        is_leaf=lambda x: x is None,
                    )
                    group_masks_norm.append(gmask_norm)

                # Diagnostics over group masks: per-group coverage + overlap + uncovered
                array_flags = [x is not None for x in jax.tree_util.tree_leaves(trainable[lid])]
                group_leaf_masks = [
                    [bool(x) if isinstance(x, bool) else False for x in jax.tree_util.tree_leaves(gm)]
                    for gm in group_masks_norm
                ]

                group_counts = []
                for g, gmask in zip(_optax_groups, group_leaf_masks):
                    count = sum(1 for m, is_arr in zip(gmask, array_flags) if is_arr and m)
                    group_counts.append((g["target"], count))
                    if count == 0:
                        self.log.warning(f"Model {lid}: parameter group target={g['target']!r} matched 0 parameters.")

                overlap_count = 0
                uncovered_count = 0
                for leaf_i, is_arr in enumerate(array_flags):
                    if not is_arr:
                        continue
                    n_hit = sum(1 for gmask in group_leaf_masks if leaf_i < len(gmask) and gmask[leaf_i])
                    if n_hit > 1:
                        overlap_count += 1
                    if n_hit == 0:
                        uncovered_count += 1

                if overlap_count > 0:
                    self.log.warning(
                        f"Model {lid}: parameter groups overlap on {overlap_count} array leaves. "
                        "Update order will follow optax.chain mask order."
                    )

                self.log.info(
                    f"Model {lid}: parameter groups summary — groups={len(_optax_groups)}, "
                    f"overlap={overlap_count}, uncovered_by_groups={uncovered_count}"
                )
                self.log.quiet(f"Parameter Group Diagnostic Report for model {lid}")
                self.log.quiet(f"groups={len(_optax_groups)}, overlap={overlap_count}, uncovered={uncovered_count}")
                for tgt, cnt in group_counts:
                    self.log.quiet(f"  target={tgt!r}: matched_arrays={cnt}")

                for g, gmask_norm in zip(_optax_groups, group_masks_norm):
                    g_opt = g["opt_fn"] or global_opt_fn
                    g_lr = _normalize_lr_sched(g["lr"]) if g["lr"] is not None else global_lr
                    chain = _build_opt_chain(g_opt, g_lr)
                    masked_transforms.append(optax.masked(chain, gmask_norm))
                    group_scheds.append(g_lr)

                # Phase 15 (Pattern B): the masked Bayesian group's mask
                # is also "covered" — the default optax transform must
                # skip it so the body's optax update doesn't touch the
                # head-leaves owned by the Bayesian kernel.
                non_optax_masks_norm = [
                    jax.tree_util.tree_map(
                        lambda p, m: bool(m) if p is not None else False,
                        trainable[lid],
                        ng["mask"],
                        is_leaf=lambda x: x is None,
                    )
                    for ng in _non_optax_groups
                ]

                # "default" group: negate all group masks (optax + Bayesian)
                # to cover remaining params.
                def _default_mask(
                    params,
                    _opt_masks=group_masks_norm,
                    _bay_masks=non_optax_masks_norm,
                ):
                    """True for leaves in no explicit group (covers neither
                    an optax group nor the masked Bayesian subset)."""
                    combined = jax.tree_util.tree_map(lambda _: False, params)
                    for gmask in (*_opt_masks, *_bay_masks):
                        combined = jax.tree_util.tree_map(
                            lambda c, m: c or (m if isinstance(m, bool) else False),
                            combined,
                            gmask,
                            is_leaf=lambda x: x is None,
                        )
                    return jax.tree_util.tree_map(lambda c: not c, combined, is_leaf=lambda x: x is None)

                default_chain = _build_opt_chain(global_opt_fn, global_lr)
                masked_transforms.append(optax.masked(default_chain, _default_mask(trainable[lid])))
                group_scheds.append(global_lr)

                per_model_opts[k] = optax.chain(*masked_transforms)
                group_lr_schedules[k] = group_scheds
                self.log.info(
                    f"Model {lid}: {len(_optax_groups)} optax-group(s) + "
                    f"{len(_non_optax_groups)} Bayesian-group(s) + default — "
                    f"per-group optimizers (Pattern B = {_pattern_b})"
                )

                # Pattern B + K>1: warn loudly that the body's optax
                # update is computed against chain 0's head, not the
                # full K-chain ensemble.  All K chains do explore the
                # head's posterior — the simplification is that the
                # body only sees one of them at a time (SAEM-style).
                # This is correct for SAEM-style joint inference but
                # is NOT the same as running K independent
                # head+body solves.  Documented in
                # docs/ml/bayesian.md (Pattern B section); the
                # warning here makes the trade-off visible at
                # solve-start so users can decide whether it matches
                # their inference goal.
                if _pattern_b:
                    _multi_chain_groups = [
                        g
                        for g in _non_optax_groups
                        if g["backend"] == "bayesian" and int(g.get("bayesian_cfg", {}).get("num_chains", 1)) > 1
                    ]
                    if _multi_chain_groups:
                        _Ks = ", ".join(str(int(g["bayesian_cfg"]["num_chains"])) for g in _multi_chain_groups)
                        self.log.warning(
                            f"Model {lid}: Pattern B + num_chains>1 detected (K={_Ks}). "
                            f"The body's optax gradient is computed against the chain-0 "
                            f"head representative — the other K-1 chains explore the head's "
                            f"posterior but DO NOT influence the body update (SAEM-style "
                            f"simplification, mirroring Pattern D). This is correct for "
                            f"joint head+body posterior inference; it is NOT equivalent to "
                            f"K independent head+body solves. Pass num_chains=1 if you want "
                            f"the latter, or accept this trade-off."
                        )
            else:
                # ── Single global optimizer (original behaviour) ──
                # ENGDOptimizer sentinels are replaced by optax.sgd(1.0) here;
                # the corresponding ENGDCallback was injected earlier in solve().
                opt_fn = _engd_opt_overrides.get(lid, fm._opt_fn)
                lr_sched = _normalize_lr_sched(fm._lr if fm._lr is not None else LearningRateSchedule(1e-3))

                if opt_fn is None:
                    raise ValueError(
                        f"Model (layer {lid}) has no optimizer. "
                        f"Call model.optimizer(optax.adam(1e-3)) before solve(), "
                        f"or freeze the model with model.freeze()."
                    )

                # Magnitude–Direction Decoupling sentinel: build the real md_decouple transform and
                # force the outer LR-scale to 1.0. Its update is the nonlinear reassembly W_new−W,
                # which scale(lr≠1) would corrupt; the direction LR η_W lives in the base optimizer.
                # We read fm._opt_fn but never write it back, so re-solving stays idempotent.
                from .optimizers import MDOptimizer as _MDOptimizer

                if isinstance(opt_fn, _MDOptimizer):
                    opt_fn = opt_fn.build()
                    lr_sched = _normalize_lr_sched(LearningRateSchedule(1.0))

                from .optimizers import BoundedOptimizer as _BoundedOptimizer

                if isinstance(opt_fn, _BoundedOptimizer):
                    # The projection goes after the whole chain, the LR scale included.
                    per_model_opts[k] = opt_fn.project(_build_opt_chain(opt_fn.inner, lr_sched))
                else:
                    per_model_opts[k] = _build_opt_chain(opt_fn, lr_sched)
                lr_schedules[k] = lr_sched

        # Validate that all Bayesian models in this solve share the same
        # num_chains — the joint K-axis is shared across chains so mixing
        # K values would be ambiguous (Metropolis-within-Gibbs needs one K).
        if bayesian_handles:
            _k_set = {h.num_chains for h in bayesian_handles.values()}
            if len(_k_set) > 1:
                raise ValueError(
                    f"All .bayesian() models in one solve() must share the same num_chains; got {sorted(_k_set)}."
                )
            _num_chains_global = next(iter(_k_set))
        else:
            _num_chains_global = 1

        if _has_before_update_hooks and bayesian_handles:
            raise ValueError(
                "on_before_update callbacks (e.g. ENGDCallback) are not "
                "compatible with Bayesian models (.bayesian() / .vi())."
            )

        # Initialise optimizer / kernel states and place on mesh.  Each
        # key in ``per_model_opts`` (bare ``"<lid>"``) initialises its
        # own optax state; each key in ``bayesian_handles`` (composite
        # ``"<lid>.<group_idx>"``) initialises its own kernel state.
        # Pattern B / D / E layers therefore have multiple entries in
        # ``opt_states`` under different keys, all sharing ``trainable[lid]``.
        opt_states = {}
        for k in sorted({*per_model_opts.keys(), *bayesian_handles.keys()}):
            lid = _lid_of(k)
            if k in bayesian_handles:
                # Per-chain jitter is drawn from a key split off self.rng so
                # multi-chain runs get reproducible over-dispersion.
                self.rng, _bay_init_key = jax.random.split(self.rng)
                state = jno_bayesian.init_state(bayesian_handles[k], trainable[lid], _bay_init_key)
            else:
                state = per_model_opts[k].init(trainable[lid])
                # A second solve() CONTINUES the first. optax carries its own step count inside
                # this state, so re-initialising it silently restarts every optax SCHEDULE --
                # warmup, decay, join_schedules -- and a training loop that calls solve() in
                # chunks (to checkpoint, to diagnose, to move a curriculum on) never leaves the
                # first few steps of its schedule. Nothing warns; the run simply trains at the
                # wrong rate. jNO's own LearningRateSchedule is already immune, because it reads
                # the persistent ``self._total_epochs`` (see ``base_epoch``).
                #
                # Reuse is conditional on the freshly built state having the same tree, shapes and
                # dtypes, which is exactly the condition for it to be the same optimizer over the
                # same parameters; change either and the fresh state is used. To ask for a genuine
                # restart, build a new ``jno.core`` -- states live on the instance.
                _prev = (self._opt_states or {}).get(k)
                if _prev is not None and _optimizer_states_match(_prev, state):
                    state = _prev
            # Copy every array leaf so that aliased buffers (e.g. from
            # L-BFGS zero-initialised history arrays that share the same
            # underlying allocation) become distinct.  Without this,
            # donate_argnums will fail with "Attempt to donate the same
            # buffer twice".
            # Then place on the mesh with P() so shardings are canonical
            # and match what the step function will produce.
            opt_states[k] = jax.tree_util.tree_map(
                lambda x: (
                    jax.device_put(jnp.copy(x), NamedSharding(self.mesh, P()))
                    if isinstance(x, (jnp.ndarray, jax.Array))
                    else x
                ),
                state,
            )

        # ── 5b. Resume from checkpoint (optional) ──
        if self._resume_from is not None:
            try:
                import orbax.checkpoint as _ocp
            except ImportError as exc:
                raise ImportError(
                    "orbax-checkpoint is required for resume_from=. Install it with:  pip install orbax-checkpoint"
                ) from exc

            _ckpt_mgr = _ocp.CheckpointManager(
                os.path.abspath(self._resume_from),
                options=_ocp.CheckpointManagerOptions(read_only=True),
            )
            _ckpt_step = getattr(self, "_resume_step", None) or _ckpt_mgr.latest_step()
            if _ckpt_step is None:
                raise FileNotFoundError(f"No checkpoints found in {self._resume_from}")

            # Build the target tree matching the live partition/opt structure
            # so Orbax restores arrays into the correct Equinox pytree shape.
            _target_state = {
                "trainable": trainable,
                "opt_states": opt_states,
                "rng": self.rng,
            }
            _restored = _ckpt_mgr.restore(
                _ckpt_step,
                args=_ocp.args.Composite(
                    state=_ocp.args.StandardRestore(_target_state),
                    metadata=_ocp.args.JsonRestore(),
                ),
            )
            trainable = _restored.state["trainable"]
            opt_states = _restored.state["opt_states"]
            self.rng = _restored.state["rng"]

            _ckpt_meta = _restored.metadata
            if _ckpt_meta is not None and "epoch" in _ckpt_meta:
                self._total_epochs = int(_ckpt_meta["epoch"])
            self.log.info(f"Resumed from checkpoint {self._resume_from} at step {_ckpt_step}")
            _ckpt_mgr.close()
            self._resume_from = None  # only resume once

        # ── 6. Prepare data ──
        n_devices = len(self.devices)
        full_context = self.domain_data.context

        if offload_data:
            # full_context holds host arrays: numpy as given, anything else CPU-pinned (prepare_domain_data
            # never goes to the GPU). Convert to numpy so the host_context is plain numpy for per-batch streaming.
            # Lazy handles stay handles -- np.asarray would read the whole dataset, which is the
            # one thing attaching one is meant to avoid. `_host_batch` slices them per step.
            host_context = {k: (v if _is_lazy_source(v) else np.asarray(v)) for k, v in full_context.items()}
            total_samples = _infer_total_samples(host_context)
            effective_batchsize = None  # data is already pre-sliced
            self.log.info(
                f"Data offloading enabled: {total_samples} total samples, streaming batches of {batchsize} from host"
            )
        else:
            _lazy = [k for k, v in full_context.items() if _is_lazy_source(v)]
            if _lazy:
                raise ValueError(
                    f"Tag(s) {_lazy} were attached as lazy sources, but this run puts the whole dataset on "
                    "device, which would read them in full. Pass solve(..., offload_data=True, batchsize=...) "
                    "to stream them one batch at a time, or attach an eager array instead."
                )
            # Replicate / shard full dataset on device.
            # _shard_data uses jax.device_put with NamedSharding which moves
            # CPU-pinned arrays to the target accelerator.
            domain_data = DomainData(context=full_context, dimension=self.domain_data.dimension)
            domain_data = DomainData(
                context=self._replicate_for_devices(domain_data.context, n_devices),
                dimension=domain_data.dimension,
            )
            domain_data = DomainData(
                context=self._shard_data(domain_data.context),
                dimension=domain_data.dimension,
            )
            on_device_context = domain_data.context
            effective_batchsize = batchsize

        # ── 6a. Logdensity-aware initializers (pathfinder, future Laplace, …) ──
        # ``.initialize(jno.bayesian.<initializer>(...))`` stashes an
        # initializer on the model.  Here we run each one with the
        # loss-derived log-density, replace ``trainable[lid]`` with the
        # warm position, merge any kernel-tunable kwargs (e.g. an IMM
        # estimate) into ``handle.extra_kwargs``, and re-build the
        # kernel state at the new position.  Window adaptation (block
        # 6b below) then continues from the warm starting point.
        _init_candidates = [
            (k, h)
            for k, h in bayesian_handles.items()
            if getattr(flax_mods.get(_lid_of(k)), "_bayesian_initializer", None) is not None
        ]
        # VI + initializer: VI configures ``state.mu = position`` itself
        # at init_state time (block 6); a logdensity-aware warm-start
        # doesn't compose with that path.
        for _bk, _h in _init_candidates:
            if _h.kind == "vi":
                raise ValueError(
                    f"Model {_lid_of(_bk)}: .vi(...) is not compatible with "
                    f".initialize(jno.bayesian.<initializer>) — VI initialises its own "
                    f"variational distribution from the model's current position. "
                    f"Either drop the .initialize(...) call or switch to .bayesian(...)."
                )

        # ── 6b. Window adaptation for HMC-family Bayesian models ──
        # Runs once before the main loop using the current trainable + the
        # full domain context.  Replaces step_size + inverse_mass_matrix on
        # the matching handles, seeds opt_states with the adapted state,
        # and zeroes handle.warmup so the main loop collects from epoch 0.
        # Window adaptation runs against the full constraint set.  With
        # substeps, the Bayesian kernel sees only a substep-local subset,
        # so an adapter tuned to the full loss would mis-tune.  Force
        # users to set adapt=False (or skip substeps) in that case.
        _adapt_candidates = [(k, h) for k, h in bayesian_handles.items() if jno_bayesian.adapt_is_applicable(h)]
        if _use_substeps and (_adapt_candidates or _init_candidates):
            raise ValueError(
                "Combining substeps= with .bayesian(..., adapt=True) or with a "
                ".initialize(jno.bayesian.<initializer>) call is not supported. "
                "Both run against the full loss, but in substeps mode the kernel "
                "sees only substep-local constraints.  Set adapt=False on every "
                "Bayesian model and drop any .initialize(jno.bayesian....) call, "
                "or remove substeps=."
            )
        if _init_candidates or _adapt_candidates:
            _adapt_loss_fn = self._make_loss_fn(
                self.compiled_constraints_fn,
                effective_batchsize,
                frozen_arrays,
                static,
                checkpoint_gradients=checkpoint_gradients,
                min_consecutive=min_consecutive,
            )
            _adapt_ctx = on_device_context if not offload_data else self.domain_data.context
            # A fixed PRNG key keeps the logdensity deterministic across
            # adaptation steps — required for the HMC integrator's geometry.
            _adapt_key_for_loss = jax.random.PRNGKey(0)

        # ── 6a body — run each logdensity-aware initializer ──
        if _init_candidates:
            for _bk, _handle in _init_candidates:
                _lid = _lid_of(_bk)
                _fm = flax_mods[_lid]
                _initializer = _fm._bayesian_initializer
                _mask = _handle.param_mask
                _full_position = trainable[_lid]

                # Build the mask-aware logdensity closure.  For masked
                # groups we capture the unmasked complement once and
                # reassemble inside the closure before evaluating the
                # full loss; the initializer only sees the masked subset.
                if _mask is not None:
                    _unmasked_snap = eqx.filter(_full_position, _mask, inverse=True)
                    _input_position = eqx.filter(_full_position, _mask)

                    def _ld_fn(
                        p_masked,
                        _lid=_lid,
                        _h=_handle,
                        _unm=_unmasked_snap,
                        _key=_adapt_key_for_loss,
                    ):
                        full_p = eqx.combine(p_masked, _unm)
                        full = {**trainable, _lid: full_p}
                        nll, _ = _adapt_loss_fn(full, _adapt_ctx, _key)
                        return -_h.likelihood_scale * nll + _h.prior_fn(p_masked)
                else:
                    _input_position = _full_position

                    def _ld_fn(p, _lid=_lid, _h=_handle, _key=_adapt_key_for_loss):
                        full = {**trainable, _lid: p}
                        nll, _ = _adapt_loss_fn(full, _adapt_ctx, _key)
                        return -_h.likelihood_scale * nll + _h.prior_fn(p)

                # Main PRNG: user-supplied key wins; else derived
                # from self.rng so multi-init runs stay reproducible.
                _user_key = getattr(_fm, "_bayesian_initializer_key", None)
                if _user_key is None:
                    self.rng, _init_key = jax.random.split(self.rng)
                else:
                    _init_key = _user_key

                warm_position_or_K, kw_update = _initializer(
                    _init_key,
                    _ld_fn,
                    _input_position,
                    _handle.num_chains,
                )

                # Mask reassembly: warm_position_or_K is masked-shape
                # if the handle was masked; reassemble with the
                # unmasked complement to get the full pytree.
                K = int(_handle.num_chains)
                if _mask is not None:
                    if K == 1:
                        warm_full = eqx.combine(warm_position_or_K, _unmasked_snap)
                    else:
                        warm_full = jax.vmap(lambda p, _u=_unmasked_snap: eqx.combine(p, _u))(warm_position_or_K)
                else:
                    warm_full = warm_position_or_K

                # Update trainable[lid] — full pytree.  For K>1 we keep
                # the chain-0 representative on trainable[lid] (matches
                # the existing convention used by buffer collection).
                if K == 1:
                    trainable[_lid] = warm_full
                else:
                    trainable[_lid] = jax.tree_util.tree_map(lambda x: x[0], warm_full)

                # Merge kernel-tunable kwargs (e.g. IMM).  Keys the
                # kernel doesn't accept are silently dropped.
                if kw_update:
                    new_extra, _dropped = jno_bayesian.merge_initializer_kwargs(_handle, kw_update)
                    _handle.extra_kwargs = new_extra
                    if _dropped:
                        self.log.info(
                            f"Model {_lid}: {type(_initializer).__name__} returned "
                            f"kwargs {_dropped} that this kernel doesn't accept — dropped."
                        )

                # Re-build the kernel state at the warm position.
                # ``init_state_at_warm_positions`` uses the K positions
                # verbatim (no jitter / replication) and respects the
                # mask via the handle.
                _new_state = jno_bayesian.init_state_at_warm_positions(_handle, warm_full)
                _new_state_sharded = jax.tree_util.tree_map(
                    lambda x: (
                        jax.device_put(jnp.copy(x), NamedSharding(self.mesh, P()))
                        if isinstance(x, (jnp.ndarray, jax.Array))
                        else x
                    ),
                    _new_state,
                )
                # Composite keys: optax state lives under the bare
                # ``"<lid>"`` key, this kernel state under
                # ``"<lid>.<group_idx>"`` — independent slots, just
                # overwrite the Bayesian one.
                opt_states[_bk] = _new_state_sharded

                # If K>1 and init_jitter was also set, log that
                # pathfinder's per-chain dispersion takes precedence.
                if K > 1 and _handle.init_jitter > 0.0:
                    self.log.info(
                        f"Model {_lid}: {type(_initializer).__name__} sampled K={K} "
                        f"warm positions; init_jitter={_handle.init_jitter} is ignored."
                    )

                self.log.info(f"Model {_lid}: {type(_initializer).__name__} warm-start done (K={K}).")

        if _adapt_candidates:
            for _bk, _handle in _adapt_candidates:
                _lid = _lid_of(_bk)

                def _ld_fn(p, _lid=_lid, _h=_handle, _key=_adapt_key_for_loss):
                    full = {**trainable, _lid: p}
                    nll, _ = _adapt_loss_fn(full, _adapt_ctx, _key)
                    return -_h.likelihood_scale * nll + _h.prior_fn(p)

                self.rng, _adapt_key = jax.random.split(self.rng)
                _adapt_out = jno_bayesian.run_window_adaptation(_handle, trainable[_lid], _ld_fn, _adapt_key)
                if _adapt_out is None:
                    continue
                _adapted_state, _adapted_kwargs = _adapt_out
                _handle.extra_kwargs = _adapted_kwargs
                _K_bay = _handle.num_chains
                if _K_bay == 1:
                    # K=1: keep the adapted state as-is (no K axis).
                    _new_kernel = _adapted_state
                else:
                    # Multi-chain: broadcast adapted state across K
                    # chains (PyMC convention).
                    _new_kernel = jax.tree_util.tree_map(
                        lambda x, _K=_K_bay: jnp.stack([x] * _K, axis=0) if isinstance(x, (jnp.ndarray, jax.Array)) else x,
                        _adapted_state,
                    )
                # Composite keys: kernel state at ``"<lid>.<group_idx>"``,
                # independent from any optax state at ``"<lid>"``.
                opt_states[_bk] = _new_kernel
                # main loop collects from epoch 0
                _handle.warmup = 0
                self.log.info(f"Model {_lid}: window adaptation done — step_size={_adapted_kwargs['step_size']:.4g}")

        # The trackers ride in the step's forward pass: they share its solves, need no program of their own (one that
        # compiles as long as the step on a FEM problem), and read the design the logged rows read. A tracker with the
        # rows' sample batch, or with none (an integral, a parameter: the step's map over the batch repeats it, and its
        # value is the first), keeps its value and shape; one that would batch differently does not ride, nor do the
        # trackers on the paths whose step carries no extras.
        _ctx_all = self.domain_data.context
        _row_sizes = frozenset().union(*(self._sample_batch_sizes(e, _ctx_all) for e in self._constraint_exprs))
        _trk_sizes = [self._sample_batch_sizes(e, _ctx_all) for e in self._tracker_exprs]
        _tracks_fit = (
            bool(self._tracker_exprs) and self._points is None and all(s_ == _row_sizes or not s_ for s_ in _trk_sizes)
        )
        _trk_first = [bool(_row_sizes) and not s_ for s_ in _trk_sizes]  # mapped by the step only: take sample 0

        def _tracks_reduce(ex):
            return [v[0] if first else v for v, first in zip(ex, _trk_first)]

        _tracks_in_plain_step = (
            _tracks_fit
            and not _has_before_update_hooks
            and not _use_substeps
            and not bayesian_handles
            and inner_steps == 1
            and accumulation_steps == 1
            and not offload_data
        )

        # ── 7. Build JIT-compiled step function ──
        step_fn = self.make_step_fn(
            per_model_opts=per_model_opts,
            batchsize=effective_batchsize,
            frozen=frozen_arrays,
            static=static,
            lr_schedules=lr_schedules,
            group_lr_schedules=group_lr_schedules,
            checkpoint_gradients=checkpoint_gradients,
            min_consecutive=min_consecutive,
            bayesian_handles=bayesian_handles,
            extra_exprs=self._tracker_exprs if _tracks_in_plain_step else (),
            extra_reduce=_tracks_reduce if _tracks_in_plain_step else None,
        )

        # Optionally amortise Python dispatch overhead by running multiple
        # gradient steps inside a single XLA program via fori_loop.
        # Only valid when context is fixed on-device (offload_data=False).
        if inner_steps > 1:
            if offload_data:
                self.log.warning("inner_steps > 1 is not compatible with offload_data=True; falling back to inner_steps=1")
                inner_steps = 1
            else:
                _K = inner_steps
                _single = step_fn

                def step_fn(trainable, opt_states, rng, context, start_epoch, prev_losses):
                    # The first step runs OUTSIDE the loop, and that is not an optimisation -- it is
                    # how the carry gets its structure. `_single` returns SEVEN values, the last being
                    # `bayesian_info`, a dict whose pytree cannot be built blind here. Unpacking six
                    # (as this did) made `inner_steps > 1` raise "too many values to unpack (expected
                    # 6)" on every call, so the argument could not run at all; seeding the carry from
                    # a real step keeps it correct whatever that dict contains.
                    carry = _single(trainable, opt_states, rng, context, start_epoch, prev_losses)

                    def body(_i, c):
                        tr, opt, rn, ep, _total, indv, _bayesian = c
                        return _single(tr, opt, rn, context, ep, indv)

                    return jax.lax.fori_loop(0, _K - 1, body, carry)  # _K >= 2 in this branch

        # ── 7b. Build gradient accumulation functions (if needed) ──
        _use_accumulation = accumulation_steps > 1
        if _use_accumulation:
            _grad_fn = self.make_grad_fn(
                batchsize=effective_batchsize,
                frozen=frozen_arrays,
                static=static,
                checkpoint_gradients=checkpoint_gradients,
                min_consecutive=min_consecutive,
            )
            _apply_fn = self.make_apply_fn(
                per_model_opts=per_model_opts,
                lr_schedules=lr_schedules,
                group_lr_schedules=group_lr_schedules,
            )
            self.log.info(
                f"Gradient accumulation enabled: {accumulation_steps} micro-batches "
                f"per update (effective batch = {batchsize} × {accumulation_steps} "
                f"= {batchsize * accumulation_steps})"
            )

        # ── 7c. Build split grad/apply for on_before_update hooks (non-accumulation) ──
        # Not needed for the accumulation path — it already separates grad and apply.
        _jac_requests = [
            (cb, cb.jacobian_request()) for cb in (callbacks or []) if callable(getattr(cb, "jacobian_request", None))
        ]
        _jac_requests = [(cb, req) for cb, req in _jac_requests if req is not None]
        if not getattr(self, "_ineq_shares_objective", True):
            # the rows read nothing the objective computes: their own unit (`compiled_inequality_fn`) is cheaper
            _jac_requests = []
        if len(_jac_requests) > 1:  # one shared program serves one request; more fall back to their own
            _jac_requests = []
        _jac_cb, _jac_req = _jac_requests[0] if _jac_requests else (None, None)
        _tracks_in_step = _tracks_fit and _has_before_update_hooks and not _use_accumulation
        _tracks_ride = _tracks_in_plain_step or _tracks_in_step
        if self._tracker_exprs and not _tracks_ride:
            self.log.debug("trackers: evaluated in a program of their own (this step path carries no extras)")
        if _has_before_update_hooks and not _use_accumulation:
            # traced with poisoned residual gates: no host callback in the program, so JAX's persistent cache
            # can store it (a design step can take many minutes to compile); every step's outputs are then
            # checked for finiteness below, where a failed solve shows as NaN
            _hook_grad_fn = _with_poisoned_gates(
                self.make_grad_fn(
                    batchsize=effective_batchsize,
                    frozen=frozen_arrays,
                    static=static,
                    checkpoint_gradients=checkpoint_gradients,
                    min_consecutive=min_consecutive,
                    jacobian=_jac_req,
                    extra_exprs=self._tracker_exprs if _tracks_in_step else (),
                    extra_reduce=_tracks_reduce if _tracks_in_step else None,
                )
            )
            _hook_apply_fn = self.make_apply_fn(
                per_model_opts=per_model_opts,
                lr_schedules=lr_schedules,
                group_lr_schedules=group_lr_schedules,
            )

        # Optional: build JIT-compiled tracker function
        has_trackers = len(self.compiled_trackers) > 0
        if has_trackers:
            track_fn = self._make_track_fn(
                self.compiled_trackers,
                effective_batchsize,
                frozen_arrays,
                static,
            )
            tracker_intervals = [intv for intv, _ in self.compiled_trackers]

        with self.mesh:
            # ── Derive input shardings from actual arrays ──
            # This tells jax.jit the canonical sharding for every input.
            # Without this, outputs from step N may carry different
            # sharding annotations than the original inputs, causing
            # an expensive recompilation at step N+1.
            def _leaf_sharding(x):
                if isinstance(x, jax.Array) and hasattr(x, "sharding"):
                    return x.sharding
                return None

            if offload_data:
                trace_context = {k: jnp.zeros((batchsize,) + tuple(v.shape[1:])) for k, v in host_context.items()}
                trace_context = self._shard_data(trace_context)
            else:
                trace_context = on_device_context

            # Canonical replicated sharding — must match what the step
            # function outputs, otherwise JAX will recompile.
            replicated = NamedSharding(self.mesh, P())

            # Place scalars on the mesh so their output sharding matches.
            self.rng = jax.device_put(self.rng, replicated)
            prev_losses = jax.device_put(jnp.zeros(self.n_constraints), replicated)

            in_shardings = (
                jax.tree_util.tree_map(_leaf_sharding, trainable),  # trainable
                jax.tree_util.tree_map(_leaf_sharding, opt_states),  # opt_states
                replicated,  # rng
                jax.tree_util.tree_map(_leaf_sharding, trace_context),  # context
                replicated,  # epoch (scalar)
                replicated,  # prev_losses
            )

            # Buffer donation: reuse trainable (0) and opt_states (1)
            # buffers in-place since the step returns updated versions.
            # rng (2) is also donated (small but correct).
            #
            # out_shardings mirrors the in_shardings for the three outputs
            # that are fed back as inputs (trainable, opt_states, rng), and
            # pins the remaining scalars to replicated.  Without this, JAX
            # returns outputs with SingleDeviceSharding which mismatches the
            # NamedSharding in in_shardings, triggering a device_put on every
            # call to fix the sharding before dispatch.
            # bayesian_info: ``{bay_key: {field: array}}`` — JIT-inferred
            # leaf shardings (let JAX pick replicated for the scalar
            # diagnostic fields).  Build a per-handle template that
            # mirrors the dict shape ``step_fn`` returns so the partial
            # tree matches at compile time.  Empty dict when no Bayesian
            # handles are configured (purely-optax solve).
            _bay_info_template: Dict[str, Any] = {}
            for _bk_t, _h_t in bayesian_handles.items():
                _per_handle: Dict[str, Any] = {}
                for _f_t, _dt_t in _h_t.diagnostic_fields:
                    _per_handle[_f_t] = replicated
                _bay_info_template[_bk_t] = _per_handle
            if _tracks_in_plain_step:
                _bay_info_template[_STEP_EXTRAS] = replicated  # the trackers (a prefix for the list)

            out_shardings = (
                jax.tree_util.tree_map(_leaf_sharding, trainable),  # trainable
                jax.tree_util.tree_map(_leaf_sharding, opt_states),  # opt_states
                replicated,  # rng
                replicated,  # epoch (scalar)
                replicated,  # total_loss
                replicated,  # individual_losses  (→ prev_losses next step)
                _bay_info_template,  # bayesian_info dict
            )
            # REUSE the jitted step across solve() calls. `jax.jit` keys its trace and compilation
            # cache on the wrapped function OBJECT, and `make_step_fn` returns a fresh closure every
            # solve, so a second solve() re-traced, re-lowered and re-compiled a program it already
            # had. Measured at 19,462 tets: ~8.7 s per call, of which 3.6 s was XLA compiling
            # `grad_fn` and the rest tracing and lowering -- so 250 iterations in chunks of 10 spent
            # about a third of the run rebuilding the same executable 25 times.
            #
            # The key below is what makes reuse safe: it carries the tree structure, shapes and
            # dtypes of every input, plus the solve-time settings that change the program. Anything
            # it does not cover forces a rebuild by being absent from the cache, EXCEPT a caller who
            # swaps an optimizer's hyper-parameters on a live core without changing its type -- the
            # ordinary `jax.jit` staleness contract, and the reason optimizer identity is in the key
            # as coarsely as it can be described.
            _step_key = self._step_program_key(
                trainable,
                opt_states,
                trace_context,
                per_model_opts,
                (
                    effective_batchsize,
                    inner_steps,
                    accumulation_steps,
                    bool(checkpoint_gradients),
                    min_consecutive,
                    int(self.n_constraints),
                    bool(bayesian_handles),
                    _beacon.settings(),  # a solve inside the step traced with log= or without
                    bool(_tracks_ride),
                ),
            )
            # THE PROGRAM SET: every program this solve runs besides the step (trackers, MMA's) lives in `_cache` with
            # the step and is made at most once per step program. A later solve of the same problem finds them all; a
            # rebuild or a new structure starts a new set.
            _cache = self._program_set(_step_key)
            _cached_step = ("hit", _cache["step"]) if "step" in _cache else None
            if _cached_step is not None:
                _compile_mark = _COMPILE_SECONDS[0]
            if os.environ.get("JNO_DEBUG_STEP_KEY") == "1" and _cached_step is not None:
                _names = ("trainable", "opt_states", "context", "optimizers", "settings", "constraints_fn")
                for _n, _a, _b in zip(_names, _cached_step[0], _step_key or ()):
                    if _a != _b:
                        self.log.info(f"step key differs in {_n}:\n  was {_a}\n  now {_b}")
            if _cached_step is not None:
                jit_step = _cached_step[1]
                self.log.info("Reusing the compiled step function from the previous solve()")
            else:
                jit_step = jax.jit(
                    step_fn,
                    in_shardings=in_shardings,
                    out_shardings=out_shardings,
                    donate_argnums=(0, 1, 2),
                )
                if _step_key is not None:
                    _cache["step"] = jit_step

            # JIT-compile gradient accumulation functions when enabled.
            if _use_accumulation:
                _trainable_sharding = jax.tree_util.tree_map(_leaf_sharding, trainable)
                _ctx_sharding = jax.tree_util.tree_map(_leaf_sharding, trace_context)

                jit_grad = jax.jit(
                    _grad_fn,
                    in_shardings=(
                        _trainable_sharding,  # trainable (read-only)
                        replicated,  # rng
                        _ctx_sharding,  # context
                    ),
                    out_shardings=(
                        _trainable_sharding,  # grads (same tree as trainable)
                        replicated,  # rng
                        replicated,  # total_loss
                        replicated,  # individual_losses
                    ),
                )

                _opt_sharding = jax.tree_util.tree_map(_leaf_sharding, opt_states)
                jit_apply = jax.jit(
                    _apply_fn,
                    in_shardings=(
                        _trainable_sharding,  # trainable
                        _opt_sharding,  # opt_states
                        _trainable_sharding,  # grads
                        replicated,  # epoch
                        replicated,  # prev_losses
                    ),
                    out_shardings=(
                        _trainable_sharding,  # trainable
                        _opt_sharding,  # opt_states
                    ),
                    donate_argnums=(2,),  # donate grads (freshly accumulated)
                )

            if _has_before_update_hooks and not _use_accumulation:
                _trainable_sharding = jax.tree_util.tree_map(_leaf_sharding, trainable)
                _ctx_sharding = jax.tree_util.tree_map(_leaf_sharding, trace_context)
                _opt_sharding = jax.tree_util.tree_map(_leaf_sharding, opt_states)

                _hg_key = "hook_grad" if _jac_req is None else ("hook_grad_jac", tuple(_jac_req[0]), tuple(_jac_req[1]))
                jit_hook_grad = _cache.get(_hg_key) or jax.jit(
                    _hook_grad_fn,
                    in_shardings=(
                        _trainable_sharding,
                        replicated,  # rng
                        _ctx_sharding,
                    ),
                    out_shardings=(
                        _trainable_sharding,  # grads
                        replicated,  # rng
                        replicated,  # total_loss
                        replicated,  # individual_losses
                    )
                    # constraint Jacobian rows (None without them), the trackers
                    + ((replicated,) if _jac_req is not None else ((None,) if _tracks_in_step else ()))
                    + ((replicated,) if _tracks_in_step else ()),
                )
                jit_hook_apply = _cache.get("hook_apply") or jax.jit(
                    _hook_apply_fn,
                    in_shardings=(
                        _trainable_sharding,
                        _opt_sharding,
                        _trainable_sharding,  # grads
                        replicated,  # epoch
                        replicated,  # prev_losses
                    ),
                    out_shardings=(
                        _trainable_sharding,
                        _opt_sharding,
                    ),
                    donate_argnums=(2,),  # donate grads buffer
                )
                if _step_key is not None:
                    _cache[_hg_key], _cache["hook_apply"] = jit_hook_grad, jit_hook_apply

            if has_trackers and not _tracks_ride:  # made once per program set: `track_fn` is a new closure every solve
                jit_track = _cache.get("track")
                if jit_track is None:
                    jit_track = jax.jit(track_fn)
                    if _step_key is not None:
                        _cache["track"] = jit_track

            # ── 7b. Build per-substep JIT step functions ──
            if _use_substeps:
                if getattr(self, "_inequality_idx", None):
                    # A substep compiles a SUBSET of the constraint list and descends its own mean.
                    # An inequality constraint has no meaning in that scalar -- it would be summed
                    # in as a penalty in whichever substep happened to include it, which is exactly
                    # what `jno.le` exists to prevent. Refuse rather than mis-optimise quietly.
                    raise ValueError(
                        "jno.core: substeps= cannot be combined with jno.le/jno.ge inequality "
                        "constraints. A substep minimises the mean of its own subset, so a "
                        "constraint routed into one would act as a soft penalty there. Drop "
                        "substeps=, or express the constraint as an ordinary penalty term."
                    )
                _substep_jit_steps = []
                _substep_opt_states_list = []
                _substep_n_steps_list = []
                _substep_n_constraints_list = []

                for _si, (_indices, _n_steps_i) in enumerate(_parsed_substeps):
                    _sub_exprs = [self._constraint_exprs[i] for i in _indices]
                    _active_lids = _active_model_lids(_sub_exprs)

                    _per_model_opts_i = {k: v for k, v in per_model_opts.items() if int(k) in _active_lids}
                    _lr_schedules_i = {k: v for k, v in lr_schedules.items() if int(k) in _active_lids}
                    _group_lr_i = {k: v for k, v in group_lr_schedules.items() if int(k) in _active_lids}
                    # Per-substep Bayesian handles — only kernels for models
                    # whose params receive non-zero gradient from this
                    # substep's constraints participate in this substep.
                    _bayesian_handles_i = {k: v for k, v in bayesian_handles.items() if _lid_of(k) in _active_lids}

                    # Fresh optimizer / kernel states — isolated from other substeps
                    _opt_states_i: Dict[str, Any] = {}
                    for _k in sorted({*_per_model_opts_i.keys(), *_bayesian_handles_i.keys()}):
                        _lid_i = _lid_of(_k)
                        if _k in _bayesian_handles_i:
                            self.rng, _bay_init_key_i = jax.random.split(self.rng)
                            _state_i = jno_bayesian.init_state(_bayesian_handles_i[_k], trainable[_lid_i], _bay_init_key_i)
                        else:
                            _state_i = _per_model_opts_i[_k].init(trainable[_lid_i])
                        _opt_states_i[_k] = jax.tree_util.tree_map(
                            lambda x: (
                                jax.device_put(jnp.copy(x), NamedSharding(self.mesh, P()))
                                if isinstance(x, (jnp.ndarray, jax.Array))
                                else x
                            ),
                            _state_i,
                        )

                    _compiled_fn_i = TraceCompiler.compile_multi_expression(_sub_exprs, self.all_ops)
                    _n_constraints_i = len(_sub_exprs)

                    _step_fn_i = self.make_step_fn(
                        per_model_opts=_per_model_opts_i,
                        batchsize=effective_batchsize,
                        frozen=frozen_arrays,
                        static=static,
                        lr_schedules=_lr_schedules_i,
                        group_lr_schedules=_group_lr_i if _group_lr_i else None,
                        checkpoint_gradients=checkpoint_gradients,
                        min_consecutive=min_consecutive,
                        compiled_constraints_fn=_compiled_fn_i,
                        bayesian_handles=_bayesian_handles_i,
                    )

                    _zeros_i = jax.device_put(jnp.zeros(_n_constraints_i), replicated)
                    _in_shardings_i = (
                        jax.tree_util.tree_map(_leaf_sharding, trainable),
                        jax.tree_util.tree_map(_leaf_sharding, _opt_states_i),
                        replicated,
                        jax.tree_util.tree_map(_leaf_sharding, trace_context),
                        replicated,
                        replicated,
                    )
                    _bay_info_template_i: Dict[str, Any] = {}
                    for _bk_ti, _h_ti in _bayesian_handles_i.items():
                        _bay_info_template_i[_bk_ti] = {_f_ti: replicated for _f_ti, _ in _h_ti.diagnostic_fields}
                    _out_shardings_i = (
                        jax.tree_util.tree_map(_leaf_sharding, trainable),
                        jax.tree_util.tree_map(_leaf_sharding, _opt_states_i),
                        replicated,
                        replicated,
                        replicated,
                        replicated,
                        _bay_info_template_i,
                    )
                    _jit_step_i = jax.jit(
                        _step_fn_i,
                        in_shardings=_in_shardings_i,
                        out_shardings=_out_shardings_i,
                        donate_argnums=(0, 1, 2),
                    )

                    _substep_jit_steps.append(_jit_step_i)
                    _substep_opt_states_list.append(_opt_states_i)
                    _substep_n_steps_list.append(_n_steps_i)
                    _substep_n_constraints_list.append(_n_constraints_i)
                    self.log.info(
                        f"Substep {_si}: constraints={_indices}, n_steps={_n_steps_i}, active_models={sorted(_active_lids)}"
                    )

            if _cached_step is None or _use_substeps or _use_accumulation:  # a reused step compiles nothing
                self.log.info("JIT compiling step function with mesh sharding — this might take a while")

            # The persistent compilation cache is configured once, at `import jno` (jno.utils.config:
            # on by default, or the user's opt-out); solve() leaves that setting alone. (It used to set a
            # second directory here and raise the minimum compile time from 0 to 1 s for the rest of the
            # process, overriding an opt-out.)

            # Trigger AOT compilation so the first real step is fast.

            if _use_substeps:
                # AOT compile each substep's step function
                for _si, (_jit_step_i, _opt_states_i, _n_constraints_i) in enumerate(
                    zip(_substep_jit_steps, _substep_opt_states_list, _substep_n_constraints_list)
                ):
                    _zeros_i = jax.device_put(jnp.zeros(_n_constraints_i), replicated)
                    _ = _jit_step_i.lower(
                        trainable,
                        _opt_states_i,
                        self.rng,
                        trace_context,
                        jax.device_put(jnp.int32(0), replicated),
                        _zeros_i,
                    ).compile()
            elif _use_accumulation:
                # AOT compile grad and apply separately
                _ = jit_grad.lower(trainable, self.rng, trace_context).compile()
                _zero_grads = jax.tree_util.tree_map(jnp.zeros_like, trainable)
                _ = jit_apply.lower(
                    trainable,
                    opt_states,
                    _zero_grads,
                    jax.device_put(jnp.int32(0), replicated),
                    prev_losses,
                ).compile()
                del _zero_grads
            elif _has_before_update_hooks:
                _ = jit_hook_grad.lower(trainable, self.rng, trace_context).compile()
                _zero_grads = jax.tree_util.tree_map(jnp.zeros_like, trainable)
                _ = jit_hook_apply.lower(
                    trainable,
                    opt_states,
                    _zero_grads,
                    jax.device_put(jnp.int32(0), replicated),
                    prev_losses,
                ).compile()
                del _zero_grads
            else:
                _ = jit_step.lower(
                    trainable,
                    opt_states,
                    self.rng,
                    trace_context,
                    jax.device_put(jnp.int32(0), replicated),
                    prev_losses,
                ).compile()

            # Pre-compile tracker JIT as well so profile windows focus on
            # steady-state train-step behavior instead of one-time compile work.
            if has_trackers and not _tracks_ride:
                _ = jit_track.lower(trainable, trace_context, self.rng).compile()

            # Warmup: run a few real dispatches on throw-away copies so
            # the GPU's buffer allocator, CUDA kernel instruction cache,
            # and cuDNN workspaces are fully initialised before any
            # profiling starts. Without this the first 1-2 profiled steps
            # are anomalously slow, making the trace misleading.
            _tw = jax.tree_util.tree_map(jnp.copy, trainable)
            _rw = jnp.copy(self.rng)
            _ew = jax.device_put(jnp.int32(0), replicated)
            if _use_substeps:
                _substep_ow_list = [jax.tree_util.tree_map(jnp.copy, _os) for _os in _substep_opt_states_list]
                for _ in range(3):
                    for _si, (_jit_step_i, _n_constraints_i) in enumerate(
                        zip(_substep_jit_steps, _substep_n_constraints_list)
                    ):
                        _pl_i = jax.device_put(jnp.zeros(_n_constraints_i), replicated)
                        _tw, _substep_ow_list[_si], _rw, _ew, _, _, _ = _jit_step_i(
                            _tw, _substep_ow_list[_si], _rw, trace_context, _ew, _pl_i
                        )
                del _substep_ow_list
            else:
                _ow = jax.tree_util.tree_map(jnp.copy, opt_states)
                _pl = jax.device_put(jnp.zeros(self.n_constraints), replicated)
                # The warm-up COMPILES; it must not also WALK the parameters. On these two paths the
                # real loop hands the optimizer gradients the host-side `on_before_update` hooks have
                # rewritten (MMA's bounded move, a continuation's override of `penal`), and the warm-up
                # cannot run those hooks -- so applying its raw gradients moved the throwaway copy
                # somewhere the real loop never goes. Measured on the topology-optimisation tutorial:
                # after one warm-up step penal 3 -> -568.7, rho 0.33..1 -> -17..2923, mesh coordinates
                # into the thousands; the next warm-up gradient assembled an Inf stiffness, SuperLU
                # raised inside its host callback, and solve() died before training began. So every
                # warm-up call reads the SAME, valid copy: the programs compile on the same shapes and
                # the updated values are discarded. (`jit_*apply` donate only the gradients, so the
                # copy survives the call.) The plain `jit_step` path below keeps stepping: with no
                # hooks, its updates are exactly the ones the real loop makes.
                if _use_accumulation:
                    for _ in range(3):
                        _gw, _rw, _, _ = jit_grad(_tw, _rw, trace_context)
                        _, _ow = jit_apply(_tw, _ow, _gw, _ew, _pl)
                    del _gw
                elif _has_before_update_hooks:
                    for _ in range(3):
                        _gw, _rw = jit_hook_grad(_tw, _rw, trace_context)[:2]  # (+ Jacobian rows when requested)
                        _, _ow = jit_hook_apply(_tw, _ow, _gw, _ew, _pl)
                    del _gw
                else:
                    for _ in range(3):
                        _tw, _ow, _rw, _ew, _, _pl, _ = jit_step(_tw, _ow, _rw, trace_context, _ew, _pl)
                del _ow, _pl

            if has_trackers and not _tracks_ride:
                _ = jit_track(_tw, trace_context, _rw)

            jax.effects_barrier()
            del _tw, _rw, _ew
            # self.log.info("Skipping AOT compile/warmup; first training step will JIT normally.")

            # Notify callbacks that setup is complete so they can build and
            # pre-compile their own JIT functions (e.g. explainability callbacks).
            if callbacks:
                for _cb in callbacks:
                    _cb.on_solve_begin(
                        compiled_constraints_fn=self.compiled_constraints_fn,
                        compiled_inequality_fn=self.compiled_inequality_fn,
                        program_cache=_cache,  # a callback's programs belong to the program set (see `_cache`)
                        n_constraints=self.n_constraints,
                        batchsize=batchsize,
                        frozen=frozen_arrays,
                        static=static,
                        trainable=trainable,
                        context=trace_context,
                        rng=self.rng,
                        min_consecutive=min_consecutive,
                        constraint_exprs=self._user_constraint_exprs,
                        constraint_names=self._constraint_names,
                        inequality_idx=list(getattr(self, "_inequality_idx", None) or []),
                        equality_idx=list(getattr(self, "_equality_idx", None) or []),
                        all_ops=self.all_ops,
                        domain=self.domain,
                    )

            # ── 8. Training loop ──

            prev_losses = jax.device_put(jnp.zeros(self.n_constraints), replicated)

            # Substep state — one prev_losses array per substep + a global step counter
            if _use_substeps:
                _substep_prev_losses_list = [
                    jax.device_put(jnp.zeros(_n), replicated) for _n in _substep_n_constraints_list
                ]
                _global_substep_counter = 0

            # Log buffers
            log_epochs = []
            log_losses = []
            log_total_loss = []
            log_timestamps = []
            log_track_stats = []
            log_multipliers = []

            # Bayesian sample buffers — one per Bayesian model.  We append the
            # post-update position (a device array pytree) every `thin` outer
            # epochs after `warmup`, capped at `keep` samples.  Storing device
            # arrays keeps the loop async; the actual host transfer happens at
            # the end of solve() via jnp.stack + jax.device_get.
            _bayesian_buffers: Dict[str, list] = {k: [] for k in bayesian_handles}

            # Parallel info buffers — capture per-step blackjax info
            # (is_divergent, acceptance_rate, energy for HMC family;
            # acceptance_rate only for MALA; empty for SG-MCMC / VI).
            # Same sampling cadence as ``_bayesian_buffers`` so element i
            # of each list pair refers to the same outer epoch.  Final
            # aggregate lands on ``model._posterior_diagnostics`` for
            # user inspection and on wandb / the solve-end summary.
            _bayesian_info_buffers: Dict[str, list] = {k: [] for k in bayesian_handles}

            rng_np = np.random.default_rng(int(jax.device_get(self.rng[0])))
            st = time.time()
            epoch_jnp = jax.device_put(jnp.int32(0), replicated)

            n_outer = epochs // inner_steps
            if epochs % inner_steps != 0:
                self.log.warning(
                    f"epochs={epochs} is not divisible by inner_steps={inner_steps}; "
                    f"running {n_outer * inner_steps} epochs instead."
                )
            print_rate = max(10, n_outer // 10 if n_outer < 100_000 else n_outer // 1000)
            if log is not None:
                _log_every = _beacon.parse_log(log, "jno.core.solve")[1]
                if _log_every is not None:  # log=N: every N epochs
                    print_rate = max(1, _log_every // inner_steps)

            def _say(line):
                if log is False:
                    return
                _beacon.flush(wait=False)  # a logging solve inside the loss: its lines before this epoch's
                self.log.info(line)

            # Freeze all surviving Python objects (model params, opt states, etc.)
            # so Python's cyclic GC never has to scan them during the hot loop.
            # Without this, GC kicks in mid-step every ~700 allocations, adding
            # random multi-ms pauses visible as long unflatten spans in xprof.
            gc.disable()  # prevent cyclic GC from interrupting the hot loop;
            # JAX pytrees/dicts are acyclic so refcounting handles them correctly

            # Profile a short steady-state window: skip the very first outer
            # step (which can still include one-time runtime setup), then
            # capture a handful of outer steps to keep traces focused.
            _profile_skip_steps = 1 if profile else 0
            _profile_steps = min(50, max(0, n_outer - _profile_skip_steps)) if profile else 0
            _profile_start = _profile_skip_steps
            _profile_stop = _profile_start + _profile_steps
            _profile_active = False
            _profile_ctx: Any = nullcontext()

            # --- wandb: cache run reference and build model name map ---
            _wandb_run = get_wandb_run()
            _wandb_model_names: dict = {}
            if _wandb_run is not None:
                for _lid, _fm in flax_mods.items():
                    _k = str(_lid)
                    _wandb_model_names[_k] = _fm.name or type(_fm.module).__name__
                # Log config to wandb
                _wandb_run.config.update(
                    {
                        "epochs": epochs,
                        "inner_steps": inner_steps,
                        "n_constraints": self.n_constraints,
                        "n_trackers": len(self.compiled_trackers),
                        "trainable_params": n_trainable_params,
                        "frozen_params": n_frozen_params,
                        "total_params": n_total_params,
                        "seed": self.seed,
                    },
                    allow_val_change=True,
                )

            _wandb_nan_alerted = False

            # ── MCMC fastpath gate ──
            # Pure-Bayesian solves (no optax, no substeps, no streaming,
            # no inner_steps amortisation, no gradient accumulation, no
            # trackers, no resampling) take a scan-based fastpath: all
            # ``keep * thin`` post-warmup steps run inside a single
            # JIT-compiled XLA program per chunk of ``print_rate`` outer
            # iterations.  Closes three Bayesian perf gaps:
            #
            # 1. No outer ``value_and_grad`` (kernels do their own grads).
            # 2. ``lax.scan`` over chunked steps — one XLA dispatch per
            #    print_rate steps instead of per epoch.
            # 3. Samples stacked inside XLA — one host transfer per chunk.
            #
            # Falls through to the per-epoch Python loop otherwise.
            _fastpath_enabled = bool(
                bayesian_handles
                and not per_model_opts
                and not _use_substeps
                and inner_steps == 1
                and accumulation_steps == 1
                and not offload_data
                and not self.compiled_trackers
                and not (has_resampling and strategies)
            )
            if _fastpath_enabled and bayesian_handles:
                # All MCMC handles must share warmup/keep/thin so a
                # single scan length is well-defined.  VI handles are
                # excluded from this check — they don't have a
                # per-step "keep" concept; posterior_draws are taken
                # from the fitted q post-solve.
                _mcmc_handles_only = {k: h for k, h in bayesian_handles.items() if h.kind != "vi"}
                _shared = {(h.warmup, h.keep, h.thin) for h in _mcmc_handles_only.values()}
                if len(_shared) > 1:
                    _fastpath_enabled = False
                    self.log.info(
                        "MCMC fastpath disabled: Bayesian (MCMC) models have mixed "
                        "warmup/keep/thin; falling back to per-epoch loop."
                    )

            if _fastpath_enabled:
                # If any MCMC handles exist, use their shared (warmup,
                # keep, thin); otherwise (pure-VI solve) derive scan
                # length from ``epochs`` so VI gets ``epochs`` ELBO
                # optimisation steps without per-epoch dispatch.
                _mcmc_for_shape = [h for h in bayesian_handles.values() if h.kind != "vi"]
                if _mcmc_for_shape:
                    _ref_h = _mcmc_for_shape[0]
                    _fp_warmup, _fp_keep, _fp_thin = _ref_h.warmup, _ref_h.keep, _ref_h.thin
                else:
                    # Pure-VI: each outer iter = one ELBO step.
                    _fp_warmup, _fp_keep, _fp_thin = 0, n_outer, 1
                self.log.info(
                    f"MCMC fastpath: scan over {_fp_keep} samples × thin={_fp_thin} "
                    f"+ {_fp_warmup} warmup, chunked at print_rate={print_rate}."
                )

                # Chunk size in *outer* iterations (each = ``thin`` MCMC
                # steps).  print_rate gives the desired progress cadence;
                # divide by thin to keep the chunk's collected sample
                # count near print_rate.
                _chunk_keep = max(1, min(_fp_keep, max(1, print_rate // max(_fp_thin, 1))))
                _n_chunks = (_fp_keep + _chunk_keep - 1) // _chunk_keep
                # All but possibly the last chunk are `_chunk_keep` long.
                _last_chunk_keep = _fp_keep - (_n_chunks - 1) * _chunk_keep

                # Build (and JIT) the scan function.  Two compilations
                # at most — one for the steady chunk size, one for the
                # last (smaller) chunk.  Warmup folds into chunk 0.
                def _build_jit_scan(_chunk_warmup, _chunk_keep_arg):
                    _sf = self.make_mcmc_scan_fn(
                        bayesian_handles=bayesian_handles,
                        batchsize=effective_batchsize,
                        frozen=frozen_arrays,
                        static=static,
                        checkpoint_gradients=checkpoint_gradients,
                        min_consecutive=min_consecutive,
                        warmup=_chunk_warmup,
                        keep=_chunk_keep_arg,
                        thin=_fp_thin,
                    )
                    return jax.jit(_sf, donate_argnums=(0, 1, 2))

                # Loss eval for per-chunk wandb / progress (one forward
                # pass — no grad, no accumulation).
                _loss_fn_for_log = self._make_loss_fn(
                    self.compiled_constraints_fn,
                    effective_batchsize,
                    frozen_arrays,
                    static,
                    checkpoint_gradients=False,
                    min_consecutive=min_consecutive,
                )
                _jit_loss_eval = jax.jit(_loss_fn_for_log)

                # Context for the scan body — on-device tensor.
                _fp_ctx = on_device_context if not offload_data else self.domain_data.context

                # Profile the very first chunk only (fastpath chunks are
                # large so one chunk is a representative sample).
                if (not _profile_active) and _profile_steps > 0:
                    _profile_ctx = jax.profiler.trace(f"{self.log.path}/traces", create_perfetto_trace=True)
                    _profile_ctx.__enter__()
                    _profile_active = True

                _epoch_counter = 0
                for _chunk_idx in range(_n_chunks):
                    _this_keep = _chunk_keep if _chunk_idx < _n_chunks - 1 else _last_chunk_keep
                    # Warmup steps fold into chunk 0; subsequent chunks
                    # don't need to re-do warmup.
                    _this_warmup = _fp_warmup if _chunk_idx == 0 else 0
                    _jit_scan = _build_jit_scan(_this_warmup, _this_keep)

                    trainable, opt_states, self.rng, _samples_chunk, _infos_chunk = _jit_scan(
                        trainable, opt_states, self.rng, _fp_ctx
                    )

                    # Append the (this_keep, K, *param) chunk to each
                    # Bayesian model's buffer.  One device→host copy
                    # per chunk (vs one per step in slow path).  The
                    # info chunk is shape ``(this_keep, ...)`` for K=1
                    # or ``(this_keep, K)`` for K>1 per field; it lands
                    # in the parallel info buffer.
                    for _bk in bayesian_handles:
                        _bayesian_buffers[_bk].append(
                            jax.tree_util.tree_map(
                                lambda x: jnp.copy(x) if isinstance(x, (jnp.ndarray, jax.Array)) else x,
                                _samples_chunk[_bk],
                            )
                        )
                        if _infos_chunk[_bk]:
                            _bayesian_info_buffers[_bk].append({_f: jnp.copy(_v) for _f, _v in _infos_chunk[_bk].items()})

                    # Advance epoch counter and emit a per-chunk loss /
                    # progress snapshot.
                    _epoch_counter += _this_warmup + _this_keep * _fp_thin
                    self.rng, _loss_key = jax.random.split(self.rng)
                    _total_loss_chunk, _individual_losses_chunk = _jit_loss_eval(trainable, _fp_ctx, _loss_key)
                    _total_np = float(_total_loss_chunk)
                    _ind_np = np.asarray(_individual_losses_chunk)

                    # Append to history buffers at chunk-boundary cadence.
                    log_epochs.append(_epoch_counter - 1)
                    log_total_loss.append(_total_np)
                    log_losses.append(_ind_np)
                    log_timestamps.append(time.time())

                    # Progress message.
                    _cn_bay = getattr(self, "_constraint_names", [])
                    _msg = " | ".join(
                        [
                            f"{(_cn_bay[ci] if ci < len(_cn_bay) and _cn_bay[ci] else f'C{ci}')}: {float(v):.4e}"
                            for ci, v in enumerate(_ind_np)
                        ]
                    )
                    _say(f"Epoch {_epoch_counter - 1:>6}/{epochs}| L:{float(_total_np):.4e} | {_msg}")

                    # Wandb (per chunk) — mirror the slow-path block:
                    # n_samples, n_chains, plus a running posterior mean
                    # for scalar parameters.
                    if _wandb_run is not None:
                        _wb = {"total_loss": _total_np, "epoch": _epoch_counter - 1}
                        for _ci, _cv in enumerate(_ind_np):
                            _ckey_bay = _cn_bay[_ci] if _ci < len(_cn_bay) and _cn_bay[_ci] else f"constraint_{_ci}"
                            _wb[_ckey_bay] = float(_cv)
                        for _bk_w, _h_w in bayesian_handles.items():
                            _fm_w = flax_mods.get(_lid_of(_bk_w))
                            if _fm_w is None:
                                continue
                            _name_w = _fm_w.name or f"model{_bk_w}"
                            _bufw = _bayesian_buffers[_bk_w]
                            # Each entry is shape ``(chunk_keep, *)`` — sum
                            # leading axis across chunks gives total
                            # samples collected so far.
                            _so_far = sum(int(jax.tree_util.tree_leaves(s)[0].shape[0]) for s in _bufw)
                            _wb[f"posterior/{_name_w}/n_samples"] = _so_far
                            _wb[f"posterior/{_name_w}/n_chains"] = _h_w.num_chains
                            if getattr(_fm_w, "_is_jno_scalar_parameter", False) and _bufw:
                                _stacked = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *_bufw)
                                _stacked_v = _stacked.value
                                _wb[f"posterior/{_name_w}/mean"] = float(jnp.mean(_stacked_v))
                            # Running blackjax diagnostics — same wandb
                            # key scheme as the slow path.
                            _ibufw = _bayesian_info_buffers.get(_bk_w, [])
                            if _ibufw and _h_w.diagnostic_fields:
                                for _f_w, _dt_w in _h_w.diagnostic_fields:
                                    _per_chunk_w = [_d[_f_w] for _d in _ibufw if _f_w in _d]
                                    if not _per_chunk_w:
                                        continue
                                    _joined_w = jnp.concatenate(_per_chunk_w, axis=0)
                                    if _dt_w == "bool":
                                        _wb[f"posterior/{_name_w}/n_{_f_w}"] = int(jnp.sum(_joined_w.astype(jnp.int32)))
                                    else:
                                        _wb[f"posterior/{_name_w}/mean_{_f_w}"] = float(jnp.nanmean(_joined_w))
                        _bay_step = _epoch_counter - 1
                        wandb_log(_wb, step=_bay_step)
                        wandb_commit(_bay_step)
                        if (not _wandb_nan_alerted) and not np.isfinite(_total_np):
                            wandb_alert(
                                "NaN/Inf loss detected",
                                f"total_loss became {_total_np} at epoch {_bay_step}",
                                level="ERROR",
                            )
                            _wandb_nan_alerted = True

                # Stop the profile window opened above.
                if _profile_active:
                    _profile_ctx.__exit__(None, None, None)
                    _profile_active = False
                    _profile_ctx = nullcontext()

            for outer_epoch in range(0 if _fastpath_enabled else n_outer):
                if (not _profile_active) and _profile_steps > 0 and outer_epoch == _profile_start:
                    _profile_ctx = jax.profiler.trace(f"{self.log.path}/traces", create_perfetto_trace=True)
                    _profile_ctx.__enter__()
                    _profile_active = True

                epoch = outer_epoch * inner_steps  # first epoch of this outer step
                _step_t0 = time.perf_counter()

                # --- adaptive host-side resampling at outer-step boundaries ---
                # counted across solve() calls, as the learning-rate schedules count (`base_epoch`)
                rs_epoch = self._total_epochs + epoch
                if has_resampling and strategies:
                    due = [(tag, strat) for tag, strat in strategies.items() if strat.should_resample(rs_epoch)]
                    if due:
                        full_models = eqx.combine(trainable, frozen_arrays, static)
                        full_models = _paramax.unwrap(full_models)

                        # Only compute residuals when at least one due strategy
                        # actually consumes them. Skipping avoids an expensive
                        # un-jit'd forward pass for residual-agnostic strategies
                        # (e.g. RandomResampling) where the residuals would be
                        # ignored anyway.
                        if any(s.needs_residuals for _, s in due):
                            # Pin both operands to the default device (the GPU
                            # under JAX_PLATFORMS=cuda,cpu) so the residual
                            # forward pass has consistent device placement.
                            #
                            # Why: ``compiled_resample_constraints_fn`` is not
                            # ``jax.jit``'d with explicit ``in_shardings``, so
                            # JAX can't reconcile mesh-sharded model params
                            # (NamedSharding from the training-step jit setup,
                            # which becomes ARG_SHARDING inside the resample
                            # function's internal vmap) with the CPU-resident
                            # context arrays — the MLP matmul errors out.
                            #
                            # Cost: the model ``device_put`` is a metadata-only
                            # resharding (NamedSharding→SingleDeviceSharding)
                            # when the mesh is a single device; the context
                            # ``device_put`` moves CPU→GPU but only fires on
                            # resample epochs, and the transferred slice is
                            # small (one (B, T, N, D) per resample-relevant
                            # tag). For the Monte-Carlo auto-default path
                            # (RandomResampling, needs_residuals=False) this
                            # branch is skipped entirely.
                            _resample_dev = jax.devices()[0]
                            _models_local = jax.device_put(full_models, _resample_dev)
                            _ctx_local = jax.device_put(full_context, _resample_dev)
                            residuals_all = self.compiled_resample_constraints_fn(
                                _models_local,
                                _ctx_local,
                                batchsize=None,
                                key=self.rng,
                                min_consecutive=min_consecutive,
                            )
                        else:
                            residuals_all = None

                        updated = False
                        for tag, strategy in due:
                            tag_points = full_context.get(tag, None)
                            if tag_points is None:
                                self.log.warning(f"Resampling skipped for tag '{tag}': tag not found in context")
                                continue

                            if _is_lazy_source(tag_points):
                                raise ValueError(
                                    f"Adaptive resampling asked to rewrite tag '{tag}', which was attached as a "
                                    f"lazy {type(tag_points).__name__}. Resampling replaces the whole point set "
                                    "each round, which a streamed source cannot represent. Resample a different "
                                    "tag, or attach this one eagerly."
                                )

                            if not hasattr(tag_points, "ndim") or tag_points.ndim != 4:
                                self.log.warning(
                                    f"Resampling skipped for tag '{tag}': expected 4-D point array (B, T, N, D), "
                                    f"got shape {tuple(getattr(tag_points, 'shape', '?'))}"
                                )
                                continue

                            # Spatial slice: coordinates are identical across timesteps.
                            T = tag_points.shape[1]
                            points_bn = jnp.asarray(tag_points[:, 0, :, :])
                            n_batch, n_points = points_bn.shape[0], points_bn.shape[1]

                            if strategy.needs_residuals:
                                idxs = tag_to_constraint_indices.get(tag, [])
                                if not idxs:
                                    self.log.warning(
                                        f"Resampling skipped for tag '{tag}': no constraints associated with this tag"
                                    )
                                    continue

                                scored = []
                                for idx in idxs:
                                    collapsed = _collapse_residual_for_tag(residuals_all[idx], n_points, n_batch)
                                    if collapsed is not None:
                                        scored.append(collapsed)

                                if not scored:
                                    self.log.warning(
                                        f"Resampling skipped for tag '{tag}': no compatible pointwise residuals"
                                    )
                                    continue

                                # Normalize each constraint to [0, 1] then take per-point max.
                                stacked = jnp.stack(scored, axis=0)  # (C, B, N)
                                per_max = jnp.max(stacked, axis=-1, keepdims=True)  # (C, B, 1)
                                normalized = stacked / (per_max + 1e-12)
                                combined = jnp.max(normalized, axis=0)  # (B, N)
                            else:
                                # Strategy ignores residuals — pass a zero placeholder.
                                combined = jnp.zeros((n_batch, n_points))

                            # Draw candidates once — reused by every batch and for normals.
                            candidates_pts, candidates_nrms = self.domain.draw_candidates(tag)

                            # Resampling mixes host-side context arrays (potentially
                            # on CPU under JAX_PLATFORMS=cuda,cpu) with JAX-random
                            # outputs that land on the default device. Co-locate
                            # them so primitives like scatter don't error on the
                            # device mismatch.
                            _default_device = jax.devices()[0]
                            points_bn = jax.device_put(points_bn, _default_device)
                            combined = jax.device_put(combined, _default_device)

                            new_batches = []
                            for b in range(n_batch):
                                self.rng, rs_key = jax.random.split(self.rng)
                                b_key = jax.random.fold_in(rs_key, b)
                                new_batches.append(
                                    strategy.resample(
                                        points_bn[b],
                                        combined[b],
                                        self.domain,
                                        tag,
                                        rs_epoch,
                                        b_key,
                                        candidates=candidates_pts,
                                    )
                                )

                            new_points_bn = jnp.stack(new_batches, axis=0)
                            full_context[tag] = jnp.tile(new_points_bn[:, None, :, :], (1, T, 1, 1))
                            self.domain.context[tag] = np.asarray(full_context[tag])

                            # Update normals atomically when the candidate pool provides them.
                            normal_tag = f"n_{tag}"
                            if normal_tag in full_context and candidates_pts is not None and candidates_nrms is not None:
                                # Same co-location as the points above, and for the same reason: these three
                                # come from host-side context, so under a CPU+GPU build they land on CPU while
                                # `nearest` below is computed from the already-relocated points and lands on
                                # the default device. The gather then sees one argument per platform and JAX
                                # refuses it outright -- a GPU-only failure, invisible to a CPU-only CI.
                                cand_pts_j = jax.device_put(jnp.array(candidates_pts), _default_device)  # (N_pool, D)
                                cand_nrm_j = jax.device_put(jnp.array(candidates_nrms), _default_device)  # (N_pool, D)
                                prev_nrm_bn = jax.device_put(jnp.array(full_context[normal_tag])[:, 0], _default_device)
                                new_nrm_batches = []
                                for b in range(n_batch):
                                    # A strategy returns a MIX: points freshly drawn from the pool, and
                                    # points RETAINED from the previous set. Look both up together, so every
                                    # returned point has an exact match and keeps its own normal.
                                    #
                                    # Searching the pool alone is only correct when the pool is frozen (a
                                    # meshed domain, where the retained points are nodes and so are in it).
                                    # A mesh-free domain redraws the pool every event, so a retained point is
                                    # in it only by accident and would snap to whichever pool point is
                                    # nearest -- measured 3e-3 on a circular hole, and a full 90° across an
                                    # edge of a box, where the nearest sample sits on the adjoining face.
                                    ref_pts = jnp.concatenate([points_bn[b], cand_pts_j], axis=0)
                                    ref_nrm = jnp.concatenate([prev_nrm_bn[b], cand_nrm_j], axis=0)
                                    diffs = new_points_bn[b, :, None, :] - ref_pts[None, :, :]
                                    nearest = jnp.argmin(jnp.sum(diffs**2, axis=-1), axis=-1)
                                    new_nrm_batches.append(ref_nrm[nearest])
                                new_nrms_bn = jnp.stack(new_nrm_batches, axis=0)  # (B, N, D)
                                full_context[normal_tag] = jnp.tile(new_nrms_bn[:, None, :, :], (1, T, 1, 1))
                                self.domain.context[normal_tag] = np.asarray(full_context[normal_tag])
                            strategy.update_epoch(rs_epoch)
                            self.log.info(f"Resampled {tag} points (epoch {rs_epoch + 1})")
                            updated = True

                        if updated:
                            # Keep canonical domain_data in sync with updated points.
                            self.domain_data = self.prepare_domain_data(self.domain)
                            full_context = self.domain_data.context

                            host_context_new, on_device_context_new, total_samples = _rebuild_runtime_contexts(
                                full_context,
                                offload_data,
                                n_devices,
                                total_samples if offload_data else 0,
                            )
                            if offload_data:
                                host_context = host_context_new
                            else:
                                on_device_context = on_device_context_new

                # --- prepare context and step ---
                if _use_substeps:
                    # Each substep: own compiled function, own optimizer state.
                    # `trainable` is shared and passes between substeps so a
                    # later substep sees the freshly updated params from earlier ones.
                    if offload_data:
                        if host_context is None:
                            raise RuntimeError("offload_data=True but host_context is not available")
                        indices = rng_np.choice(total_samples, batchsize, replace=False)
                        context = self._host_batch(host_context, indices)
                    else:
                        context = on_device_context

                    _last_total = None
                    _last_indiv = None
                    _last_bay_info: Dict[str, Dict[str, jnp.ndarray]] = {}
                    for _si, _jit_step_i in enumerate(_substep_jit_steps):
                        _n_steps_i = _substep_n_steps_list[_si]
                        for _ in range(_n_steps_i):
                            (
                                trainable,
                                _substep_opt_states_list[_si],
                                self.rng,
                                _,
                                _last_total,
                                _last_indiv,
                                _last_bay_info,
                            ) = _jit_step_i(
                                trainable,
                                _substep_opt_states_list[_si],
                                self.rng,
                                context,
                                jax.device_put(jnp.int32(_global_substep_counter), replicated),
                                _substep_prev_losses_list[_si],
                            )
                            _substep_prev_losses_list[_si] = _last_indiv
                            _global_substep_counter += 1
                    # Make the final substep's per-handle info visible
                    # to the post-step buffer block.  Substeps without a
                    # Bayesian update simply yield an empty dict.
                    _step_bayesian_info = _last_bay_info

                    # Representative metrics from the final substep
                    total_loss = _last_total
                    individual_losses = _last_indiv
                    epoch_jnp = epoch_jnp + jnp.asarray(1, dtype=epoch_jnp.dtype)
                elif _use_accumulation:
                    # Gradient accumulation: N micro-batch forward/backward
                    # passes, then one averaged optimizer update.
                    _acc_grads = None
                    _acc_total = 0.0
                    _acc_losses = jax.device_put(jnp.zeros(self.n_constraints), replicated)
                    _inv_accum = 1.0 / accumulation_steps

                    for _ai in range(accumulation_steps):
                        # Each micro-batch gets a fresh random sample
                        if offload_data:
                            if host_context is None:
                                raise RuntimeError("offload_data=True but host_context is not available")
                            indices = rng_np.choice(total_samples, batchsize, replace=False)
                            micro_ctx = self._host_batch(host_context, indices)
                        else:
                            micro_ctx = on_device_context

                        _micro_grads, self.rng, _micro_loss, _micro_indiv = jit_grad(
                            trainable,
                            self.rng,
                            micro_ctx,
                        )

                        if _acc_grads is None:
                            _acc_grads = jax.tree_util.tree_map(lambda g: g * _inv_accum, _micro_grads)
                        else:
                            _acc_grads = jax.tree_util.tree_map(
                                lambda a, g: a + g * _inv_accum,
                                _acc_grads,
                                _micro_grads,
                            )
                        _acc_total = _acc_total + float(jax.device_get(_micro_loss)) * _inv_accum
                        _release_idle_solver_memory()
                        _acc_losses = _acc_losses + _micro_indiv * _inv_accum

                    # Apply on_before_update hooks to accumulated gradients.
                    if _has_before_update_hooks:
                        for _cb in callbacks:
                            if type(_cb).on_before_update is not _Callback.on_before_update:
                                _modified = _cb.on_before_update(
                                    grads=_acc_grads,
                                    trainable=trainable,
                                    context=micro_ctx,
                                    rng=self.rng,
                                    epoch=outer_epoch,
                                    total_loss=_acc_total,
                                    individual_losses=_acc_losses,
                                )
                                if _modified is not None:
                                    _acc_grads = _modified

                    # Single optimizer update with averaged gradients
                    trainable, opt_states = jit_apply(
                        trainable,
                        opt_states,
                        _acc_grads,
                        epoch_jnp,
                        prev_losses,
                    )
                    total_loss = jax.device_put(jnp.float32(_acc_total), replicated)
                    individual_losses = _acc_losses
                    epoch_jnp = epoch_jnp + jnp.asarray(1, dtype=epoch_jnp.dtype)
                    context = micro_ctx  # keep last micro-batch for tracker evaluation
                    # Accumulation + Bayesian is blocked at solve-start
                    # (see check around line 1885); the empty dict keeps
                    # the post-step buffer block uniform.
                    _step_bayesian_info: Dict[str, Dict[str, jnp.ndarray]] = {}
                else:
                    if offload_data:
                        if host_context is None:
                            raise RuntimeError("offload_data=True but host_context is not available")
                        indices = rng_np.choice(total_samples, batchsize, replace=False)
                        context = self._host_batch(host_context, indices)
                    else:
                        context = on_device_context

                    if _has_before_update_hooks:
                        # Split path: grad → on_before_update hooks → apply.
                        _hout = jit_hook_grad(trainable, self.rng, context)
                        _hgrads, self.rng, total_loss, individual_losses = _hout[:4]
                        _hjac = _hout[4] if len(_hout) > 4 else None
                        if _tracks_in_step:
                            _step_tracks = _hout[5]
                        _raise_if_step_not_finite(outer_epoch, total_loss, individual_losses, _hgrads, _hjac)
                        _release_idle_solver_memory()
                        for _cb in callbacks:
                            if type(_cb).on_before_update is not _Callback.on_before_update:
                                _extra = {"constraint_jacobian": _hjac} if (_cb is _jac_cb and _hjac is not None) else {}
                                _modified = _cb.on_before_update(
                                    grads=_hgrads,
                                    trainable=trainable,
                                    context=context,
                                    rng=self.rng,
                                    epoch=outer_epoch,
                                    total_loss=total_loss,
                                    individual_losses=individual_losses,
                                    **_extra,
                                )
                                if _modified is not None:
                                    _hgrads = _modified
                        _release_idle_solver_memory()  # a hook may have run programs of its own (MMA's Jacobian)
                        trainable, opt_states = jit_hook_apply(trainable, opt_states, _hgrads, epoch_jnp, prev_losses)
                        epoch_jnp = epoch_jnp + jnp.asarray(1, dtype=epoch_jnp.dtype)
                        _step_bayesian_info: Dict[str, Dict[str, jnp.ndarray]] = {}
                    else:
                        # --- step ---
                        (
                            trainable,
                            opt_states,
                            self.rng,
                            epoch_jnp,
                            total_loss,
                            individual_losses,
                            _step_bayesian_info,
                        ) = jit_step(
                            trainable,
                            opt_states,
                            self.rng,
                            context,
                            epoch_jnp,
                            prev_losses,
                        )
                        if _tracks_in_plain_step:
                            _step_tracks = _step_bayesian_info.pop(_STEP_EXTRAS)

                if not _use_substeps:
                    prev_losses = individual_losses

                # --- collect Bayesian samples (post-warmup, thinned, capped at keep) ---
                # The per-chain (K-leading) position lives on ``opt_states[_bk]``
                # — either the state itself (SG-MCMC) or ``.position``
                # (HMC-family). ``trainable[_lid]`` only carries a chain-0
                # representative, so we read from opt_states here.
                if bayesian_handles:
                    for _bk, _handle in bayesian_handles.items():
                        # VI handles skip per-step collection — proper
                        # posterior samples are drawn from the fitted
                        # variational state in the post-solve block.
                        if _handle.kind == "vi":
                            continue
                        _idx = outer_epoch
                        if _idx < _handle.warmup:
                            continue
                        _post = _idx - _handle.warmup
                        if _post % _handle.thin != 0:
                            continue
                        _buf = _bayesian_buffers[_bk]
                        if len(_buf) >= _handle.keep:
                            continue
                        _lid_int = _lid_of(_bk)
                        _state_for_sample = opt_states[_bk]
                        if _handle.param_mask is not None:
                            # Masked Bayesian.  The kernel state holds the
                            # masked subset (K-leading for K>1); the unmasked
                            # complement lives in trainable[lid].  Reassemble
                            # per chain so the buffer carries full pytrees.
                            _masked_pos = (
                                _state_for_sample if _handle.kind == "grad_estimator" else _state_for_sample.position
                            )
                            _unmasked = eqx.filter(trainable[_lid_int], _handle.param_mask, inverse=True)
                            if _handle.num_chains == 1:
                                _pos_K = eqx.combine(_masked_pos, _unmasked)
                            else:
                                _pos_K = jax.vmap(lambda head_k, _u=_unmasked: eqx.combine(head_k, _u))(_masked_pos)
                        else:
                            _pos_K = _state_for_sample if _handle.kind == "grad_estimator" else _state_for_sample.position
                        # Detach from buffer donation: a jnp.copy of every
                        # array leaf gives us our own buffers that survive
                        # the next jit_step's donate_argnums.  We add a
                        # leading length-1 chunk axis so the slow-path
                        # ``(1, *param)`` entries concatenate uniformly
                        # with the MCMC-fastpath ``(chunk_keep, *param)``
                        # entries at flush time.
                        _sample = jax.tree_util.tree_map(
                            lambda x: jnp.copy(x)[None, ...] if isinstance(x, (jnp.ndarray, jax.Array)) else x,
                            _pos_K,
                        )
                        _buf.append(_sample)
                        # Mirror sample collection: capture per-step
                        # blackjax info at the same cadence so element
                        # i of both buffers corresponds to the same
                        # outer epoch.  ``_step_bayesian_info`` carries
                        # the per-handle dict from this step's
                        # jit_step return; entries with empty diagnostic
                        # schemas (SG-MCMC) contribute an empty dict.
                        _info_dict = _step_bayesian_info.get(_bk, {})
                        if _info_dict:
                            # Add the same (1, *) chunk axis used for samples.
                            # For K>1 the per-field arrays are already shape
                            # (K,); for K=1 they're scalars and ``[None, ...]``
                            # promotes them to (1,).
                            _info_chunk = {_f: jnp.copy(_v)[None, ...] for _f, _v in _info_dict.items()}
                            _bayesian_info_buffers[_bk].append(_info_chunk)

                # Stop profiling after the requested steady-state window.
                if _profile_active and outer_epoch + 1 >= _profile_stop:
                    _profile_ctx.__exit__(None, None, None)
                    _profile_active = False
                    _profile_ctx = nullcontext()

                # --- wandb: log every epoch ---
                displayed_epoch = epoch + inner_steps - 1
                if _wandb_run is not None:
                    _wb_losses, _wb_total = jax.device_get((individual_losses, total_loss))
                    # device_get above synchronises the accelerator, so the
                    # elapsed time since _step_t0 is the true wall-clock step
                    # time (dispatch + GPU execution).  Divide by inner_steps
                    # to get a per-epoch figure when gradient accumulation or
                    # multi-step modes fold several epochs into one outer step.
                    _step_ms = (time.perf_counter() - _step_t0) * 1e3 / inner_steps
                    _wb_metrics: dict = {
                        "total_loss": float(_wb_total),
                        "epoch": displayed_epoch,
                        "step_time_ms": _step_ms,
                    }
                    _cnames = getattr(self, "_constraint_names", [])
                    for _ci, _cl in enumerate(np.asarray(_wb_losses)):
                        _ckey = _cnames[_ci] if _ci < len(_cnames) and _cnames[_ci] else f"constraint_{_ci}"
                        _wb_metrics[_ckey] = float(_cl)
                    # Learning rates (one per model). _build_opt_chain wraps
                    # every optimizer with inject_hyperparams; for masked
                    # groups the inject state sits inside each MaskedState.
                    for _wk in sorted(opt_states.keys()):
                        _wst = opt_states[_wk]
                        try:
                            _lr = float(jax.device_get(_wst.hyperparams["learning_rate"]))
                        except (IndexError, KeyError, AttributeError, TypeError):
                            try:
                                _lr = float(jax.device_get(_wst[0].inner_state.hyperparams["learning_rate"]))
                            except (IndexError, KeyError, AttributeError, TypeError):
                                _lr = None
                        if _lr is not None:
                            _model_name = _wandb_model_names.get(_wk, _wk)
                            _wb_metrics[f"lr/{_model_name}"] = _lr
                    # Per-Bayesian-model chain stats: running posterior
                    # mean over all (K, N) collected draws so far, plus
                    # per-step blackjax diagnostics (running n_divergent,
                    # mean acceptance, mean energy for HMC family — these
                    # are the loudest convergence signals).
                    for _bk, _handle in bayesian_handles.items():
                        _lid_int = _lid_of(_bk)
                        _fm = flax_mods.get(_lid_int)
                        if _fm is None:
                            continue
                        _name = _fm.name or f"model{_lid_int}"
                        _buf = _bayesian_buffers.get(_bk, [])
                        if not _buf:
                            continue
                        # Stack the buffer once for the running mean — cheap
                        # because the buffer holds device arrays and we only
                        # hit this at print_rate cadence.  Each entry is
                        # already (K, *param); stack gives (N, K, *param).
                        _stacked = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *_buf)
                        _wb_metrics[f"posterior/{_name}/n_samples"] = len(_buf)
                        _wb_metrics[f"posterior/{_name}/n_chains"] = _handle.num_chains
                        if getattr(_fm, "_is_jno_scalar_parameter", False):
                            _stacked_v = _stacked.value  # (N, K, *param_shape)
                            _wb_metrics[f"posterior/{_name}/mean"] = float(jnp.mean(_stacked_v))
                        # Running diagnostics — one wandb key per field
                        # declared in the handle's diagnostic schema.
                        _ibuf = _bayesian_info_buffers.get(_bk, [])
                        if _ibuf and _handle.diagnostic_fields:
                            for _field_name, _dtype_tag in _handle.diagnostic_fields:
                                _per_chunk = [_d[_field_name] for _d in _ibuf if _field_name in _d]
                                if not _per_chunk:
                                    continue
                                _joined = jnp.concatenate(_per_chunk, axis=0)
                                if _dtype_tag == "bool":
                                    # is_divergent: report the running count.
                                    _wb_metrics[f"posterior/{_name}/n_{_field_name}"] = int(
                                        jnp.sum(_joined.astype(jnp.int32))
                                    )
                                else:
                                    _wb_metrics[f"posterior/{_name}/mean_{_field_name}"] = float(jnp.nanmean(_joined))

                    wandb_log(_wb_metrics, step=displayed_epoch)

                    # NaN / Inf alert (only fire once)
                    if not _wandb_nan_alerted and not np.isfinite(_wb_total):
                        wandb_alert(
                            "NaN/Inf loss detected",
                            f"total_loss became {_wb_total} at epoch {displayed_epoch}",
                            level="ERROR",
                        )
                        _wandb_nan_alerted = True

                # --- logging: sync only at print interval ---
                should_print = log is not False and ((outer_epoch % print_rate == 0) or (outer_epoch == n_outer - 1))
                if should_print:
                    losses_np, total_np_arr = jax.device_get((individual_losses, total_loss))
                    losses_np = np.asarray(losses_np)
                    total_np = float(total_np_arr)

                    log_epochs.append(displayed_epoch)
                    log_losses.append(losses_np)
                    _lam_np = self._multipliers_now(trainable)
                    if _lam_np is not None:
                        log_multipliers.append(_lam_np)
                    log_total_loss.append(total_np)
                    log_timestamps.append(time.time())

                    # Trackers
                    track_stats_np = None
                    if has_trackers and any(outer_epoch % (max(1, intv // inner_steps)) == 0 for intv in tracker_intervals):
                        track_vals = _step_tracks if _tracks_ride else jit_track(trainable, context, self.rng)
                        track_stats_np = []
                        for _v, _rfn in zip(jax.device_get(track_vals), self._tracker_reduce_fns):
                            _arr = np.asarray(_v)
                            if _rfn is not None:
                                _arr = np.asarray(_rfn(_arr))
                            track_stats_np.append(_arr)
                        log_track_stats.append(track_stats_np)
                        # Log trackers to wandb
                        if _wandb_run is not None:
                            _wb_track = {}
                            _tnames = getattr(self, "_tracker_names", [])
                            for _ti, _tv in enumerate(track_stats_np):
                                _tkey = _tnames[_ti] if _ti < len(_tnames) and _tnames[_ti] else f"tracker_{_ti}"
                                _wb_track[_tkey] = float(np.mean(_tv))
                            wandb_log(_wb_track, step=displayed_epoch)

                    # Progress line
                    _cn_log = getattr(self, "_constraint_names", [])
                    _tn_log = getattr(self, "_tracker_names", [])
                    loss_strs = " | ".join(
                        f"{(_cn_log[i] if i < len(_cn_log) and _cn_log[i] else f'C{i}')}: {float(v):>10.4e}"
                        for i, v in enumerate(losses_np)
                    )
                    if _lam_np is not None:
                        # The Lagrange multiplier of each constraint row that has one (MMA's dual, or
                        # an `.auglag()` multiplier): how much the objective would drop per unit of
                        # slack in that bound, and zero for an inactive inequality.
                        loss_strs += "".join(
                            f" | λ[{_cn_log[i] if i < len(_cn_log) and _cn_log[i] else f'C{i}'}]: {float(lv):>10.4e}"
                            for i, lv in zip(self._inequality_idx, _lam_np)
                            if np.isfinite(lv)
                        )
                    if track_stats_np is not None:
                        track_strs = " | ".join(
                            f"{(_tn_log[i] if i < len(_tn_log) and _tn_log[i] else f'T{i}')}: {float(v):>10.4e}"
                            if v.ndim == 0
                            else f"{(_tn_log[i] if i < len(_tn_log) and _tn_log[i] else f'T{i}')}: shape={v.shape} mean={float(np.mean(v)):.4e}"
                            for i, v in enumerate(track_stats_np)
                        )
                        _say(
                            f"Epoch {displayed_epoch:>6}/{epochs}| L:{float(total_np):>10.4e} | {loss_strs} | {track_strs}"
                        )
                    else:
                        _say(f"Epoch {displayed_epoch:>6}/{epochs}| L:{float(total_np):>10.4e} | {loss_strs}")

                # --- callbacks ---
                if callbacks:
                    cb_info = {
                        "epoch": epoch + inner_steps - 1,
                        "trainable": trainable,
                        "opt_states": opt_states,
                        "rng": self.rng,
                        "total_loss": total_loss,
                        "individual_losses": individual_losses,
                        "log": self.log,
                        "context": context,
                    }
                    _stop_requested = False
                    for cb in callbacks:
                        if cb.on_epoch_end(**cb_info):
                            _stop_requested = True
                    if _stop_requested:
                        _epochs_run = epoch + inner_steps
                        break

                # Commit the W&B row for this step.  When step= is passed to
                # wandb.log(), W&B buffers the row and only flushes it when a
                # higher step is seen.  Without an explicit commit the current
                # epoch's metrics are invisible until the next epoch starts,
                # and the very last epoch's metrics are never uploaded at all.
                wandb_commit(displayed_epoch)

            if _profile_active:
                _profile_ctx.__exit__(None, None, None)

            et = time.time()

            gc.enable()  # restore GC after training loop

            # ── 9. Reconstruct models ──
            trained_models = eqx.combine(trainable, frozen_arrays, static)

            # Merge LoRA if requested
            for lid, fm in flax_mods.items():
                if fm._lora_config is not None:
                    trained_models[lid] = _merge_lora(trained_models[lid])
                    self.log.info(f"LoRA merged for model {lid}")

            self.models = trained_models

            # ── 9b. Sync Model.module refs with trained weights ──
            # The expression tree (self.constraints / self.all_ops) holds
            # Model objects whose .module still points to the
            # *pre-training* arrays.  Buffer donation deletes those
            # arrays, so pickling the expression tree would fail.
            # Update every Model to point at the trained model.
            for lid, fm in flax_mods.items():
                fm.module = trained_models[lid]
            # ...and that sync IS the core reading the module again, so it is not a swap behind
            # the core's back -- record it, or every eval after a solve would be refused.
            self._module_refs.update({lid: fm.module for lid, fm in flax_mods.items()})

            # ── 9c. Flush Bayesian sample buffers (Pattern D + E aware) ──
            #
            # Group handles by layer.  For each layer:
            #
            #   * **MCMC-only**, single group — chain is the buffer's
            #     concatenation reshaped to ``(K, N, *full)``.
            #   * **MCMC-only**, multi-group (Pattern D) — use the LAST
            #     handle's buffer (by sort order); it captures
            #     ``trainable[lid]`` AFTER all groups' kernels fired in
            #     the epoch, so it has every group's updates.
            #   * **Mixed VI + MCMC** (Pattern E) — use the LAST MCMC
            #     handle's buffer as the base chain, then splice each
            #     VI handle's i.i.d. draws (from its fitted q) at the
            #     VI mask's leaves.  Strict-matching (enforced at solve
            #     start) guarantees ``keep == posterior_draws``.
            #   * **VI-only** — build the chain entirely from VI draws,
            #     using the first VI handle's samples as the base and
            #     splicing additional VI handles at their masks.
            from collections import defaultdict as _defaultdict

            _handles_by_lid: dict = _defaultdict(list)
            for _bk in sorted(bayesian_handles.keys()):
                _handles_by_lid[_lid_of(_bk)].append((_bk, bayesian_handles[_bk]))

            def _splice_vi_into_chain(base_chain, vi_samples, vi_mask):
                """Replace ``vi_mask``-True leaves in ``base_chain`` (shape
                ``(K, N, *full)``) with values from ``vi_samples`` (shape
                ``(N, *masked)``).  ``vi_samples`` is broadcast across the
                K axis."""

                def _per_n(base_n, vi_n):
                    return eqx.combine(vi_n, eqx.filter(base_n, vi_mask, inverse=True))

                def _per_k(base_kn):
                    return jax.vmap(_per_n)(base_kn, vi_samples)

                return jax.vmap(_per_k)(base_chain)

            for _lid_int, _layer_handles in _handles_by_lid.items():
                _fm = flax_mods.get(_lid_int)
                if _fm is None:
                    continue

                _mcmc_entries = [(bk, h) for bk, h in _layer_handles if h.kind != "vi"]
                _vi_entries = [(bk, h) for bk, h in _layer_handles if h.kind == "vi"]

                base_chain = None

                # Step 1: build base chain from MCMC buffers (last handle wins
                # for Pattern D — its buffer has all groups' updates).
                if _mcmc_entries:
                    _base_bk, _base_h = _mcmc_entries[-1]
                    _buf = _bayesian_buffers[_base_bk]
                    if len(_buf) == 0:
                        _fm._posterior_samples_pytree = None
                        _fm._posterior_diagnostics = None
                        continue
                    _K_flush = _base_h.num_chains
                    joined = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=0), *_buf)
                    if _K_flush == 1:
                        base_chain = jax.tree_util.tree_map(lambda x: x[None, ...], joined)
                    else:
                        base_chain = jax.tree_util.tree_map(lambda x: jnp.swapaxes(x, 0, 1), joined)

                # Step 2: VI splicing (Pattern E) or VI-only chain build.
                for _vi_bk, _vi_h in _vi_entries:
                    self.rng, _vi_draw_key = jax.random.split(self.rng)
                    _samples = jno_bayesian.vi_sample(
                        _vi_h, opt_states[_vi_bk], _vi_draw_key, _vi_h.vi_posterior_draws
                    )  # (N, *masked or *full)
                    if base_chain is None:
                        # VI-only layer or first VI in a VI-only layer.
                        if _vi_h.param_mask is not None:
                            _unmasked = eqx.filter(trainable[_lid_int], _vi_h.param_mask, inverse=True)
                            _samples = jax.vmap(lambda p: eqx.combine(p, _unmasked))(_samples)
                        base_chain = jax.tree_util.tree_map(lambda x: x[None, ...], _samples)
                    else:
                        if _vi_h.param_mask is None:
                            # Non-masked VI in a multi-group layer doesn't
                            # really make sense (the VI's variational
                            # parameters cover the whole pytree); skip
                            # splicing and trust the MCMC chain.
                            continue
                        base_chain = _splice_vi_into_chain(base_chain, _samples, _vi_h.param_mask)

                _fm._posterior_samples_pytree = base_chain

                # Aggregate per-step info into ``_posterior_diagnostics``.
                # Use the same "last MCMC handle wins" convention as the
                # base_chain above so Pattern D / E surface the most
                # recent kernel's diagnostics.  VI handles have empty
                # diagnostic_fields and contribute nothing.
                _diag: dict[str, jnp.ndarray] = {}
                if _mcmc_entries:
                    _diag_bk, _diag_h = _mcmc_entries[-1]
                    _ibuf = _bayesian_info_buffers.get(_diag_bk, [])
                    if _ibuf and _diag_h.diagnostic_fields:
                        # Each entry in _ibuf is a dict {field: array}.
                        # Slow path: array is shape (1,) (K=1) or (1, K)
                        # (K>1).  Fastpath: (chunk_keep,) or (chunk_keep, K).
                        # Concatenate along axis 0, then reshape to (K, N).
                        for _field_name, _ in _diag_h.diagnostic_fields:
                            _per_chunk = [_d[_field_name] for _d in _ibuf if _field_name in _d]
                            if not _per_chunk:
                                continue
                            _joined = jnp.concatenate(_per_chunk, axis=0)
                            # _joined: (N,) for K=1 or (N, K) for K>1.
                            # Reshape to canonical (K, N).
                            if _diag_h.num_chains == 1:
                                _diag[_field_name] = _joined[None, :]
                            else:
                                _diag[_field_name] = jnp.swapaxes(_joined, 0, 1)
                _fm._posterior_diagnostics = _diag if _diag else None

            # ── 10. Build log dict ──
            logs = {
                "epoch": np.array(log_epochs),
                "total_loss": np.array(log_total_loss),
                "losses": np.stack(log_losses) if log_losses else np.array([]),
                "timestamps": np.array(log_timestamps),
                "training_time": et - st,
                "trainable_params": n_trainable_params,
                "frozen_params": n_frozen_params,
                "total_params": n_total_params,
                "lora_params": n_lora_params_total,
            }
            if log_multipliers:
                # (logged epochs, constraint rows), columns in the order of `_inequality_idx`; NaN
                # where a row has no multiplier yet (MMA's before its first step).
                logs["multipliers"] = np.stack(log_multipliers)
            if log_track_stats:
                _all_scalar = all(v.ndim == 0 for row in log_track_stats for v in row)
                logs["track_stats"] = np.array(log_track_stats) if _all_scalar else log_track_stats
            self.training_logs.append(logs)
            _t = int(logs["training_time"])
            self.log.info(f"Training took {_t // 3600}h {(_t % 3600) // 60}m {_t % 60}s")

            # ── 10a. Solve-end posterior diagnostics summary ──
            # One log line per Bayesian model whose kernel surfaced
            # blackjax info (NUTS/HMC/MALA — SG-MCMC and VI omitted
            # because their kernel API has no info object).  Loud by
            # design: the line names the divergent fraction, mean
            # acceptance, and mean energy so users see whether the
            # sampler is healthy without having to inspect
            # ``model.posterior_diagnostics`` manually.
            for _lid_int, _fm in flax_mods.items():
                _diag_d = getattr(_fm, "_posterior_diagnostics", None)
                if not _diag_d:
                    continue
                _name_d = _fm.name or f"model{_lid_int}"
                _parts: list[str] = []
                _total_samples = None
                if "is_divergent" in _diag_d:
                    _div = _diag_d["is_divergent"]
                    _total_samples = int(_div.size)
                    _n_div = int(jnp.sum(_div.astype(jnp.int32)))
                    _pct = (100.0 * _n_div / _total_samples) if _total_samples else 0.0
                    _parts.append(f"{_n_div}/{_total_samples} divergent ({_pct:.2f}%)")
                if "acceptance_rate" in _diag_d:
                    _parts.append(f"mean_accept={float(jnp.nanmean(_diag_d['acceptance_rate'])):.3f}")
                if "energy" in _diag_d:
                    _parts.append(f"mean_energy={float(jnp.nanmean(_diag_d['energy'])):.3g}")
                if _parts:
                    self.log.info(f"Model '{_name_d}': " + ", ".join(_parts))

            # --- wandb: log training summary ---
            if _wandb_run is not None:
                _wandb_run.summary.update(
                    {
                        "training_time": logs["training_time"],
                        "final_total_loss": float(log_total_loss[-1]) if log_total_loss else None,
                    }
                )
                wandb_log_model(self)

        self._total_epochs += _epochs_run
        if _compile_mark is not None:
            _spent = _COMPILE_SECONDS[0] - _compile_mark
            if _spent > RECOMPILE_REPORT_SECONDS:
                self.log.warning(
                    f"jno.core.solve: this solve reused its compiled step, yet {_spent:.1f} s went into tracing and "
                    "compiling other programs again -- a program made anew per solve (a function jitted inside it) "
                    "instead of once with the step. JAX_LOG_COMPILES=1 names them."
                )
        # Hand the optimizer states to the next solve() so schedules continue across the call.
        self._opt_states = opt_states

        # --- callbacks: on_training_end ---
        if callbacks:
            for cb in callbacks:
                cb.on_training_end()

        return statistics(self.training_logs)

    def restore_checkpoint(self, directory: str, step: Optional[int] = None):
        """Restore model parameters and optimizer state from an Orbax checkpoint.

        Reads checkpoint metadata (epoch counter) immediately and schedules
        a full weight restore for the next :meth:`solve` call.  The actual
        array restore is deferred because Orbax needs the live Equinox /
        Optax tree structures as a target, and those are only available
        inside ``solve()`` after the three-way partition and optimizer
        initialisation.

        Args:
            directory: Path to the checkpoint directory written by
                :class:`~jno.utils.callbacks.CheckpointCallback`.
            step: Checkpoint step to restore.  ``None`` (default)
                restores the latest available checkpoint.

        Returns:
            self, for chaining.
        """
        try:
            import orbax.checkpoint as ocp
        except ImportError as exc:
            raise ImportError(
                "orbax-checkpoint is required for restore_checkpoint(). Install it with:  pip install orbax-checkpoint"
            ) from exc

        manager = ocp.CheckpointManager(
            os.path.abspath(directory),
            options=ocp.CheckpointManagerOptions(read_only=True),
        )
        if step is None:
            step = manager.latest_step()
        if step is None:
            raise FileNotFoundError(f"No checkpoints found in {directory}")

        # Read only metadata so we can set the epoch counter now.
        restored = manager.restore(
            step,
            args=ocp.args.Composite(
                metadata=ocp.args.JsonRestore(),
            ),
        )
        metadata = restored.metadata

        if metadata is not None and "epoch" in metadata:
            self._total_epochs = int(metadata["epoch"])

        self.log.info(f"Restored checkpoint from {directory} at step {step}")
        manager.close()

        # Defer actual weight / opt-state restore to solve(), where the
        # correct Equinox and Optax tree structures are available.
        self._resume_from = os.path.abspath(directory)
        self._resume_step = step
        return self

    @property
    def _unwrapped_models(self):
        """Models with all paramax wrappers resolved — safe for inference / shape queries."""
        return _paramax.unwrap(self.models)

    def _check_modules_unchanged(self):
        """Refuse to evaluate against a module that was replaced after this core last read it.

        ``jno.core(...)`` reads ``layer.module`` once, through ``build_single_layer_params``, and
        keeps its own copy — ``solve()`` writes that copy and syncs it back onto the module, so
        the two agree until someone swaps the module themselves. The eager idiom

            g.model.module = eqx.tree_at(lambda m: m.value, g.model.module, jnp.asarray(vals))

        is such a swap. A bare ``jno.fem([...]).solve()`` honours it, because it reads the module
        at solve time; a core does not, and the sweep it is meant to drive read the same number at
        every value.

        Reading the module live *here* is not the fix, because it would only patch ``eval``:
        ``self.models`` — what training starts from and what every other read uses — would still
        hold the old value, so eval and solve would disagree about the same parameter. It would
        also skip the build the module goes through on the way in (pretrained weights, a callable
        initializer, an ``_initialize_mask``, a dtype cast, sharding)."""
        stale = []
        refs = getattr(self, "_module_refs", {})
        for lid, layer in self._collect_flax_modules().items():
            if lid not in refs:
                continue
            if layer.module is not refs[lid]:
                stale.append(getattr(layer, "name", None) or f"layer {lid}")
        if not stale:
            return
        raise RuntimeError(
            f"crux.eval: {', '.join(map(str, stale))} was given a new module after this core was built, "
            "and the core evaluates its own copy — the new value would be ignored and you would read the "
            "value at construction. Set the value BEFORE `jno.core(...)` (build one core per value to "
            "sweep), or drive the sweep through the eager `jno.fem([...]).solve()` / `jno.fdm([...]).solve()` "
            "path, which reads the module at solve time."
        )

    def _build_shape_context(self, min_consecutive: Optional[int] = 1) -> dict:
        """Build a single-sample runtime context for shape tracing.

        The compiled expression uses ``vmap(B) → scan(T) → eval(...)``.
        This method strips B and keeps a temporal window of size
        ``min_consecutive`` (clamped to available T), or full T when
        ``min_consecutive`` is ``None``, so shape tracing mirrors
        what the evaluator receives at runtime.

        Returns a plain dict mapping tag → array.
        """
        t_total = 1
        if "__time__" in self.domain_data.context:
            _t_arr = jnp.asarray(self.domain_data.context["__time__"])
            if _t_arr.ndim >= 1:
                t_total = int(_t_arr.shape[0])
        if min_consecutive is None:
            w_global = t_total
        else:
            w_global = max(1, min(int(min_consecutive), t_total))

        ctx_single = {}
        for tag, arr in self.domain_data.context.items():
            arr = jnp.asarray(arr)
            if tag == "__time__":
                # (T, 1) → (W, 1) or scalar-step (1,)
                w = max(1, min(w_global, int(arr.shape[0]) if arr.ndim >= 1 else 1))
                ctx_single[tag] = arr[:w] if w > 1 else arr[0]
            elif arr.ndim >= 3:
                # (B, T, ...) → strip batch and keep a W-step temporal window.
                # Covers (B,T,N,D), (B,T,H,W,C), (B,T,1,H,W,C), etc.
                t_steps = int(arr.shape[1])
                # If tensor stores only one step (e.g. initial condition),
                # mirror runtime behavior and broadcast it to the global window.
                if t_steps == 1 and w_global > 1:
                    ctx_single[tag] = jnp.broadcast_to(arr[0, 0], (w_global, *arr.shape[2:]))
                else:
                    w = max(1, min(w_global, t_steps))
                    ctx_single[tag] = arr[0, :w] if w > 1 else arr[0, 0]
            elif arr.ndim == 2:
                # (B, F) parametric → (F,)
                ctx_single[tag] = arr[0]
            else:
                ctx_single[tag] = arr
        return ctx_single

    def sweep(
        self,
        space: ArchSpace,
        optimizer: Union[str, type, None] = None,
        budget: int = 0,
        devices: Union[None, int, str, List[int], DeviceConfig] = None,
    ) -> "statistics":
        """Run architecture and hyperparameter search with optional parallelism.

        Args:
            space: ArchSpace defining the search space (architecture + training params)
            optimizer: Nevergrad optimizer name (e.g., "NGOpt", "OnePlusOne", "CMA"),
                class, or None for exhaustive grid search
            budget: Number of configurations to try (ignored for grid search)
            devices: Device specification for parallel execution:
                - None: auto-detect and use all available devices
                - int: use this many devices
                - str: device type ("gpu", "cpu", "tpu")
                - List[int]: specific device indices to use
                - DeviceConfig: explicit device configuration

        Returns:
            Training statistics from the best configuration
        """
        tuner = Tuner(self)
        stats = tuner.sweep(space, optimizer, budget, devices)
        return stats

    def _find_tunable_modules(self):
        """Collect unique TunableModule instances from constraints/trackers."""
        modules = []
        seen = set()

        def visit(node):
            if isinstance(node, TunableModule):
                if id(node) not in seen:
                    seen.add(id(node))
                    modules.append(node)
            elif isinstance(node, TunableModuleCall):
                tm = node.model
                if id(tm) not in seen:
                    seen.add(id(tm))
                    modules.append(tm)
                for arg in node.args:
                    if isinstance(arg, Placeholder):
                        visit(arg)
            elif isinstance(node, Choice):
                for opt in node.options:
                    if isinstance(opt, Placeholder):
                        visit(opt)
            elif isinstance(node, BinaryOp):
                visit(node.left)
                visit(node.right)
            elif isinstance(node, FunctionCall):
                for arg in node.args:
                    if isinstance(arg, Placeholder):
                        visit(arg)
            elif isinstance(node, OperationDef):
                visit(node.expr)
            elif isinstance(node, OperationCall):
                visit(node.operation.expr)
                for arg in node.args:
                    if isinstance(arg, Placeholder):
                        visit(arg)
            elif isinstance(node, (Hessian, Jacobian)):
                visit(node.target)
                for v in node.variables:
                    if isinstance(v, Placeholder):
                        visit(v)
            elif isinstance(node, Tracker):
                visit(node.expr)

        for expr in getattr(self, "_constraint_exprs", []):
            visit(expr)
        for expr in getattr(self, "_tracker_exprs", []):
            visit(expr)

        return modules

    def _find_choice_nodes(self):
        """Collect unique Choice nodes from constraints/trackers."""
        choices = []
        seen = set()

        def visit(node):
            if isinstance(node, Choice):
                if id(node) not in seen:
                    seen.add(id(node))
                    choices.append(node)
                for opt in node.options:
                    if isinstance(opt, Placeholder):
                        visit(opt)
            elif isinstance(node, TunableModuleCall):
                for arg in node.args:
                    if isinstance(arg, Placeholder):
                        visit(arg)
            elif isinstance(node, BinaryOp):
                visit(node.left)
                visit(node.right)
            elif isinstance(node, FunctionCall):
                for arg in node.args:
                    if isinstance(arg, Placeholder):
                        visit(arg)
            elif isinstance(node, OperationDef):
                visit(node.expr)
            elif isinstance(node, OperationCall):
                visit(node.operation.expr)
                for arg in node.args:
                    if isinstance(arg, Placeholder):
                        visit(arg)
            elif isinstance(node, (Hessian, Jacobian)):
                visit(node.target)
                for v in node.variables:
                    if isinstance(v, Placeholder):
                        visit(v)
            elif isinstance(node, Tracker):
                visit(node.expr)

        for expr in getattr(self, "_constraint_exprs", []):
            visit(expr)
        for expr in getattr(self, "_tracker_exprs", []):
            visit(expr)

        return choices

    def _rebuild_watch(self):
        """The domains with a ``rebuild(when=...)`` whose condition reads this core's parameters."""
        from .domain.domain_class import _REBUILDING_DOMAINS

        if not _REBUILDING_DOMAINS:
            return []
        from ._fem import _walk

        # by the parameter OBJECTS: layer ids restart with every core, so an old domain's condition
        # could otherwise name this core's parameters
        ours = {id(m) for m in self._collect_flax_modules().values()}
        out = []
        for d in list(_REBUILDING_DOMAINS):
            when = d._rebuild_spec["when"]
            mine = {id(m.model) for m in _walk(when) if type(m).__name__ == "ModelCall"}
            if mine & ours:
                out.append(d)
        return out

    def _solve_rebuilding(self, watched, epochs, kw, callbacks):
        """:meth:`solve` in stretches that end where a watched domain's condition holds; between two,
        the domain is rebuilt at the current design. The optimizer state carries over (a second
        ``solve`` continues the first), unless a domain asked for ``keep_opt_state=False``."""
        watch = _RebuildWatch(watched)
        done, out = 0, None
        while done < epochs:
            watch.arm()
            self._in_rebuild_segment = True
            try:
                out = self.solve(epochs - done, callbacks=list(callbacks or []) + [watch], **kw)
            finally:
                self._in_rebuild_segment = False
            if not watch.fired:
                break  # the stretch ran to its end, or a user callback stopped it
            done += watch.epochs_run
            if done >= epochs:
                break  # it held on the last epoch: there is no training left to rebuild for
            n = sum(d._rebuild_at(watch.values) for d in watch.fired)
            self.__dict__.setdefault("_rebuild_epochs", []).append(self._total_epochs)
            self.log.info(
                f"rebuild after epoch {self._total_epochs}: `when` held on {len(watch.fired)} domain(s); the shape "
                f"is rebuilt at the current design with {n} solver(s), and training continues"
            )
            modules, fired = watch.modules, list(watch.fired)
            watch = _RebuildWatch(watched)  # its compiled conditions read the old discretisation
            still = watch.holding(modules)
            if still:
                raise RuntimeError(
                    f"domain.rebuild: `when` still holds on {len(still)} domain(s) just rebuilt at the current "
                    "design, so the next epoch would rebuild again, and again. A fresh discretisation "
                    "cannot satisfy this condition here: loosen it, or make the cells finer (a smaller "
                    "`size=` / `pitch=`) so the rebuilt cells meet it."
                )
            self._jit_program_cache = None
            self.__dict__.pop("_program_sets", None)  # they read the old discretisation
            self._eval_cache = weakref.WeakKeyDictionary()
            if self.domain in fired:
                self.domain_data = self.prepare_domain_data(self.domain)
            if not all(d._rebuild_spec["keep_opt_state"] for d in fired):
                self._opt_states = None
        return out

    def _resolve_starts(self, extra=()):
        """Set the value of every unset ``expr.start`` in the entries (and in ``extra``): ``expr`` evaluated now, all
        of them in one :meth:`eval`. Called at the first ``solve`` / ``eval``, so "the start" is the design the
        optimisation starts from; a value once set stays (also across a remesh: the start does not move). A
        ``.start`` inside another's expression is set first."""
        if getattr(self, "_resolving_starts", False):
            return
        found, seen = [], set()

        def walk(n):
            if id(n) in seen:
                return
            seen.add(id(n))
            if getattr(n, "_start_holder", None) is not None:
                if "value" not in n._start_holder:
                    found.append(n)
                return
            bound = getattr(n, "bound", None) if isinstance(n, Constraint) else None
            if isinstance(bound, Placeholder):  # a constraint's bound is no child: `jno.ge(fx, fx.min.start - tol)`
                walk(bound)
            for kind, _attr, val in _iter_placeholder_children(n):
                for c in val if kind == "list" else (val,):
                    if isinstance(c, Placeholder) or hasattr(c, "_start_holder"):
                        walk(c)

        for e in list(self.constraints) + list(extra):
            walk(e)
        pending = list(found)
        while pending:
            inner = []
            for n in pending:  # the starts inside a pending start's expression
                found.clear()
                seen.clear()
                walk(n._start_of)
                inner.append(bool(found))
            ready = [n for n, nested in zip(pending, inner) if not nested]
            if not ready:
                raise ValueError("jno.core: the `.start` values refer to each other in a cycle; none can be evaluated.")
            self._resolving_starts = True
            try:
                vals = self.eval([n._start_of for n in ready])
            finally:
                self._resolving_starts = False
            vals = vals if isinstance(vals, (list, tuple)) else [vals]
            for n, v in zip(ready, vals):
                v = jnp.asarray(v)
                n._start_holder["value"] = v.reshape(()) if v.size == 1 else v
            pending = [n for n in pending if "value" not in n._start_holder]

    def eval(
        self,
        operation: Union[List[BinaryOp], BinaryOp],
        domain: Optional[domain] = None,
        min_consecutive: Optional[int] = 1,
        key: Any = None,
        samples: str = "auto",
    ):
        """Evaluate an operation (or list of operations) on the current models.

        Args:
            operation: Expression(s) to evaluate.
            domain: Override the stored domain.
            min_consecutive: Consecutive-time-step window for time-dependent
                expressions.
            key: Optional PRNG key for stochastic ops.
            samples: How to handle Bayesian models in the dependency graph:

                * ``"auto"`` (default) — per expression: if any model it
                  depends on has ``posterior_samples`` set, ``vmap`` the
                  evaluator over the chain (output shape
                  ``(n_samples, *original_shape)``); otherwise evaluate at
                  the point value.
                * ``"chain"`` — force chain evaluation; raises if no Bayesian
                  model appears in any expression's dependency graph.
                * ``"point"`` — force point evaluation for every expression
                  (last sample for Bayesian models, trained value for optax
                  models).  Use for a quick look without paying the vmap cost.

                The default flips to chain automatically because a single
                last-sample evaluation of a nonlinear function of Bayesian
                weights is, in general, *not* a meaningful summary of the
                posterior (``f(mean(θ)) ≠ mean(f(θ))``).
        """

        # Accept typed semantic views (ScalarView, VectorView, ...) — unwrap
        # to the underlying Placeholder so callers can pass `grad_u.dot(n).integrate()`
        # (a ScalarView) directly to eval without `.expr` boilerplate.
        from .trace.views import _VIEW_TYPES as _eval_view_types

        def _unwrap_view(op):
            return op._expr if isinstance(op, _eval_view_types) else op

        if isinstance(operation, _eval_view_types) or isinstance(operation, Placeholder):
            operation = [_unwrap_view(operation)]
        else:
            operation = [_unwrap_view(op) for op in operation]
        self._resolve_starts(operation)  # an `expr.start` in what is evaluated, or in the entries

        if samples not in ("auto", "chain", "point"):
            raise ValueError(f"crux.eval(samples=...) expects 'auto' | 'chain' | 'point', got {samples!r}.")

        self._check_modules_unchanged()

        domain_data = self.domain_data if domain is None else self.prepare_domain_data(domain)
        _models = eqx.tree_inference(self._unwrapped_models)
        ctx = domain_data.context

        # After solve(), model weights carry NamedSharding from the training
        # mesh while context arrays are CPU-pinned by prepare_domain_data.
        # Passing mixed-device inputs to a plain filter_jit raises
        # "incompatible devices".  Normalise both to the default device so
        # the eval JIT sees a consistent, unsharded device set.
        _eval_dev = jax.devices()[0]
        _models = jax.device_put(_models, _eval_dev)
        ctx = jax.device_put(ctx, _eval_dev)

        def _point_eval(op):
            op_entry = self._eval_cache.get(op)
            if op_entry is None:
                self._eval_cache[op] = op_entry = {}
            if min_consecutive not in op_entry:
                # Same rewrite the training path gets, so an expression evaluated here
                # costs what it costs inside the loss. The cache stays keyed on the
                # caller's original object.
                raw_fn = TraceCompiler.compile_traced_expression(cse(fuse_laplacian(refuse_point_index(op))), self.all_ops)
                # Bake min_consecutive into the closure — it controls array shapes
                # inside the compiled function and must remain a static Python int
                # for XLA to reuse the compiled kernel across calls.
                op_entry[min_consecutive] = eqx.filter_jit(functools.partial(raw_fn, min_consecutive=min_consecutive))
            out = op_entry[min_consecutive](_models, ctx, batchsize=None, key=key)
            _release_idle_solver_memory()  # one program per expression: free what it left behind
            return out

        def _batch_sizes(op):
            return self._sample_batch_sizes(op, ctx)

        def _point_eval_all(ops):
            """Several expressions as ONE program (one evaluator scope, as the training step evaluates its list):
            a solve or integral they share is computed once, and there is one compile instead of one per
            expression. Expressions the compiled function would batch differently (different sample-batch sizes)
            keep one program each, so every result has the shape it has alone."""
            if len(ops) < 2:
                return [_point_eval(op) for op in ops]
            # One program per sample-batch size: an expression with no sampled input (an integral, a parameter, a
            # per-cell field) joins any group -- the group's program maps it over the sample axis like the others,
            # where it is the same for every sample, so its value is the first. Ten rows of a problem on one mesh
            # are one program, their shared solves computed once (they were one program each).
            sizes = [_batch_sizes(op) for op in ops]
            kinds = sorted({s for s in sizes if s}, key=lambda s: sorted(s))
            groups = [[i for i, s in enumerate(sizes) if s == k] for k in kinds] or [list(range(len(ops)))]
            groups[0] = sorted(groups[0] + [i for i, s in enumerate(sizes) if not s and i not in groups[0]])
            out = [None] * len(ops)
            for idx in groups:
                gops = [ops[i] for i in idx]
                if len(gops) == 1:
                    out[idx[0]] = _point_eval(gops[0])
                    continue
                entry = self._eval_cache.get(gops[0])
                if entry is None:
                    self._eval_cache[gops[0]] = entry = {}
                slot = ("together", min_consecutive, tuple(id(op) for op in gops[1:]))
                hit = entry.get(slot)
                if hit is None or any(r() is not op for r, op in zip(hit[0], gops[1:])):
                    raw_fn = TraceCompiler.compile_multi_expression(
                        [cse(fuse_laplacian(refuse_point_index(op))) for op in gops], self.all_ops
                    )
                    hit = entry[slot] = (
                        [weakref.ref(op) for op in gops[1:]],
                        eqx.filter_jit(functools.partial(raw_fn, min_consecutive=min_consecutive)),
                    )
                vals = list(hit[1](_models, ctx, batchsize=None, key=key))
                mapped = any(sizes[i] for i in idx)  # the program maps over the sample axis
                for i, v in zip(idx, vals):
                    out[i] = v[0] if mapped and not sizes[i] else v
            _release_idle_solver_memory()
            return out

        if samples == "point":
            results = _point_eval_all(operation)
            return results[0] if len(results) == 1 else results

        # samples == "auto" or "chain": walk each expression to discover its
        # Bayesian dependencies, then chain-eval or point-eval per expression.
        def _collect_posterior_lids(op) -> Dict[int, Any]:
            posterior_by_lid: Dict[int, Any] = {}

            def _record(m):
                raw = getattr(m, "_posterior_samples_pytree", None)
                if raw is not None:
                    posterior_by_lid[m.layer_id] = raw

            def _walk(node, _seen):
                if id(node) in _seen:
                    return
                _seen.add(id(node))
                if isinstance(node, Model):
                    _record(node)
                    return
                if isinstance(node, ModelCall):
                    _record(node.model)
                    for a in node.args:
                        if isinstance(a, Placeholder):
                            _walk(a, _seen)
                    return
                if isinstance(node, BinaryOp):
                    _walk(node.left, _seen)
                    _walk(node.right, _seen)
                    return
                if isinstance(node, FunctionCall):
                    for a in node.args:
                        if isinstance(a, Placeholder):
                            _walk(a, _seen)
                    return
                if isinstance(node, OperationCall):
                    _walk(node.operation.expr, _seen)
                    for a in node.args:
                        if isinstance(a, Placeholder):
                            _walk(a, _seen)
                    return
                if isinstance(node, OperationDef):
                    _walk(node.expr, _seen)
                    return

            _walk(op, set())
            return posterior_by_lid

        per_op_chains = [_collect_posterior_lids(op) for op in operation]
        any_bayesian = any(per_op_chains)

        if samples == "chain" and not any_bayesian:
            raise ValueError(
                "samples='chain' was requested but no models in the given expression(s) "
                "carry posterior_samples. Configure one or more parameters with "
                ".bayesian(...) and run crux.solve() before calling eval(samples='chain')."
            )

        def _chain_eval(op, posterior_by_lid):
            chain_part, static_part = jno_bayesian.chain_params_for_eval(_models, posterior_by_lid)
            fn = TraceCompiler.compile_traced_expression(op, self.all_ops)

            def _one(_chain_p, _fn=fn):
                params = {**static_part, **_chain_p}
                return _fn(params, ctx, batchsize=None, key=key, min_consecutive=min_consecutive)

            # ``chain_part`` carries the arviz-shaped (K, N, *param) leading
            # axes from solve(); nested vmap pushes the K outer axis and the
            # N inner axis through the evaluator so the result lands as
            # ``(K, N, *expr_shape)``.
            return jax.vmap(jax.vmap(_one))(chain_part)

        chained = [bool(posterior_by_lid) or samples == "chain" for posterior_by_lid in per_op_chains]
        pointwise = iter(_point_eval_all([op for op, c in zip(operation, chained) if not c]))
        results = [
            _chain_eval(op, posterior_by_lid) if c else next(pointwise)
            for op, posterior_by_lid, c in zip(operation, per_op_chains, chained)
        ]

        return results[0] if len(results) == 1 else results

    def __getstate__(self):
        """Prepare state for pickling - remove unpicklable objects."""
        state = self.__dict__.copy()
        state["_mesh_shape"] = tuple(self.mesh.shape.values())
        state["devices"] = None
        state["mesh"] = None
        state["data_sharding"] = None
        state["param_sharding"] = None
        # eqx.filter_jit wrappers are not picklable; drop the cache.
        # It will be rebuilt lazily on the next eval() call.
        state["_eval_cache"] = None
        # Compiled step and hook programs hold device handles; they are rebuilt on the next solve().
        state.pop("_jit_program_cache", None)
        state.pop("_program_sets", None)

        return state

    def __setstate__(self, state):
        """Restore state after unpickling."""
        self.__dict__.update(state)

        # Rebuild the eval cache (dropped during pickling).
        import weakref as _weakref

        self._eval_cache = _weakref.WeakKeyDictionary()

        # Restore mesh and sharding
        mesh_shape = state.get("_mesh_shape")
        self._setup_parallelism(mesh_shape)
