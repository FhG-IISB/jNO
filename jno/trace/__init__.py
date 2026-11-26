"""
Tracing system for pino operations.

Variables are placeholders that get filled during solve iterations.
Operations trace computations and return callable placeholders.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, Union

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ..architectures.lora import LoRAWrapper, _normalize_wrappers
from ..tuner import Arch, ArchSpace
from ..utils.adaptive import LearningRateSchedule
from ..utils.iree import IREEModel
from ..utils.logger import get_logger


def _matmul(a, b):
    """``a @ b`` for the ``@`` operators of the trace: small products lowered elementwise (see
    :func:`jno.utils.solver.small_linalg.small_matmul`)."""
    from ..utils.solver.small_linalg import small_matmul  # lazy: jno.utils.solver imports the trace

    return small_matmul(a, b)


def _start_node(expr):
    """The node of ``expr.start`` (see :attr:`Placeholder.start`): a call without arguments that returns the value
    ``jno.core`` stored in ``_start_holder``; ``expr`` hangs on it as ``_start_of``, not as an argument, so the
    graph it sits in neither evaluates nor differentiates ``expr`` through it."""
    holder: dict = {}

    def value():
        if "value" not in holder:
            raise ValueError(
                "`.start` is the value an expression has at the start of a jno.core optimisation; jno.core sets it "
                "at its first solve() or eval(). This one was evaluated outside a jno.core (or before it started): "
                "use it among a jno.core's entries, or evaluate the expression yourself for a constant."
            )
        return holder["value"]

    node = FunctionCall(value, [], name="start")
    node._start_of = expr
    node._start_holder = holder
    return node


__all__ = [
    "Placeholder",
    "FunctionCall",
    "Choice",
    "Literal",
    "ConstantNamespace",
    "Constant",
    "Variable",
    "TensorTag",
    "RegionMask",
    "TagMask",
    "BinaryOp",
    "Tracker",
    "Constraint",
    "AugLagConstraint",
    "Model",
    "TunableModule",
    "TunableModuleCall",
    "ModelCall",
    "OperationDef",
    "OperationCall",
    "Hessian",
    "Integral",
    "IntegralTime",
    "Norm",
    "Jacobian",
    "Diff",
    "DiffSlot",
    "Root",
    "RootSlot",
    "Cellwise",
    "InsideValue",
    "contains_cellwise",
    "BoundConstraint",
    "bound_constraints",
    "NormalDerivative",
    "TemporalDerivative",
    "NetworkGradient",
    "Noise",
    "collect_operations",
    "collect_tags",
    "get_primary_tag",
    "dump_tree",
    "cse",
    "TestFunction",
    "Assembly",
    "GroupedAssembly",
    "Flow",
    "TrialFunction",
    "FemLinearSystem",
    "FemResidualOperator",
    "StateField",
    # Typed semantic views (re-exported at the bottom of this module)
    "ScalarView",
    "VectorView",
    "ComplexView",
    "MatrixView",
    "NamedMatrixView",
    "NamedVectorView",
    "VoigtView",
    "NamedScalarViewWithPartials",
    "NamedVectorViewWithPartials",
    "NamedComplexViewWithPartials",
    "NamedMatrixViewWithPartials",
    "NamedVoigtViewWithPartials",
    "FieldView",
    "FieldViewWithPartials",
]

# Global counter for unique operation IDs
_operation_counter = 0


def _next_op_id() -> int:
    global _operation_counter
    _operation_counter += 1
    return _operation_counter


def _contains_node_type_local(node, cls) -> bool:
    if isinstance(node, cls):
        return True

    for attr in ("left", "right", "target", "expr", "operation", "model"):
        child = getattr(node, attr, None)
        if child is not None and _contains_node_type_local(child, cls):
            return True

    for attr in ("args", "variables", "options"):
        vals = getattr(node, attr, None)
        if vals is None:
            continue
        for v in vals:
            if isinstance(v, (list, tuple)):
                for vv in v:
                    if _contains_node_type_local(vv, cls):
                        return True
            else:
                if _contains_node_type_local(v, cls):
                    return True
    return False


def _contains_fd_partial(node) -> bool:
    """True if ``node``'s subtree contains a finite-difference partial.

    FieldView emits FD ``Jacobian`` / ``Hessian`` (``scheme`` starting with
    ``"finite_difference"``) and ``TemporalDerivative`` nodes on a grid output
    whose coordinates are not network inputs.  Re-applying an automatic-
    differentiation operator on top of these silently returns zero, so callers
    detect them and raise instead.
    """
    if isinstance(node, TemporalDerivative):
        return True
    if isinstance(node, (Jacobian, Hessian)) and str(getattr(node, "scheme", "")).startswith("finite_difference"):
        return True
    for attr in ("left", "right", "target", "expr", "operation", "model"):
        child = getattr(node, attr, None)
        if child is not None and _contains_fd_partial(child):
            return True
    for attr in ("args", "variables", "options"):
        vals = getattr(node, attr, None)
        if vals is None:
            continue
        for v in vals:
            if isinstance(v, (list, tuple)):
                if any(_contains_fd_partial(vv) for vv in v):
                    return True
            elif _contains_fd_partial(v):
                return True
    return False


def _trace_nodes(node, seen=None):
    """Every node of a trace subtree, once (the attributes ``_contains_fd_partial`` walks)."""
    seen = set() if seen is None else seen
    if id(node) in seen:
        return
    seen.add(id(node))
    yield node
    for attr in ("left", "right", "target", "expr", "operation", "model"):
        child = getattr(node, attr, None)
        if isinstance(child, Placeholder):
            yield from _trace_nodes(child, seen)
    for attr in ("args", "variables", "options"):
        for v in getattr(node, attr, None) or ():
            for vv in v if isinstance(v, (list, tuple)) else (v,):
                if isinstance(vv, Placeholder):
                    yield from _trace_nodes(vv, seen)


def _guard_ad_on_coordinate_free(target) -> None:
    """Raise if an automatic-differentiation derivative is taken of a network or data expression that
    depends on no coordinate at all -- ``grad(net(rho), x)`` with ``rho`` a per-sample data tensor.

    Nothing in such a target reaches ``x``, so AD returns exactly 0, a plausible-looking wrong answer. When
    the network's output is a field on the mesh (an FNO), that is what ``.field.bind(x=..., y=...)``
    declares: its derivatives then come from the grid, or inside ``jno.fem`` from the FE basis.
    Expressions with a coordinate, an FE trial or test function, or no network / data at all pass.
    """
    nodes = list(_trace_nodes(target))
    if any(isinstance(n, (Variable, TrialFunction, TestFunction)) for n in nodes):
        return
    culprit = next((n for n in nodes if isinstance(n, ModelCall) and n.args), None)
    culprit = culprit or next((n for n in nodes if isinstance(n, TensorTag)), None)
    if culprit is not None:
        raise ValueError(
            f"An automatic-differentiation derivative of {culprit!r} is exactly 0: the expression depends on "
            "no coordinate (its input is data, not x). If it is a field on the mesh -- the output of a "
            "neural operator such as an FNO -- declare it with `.field.bind(x=x, y=y)`: its derivatives "
            "then come from the grid, and inside `jno.fem` from the FE basis."
        )


def _guard_ad_on_fd(target, scheme: str) -> None:
    """Raise if an automatic-differentiation derivative is requested over a
    FieldView finite-difference partial.

    The field is a grid output (its coordinates are not network inputs), so AD
    over an FD partial silently evaluates to zero — a wrong answer that looks
    plausible.  Requesting an explicit ``finite_difference`` scheme is allowed
    (that is how FieldView builds higher-order partials internally).
    """
    if str(scheme).startswith("finite_difference"):
        return
    _guard_ad_on_coordinate_free(target)
    if _contains_fd_partial(target):
        raise ValueError(
            "Cannot apply an automatic-differentiation derivative to an expression built "
            "from FieldView finite-difference partials: the field is a grid output (its "
            "coordinates are not network inputs), so AD silently returns 0. Use the "
            "FieldView FD API for higher-order derivatives instead — e.g. `u.xx + u.yy` "
            "rather than `jno.np.vector(u.x, u.y).div(x, y)`, and `u.xx` rather than "
            "`u.x.d(x)`."
        )


def _mark_weak(node, root_id=None):
    if root_id is None:
        root_id = getattr(node, "op_id", id(node))
    setattr(node, "_is_weak_expr", True)
    setattr(node, "_weak_root_id", root_id)
    return node


def _propagate_weak(node, *children):
    # 1) If any child is already marked weak, propagate the same weak root id.
    weak_children = [c for c in children if getattr(c, "_is_weak_expr", False)]
    if weak_children:
        root_id = getattr(weak_children[0], "_weak_root_id", None)
        return _mark_weak(node, root_id=root_id)

    # 2) Otherwise seed the weak marker if this newly built node now contains
    #    TestFunction / TrialFunction / StateField anywhere underneath.
    if _looks_like_weak_expression(node):
        return _mark_weak(node)

    return node


def _looks_like_weak_expression(node) -> bool:
    return (
        _contains_node_type_local(node, TestFunction)
        or _contains_node_type_local(node, TrialFunction)
        or _contains_node_type_local(node, StateField)
    )


class Placeholder:
    """Base node for the traced DSL graph.

    Placeholders behave like symbolic tensors: arithmetic and composition
    operators create new traced nodes instead of executing eagerly. Calling a
    placeholder (`u(x)`) auto-wraps it in an `OperationDef` so it can be reused
    with different inputs. Concrete values are only produced when evaluated by
    the solver/visualizer.

    Note: ``__eq__`` and ``__hash__`` use object identity so that Placeholder
    instances can safely be stored in sets and used as dict keys.  For
    element-wise symbolic equality comparisons use ``Placeholder.equal(other)``.
    """

    # -- identity-based equality so Placeholders work in sets/dicts -----------
    def __eq__(self, other) -> bool:
        return self is other

    def __ne__(self, other) -> bool:
        return self is not other

    def __hash__(self) -> int:
        return id(self)

    # -- symbolic comparison operators (return traced FunctionCall nodes) ------
    def equal(self, other) -> FunctionCall:
        """Element-wise symbolic equality (traced, not Python ``==``).

        Args:
            other: Placeholder, array or scalar to compare against; broadcast against ``self``.

        Returns:
            FunctionCall: a boolean node, ``True`` where the two are equal.
        """
        return FunctionCall(jnp.equal, [self, other])

    def not_equal(self, other) -> FunctionCall:
        """Element-wise symbolic inequality (traced, not Python ``!=``).

        Args:
            other: Placeholder, array or scalar to compare against; broadcast against ``self``.

        Returns:
            FunctionCall: a boolean node, ``True`` where the two differ.
        """
        return FunctionCall(jnp.not_equal, [self, other])

    def __gt__(self, other) -> FunctionCall:
        return FunctionCall(jnp.greater, [self, other])

    def __lt__(self, other) -> FunctionCall:
        return FunctionCall(jnp.less, [self, other])

    def __ge__(self, other) -> FunctionCall:
        return FunctionCall(jnp.greater_equal, [self, other])

    def __le__(self, other) -> FunctionCall:
        return FunctionCall(jnp.less_equal, [self, other])

    def _wrap(self, other) -> Placeholder:
        """Wrap non-Placeholder types.

        Typed semantic views (``ScalarView``, ``MatrixView``, …) expose their
        underlying Placeholder via ``._expr`` — unwrap those so mixed-direction
        arithmetic like ``placeholder + u.scalar`` works without surprise.
        """
        if isinstance(other, Placeholder):
            return other
        inner = getattr(other, "_expr", None)
        if isinstance(inner, Placeholder):
            return inner
        if getattr(other, "_is_complex_pair", False):
            # A ComplexPair is TWO expressions; it cannot be one operand. Signal NotImplemented so the
            # binary op yields and Python dispatches to the pair's reflected op, which distributes the
            # real operand over (re, im). This is what lets `jno.np.parameter() * E` work on a
            # `fem_symbols(complex=True)` field -- the parametric-complex-Maxwell spelling.
            return NotImplemented
        return Literal(other)

    def name(self, label: str) -> "Placeholder":
        """Tag this expression with a human-readable label for logs and W&B.

        Returns *self* so it can be used inline::

            pde_loss = (k * (u.dd(x) + u.dd(y)) + 1.0).mse.name("pde")
            bc_loss  = u_bc.mse.name("bc")

        When called on a ``jno.np.parameter(...)`` node the label is *also* adopted as the
        parameter's stable identity (``model._parameter_name``) — the key the FEM assembler uses
        to thread its runtime value through ``args``. So ``jno.np.parameter((1,)).name("k1")`` is
        equivalent to ``jno.np.parameter((1,), name="k1")``; without it, unnamed parameters all
        share the default ``"value"`` and collide inside one solver block.
        """
        self._user_name = label
        model = getattr(self, "model", None)
        if model is not None and getattr(model, "_is_parameter", False):
            model._parameter_name = str(label)
        return self

    # Graph-time physical unit (dimensional metadata). ``None`` = undeclared.
    # Only ever set explicitly here on a leaf; inferred units for intermediate
    # nodes are computed non-destructively by ``jno.units.check`` and never
    # written back onto the graph.
    _unit: "object | None" = None

    def unit(self, spec: "str") -> "Placeholder":
        """Declare the physical unit of this expression for dimensional analysis.

        Attaches graph-time metadata used by :func:`jno.units.check` to audit
        that a PDE is dimensionally consistent.  Returns *self* so it chains
        inline::

            x = x.unit("m")
            u = net(x, t).unit("K")

        ``spec`` is a unit string such as ``"m"``, ``"m/s"``, ``"kg/m^3"`` or
        ``"Pa"`` (see :meth:`jno.units.Unit.parse`).
        """
        from .units import Unit

        self._unit = Unit.parse(spec)
        return self

    # Graph-time characteristic magnitude (the *scale* that complements the
    # *dimension* set by ``.unit``). ``None`` = undeclared. Like ``_unit`` it is
    # only ever set explicitly on a leaf; intermediate magnitudes are computed
    # non-destructively by ``jno.units.nondimensionalize`` and never written back.
    _scale: "float | None" = None

    def scale(self, value: float) -> "Placeholder":
        """Declare the characteristic *magnitude* of this variable/field.

        Units give the *dimension* (``.unit("m")`` → a length); the scale gives the *magnitude* in that
        unit (``.scale(0.1)`` → the characteristic length is 0.1 m). The two are orthogonal and used
        together by :func:`jno.units.nondimensionalize` to derive dimensionless groups and rescale a
        problem to ``O(1)``::

            x = x.unit("m").scale(0.1)        # L  = 0.1 m
            u = net(x, t).unit("K").scale(50.0)
            alpha = alpha.unit("m^2/s").scale(1e-5)

        Args:
            value: the characteristic magnitude, in the unit set by :meth:`unit`; converted to ``float``.

        Returns:
            Placeholder: ``self``, so the call chains inline.
        """
        self._scale = float(value)
        return self

    @property
    def stop_gradient(self) -> "FunctionCall":
        """Block gradient flow through this expression.

        Identity in the forward pass, zero in the backward pass — property form
        of :func:`jno.fn.stop_gradient`. Decouple cooperating models so each
        interaction term only updates *its own* parameters::

            L_int_phy = (u_phy - u_syn.stop_gradient).mse
            L_int_syn = (u_syn - u_phy.stop_gradient).mse

        Or treat a costly quantity (e.g. a parameter Jacobian) as a constant
        when penalising it, without differentiating through its computation::

            loss = (u.grad(net).stop_gradient ** 2).mean()
        """
        return FunctionCall(jax.lax.stop_gradient, [self], name="stop_gradient")

    def __add__(self, other) -> BinaryOp:
        if isinstance(other, _VIEW_TYPES):
            return NotImplemented
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("+", self, w)

    def __radd__(self, other) -> BinaryOp:
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("+", w, self)

    def __sub__(self, other) -> BinaryOp:
        if isinstance(other, _VIEW_TYPES):
            return NotImplemented
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("-", self, w)

    def __rsub__(self, other) -> BinaryOp:
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("-", w, self)

    def __mul__(self, other) -> BinaryOp:
        if isinstance(other, _VIEW_TYPES):
            return NotImplemented
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("*", self, w)

    def __rmul__(self, other) -> BinaryOp:
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("*", w, self)

    def __truediv__(self, other) -> BinaryOp:
        if isinstance(other, _VIEW_TYPES):
            return NotImplemented
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("/", self, w)

    def __rtruediv__(self, other) -> BinaryOp:
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("/", w, self)

    def __neg__(self) -> BinaryOp:
        return BinaryOp("*", Literal(-1.0), self)

    def __pos__(self) -> "Placeholder":
        """``+expr`` is the identity, as it is for a Python number: returns ``self`` unchanged.

        Defined so a term list can write a signed source symmetrically -- ``[-r, -r, +r, +r]`` reads as
        stoichiometry, and without this the ``+r`` legs raise ``TypeError`` while the ``-r`` legs work.
        Returns ``self`` rather than a ``1 * expr`` node, so it costs nothing in the graph."""
        return self

    def __pow__(self, other) -> BinaryOp:
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("**", self, w)

    def __rpow__(self, other) -> BinaryOp:
        w = self._wrap(other)
        if w is NotImplemented:
            return NotImplemented
        return BinaryOp("**", w, self)

    # NumPy hands every binary operation with a node to the node's own (reflected) operator instead of
    # converting it: ``np.float64(2) * node`` and ``array * node`` build a node, as ``2.0 * node`` does.
    __array_ufunc__ = None

    def __array__(self, dtype=None, copy=None):
        """A traced expression has no values until it is evaluated: ``np.asarray(node)`` used to give a 0-d object
        array holding the node, and arithmetic on that built more trace nodes. It raises and names the fix."""
        if dtype is not None and np.dtype(dtype) == np.dtype(object):
            out = np.empty((), dtype=object)  # an explicit object array (a container of nodes) stays possible
            out[()] = self
            return out
        raise TypeError(
            f"np.asarray({type(self).__name__}): a traced expression is a node, not an array of values, so there "
            "is nothing to convert yet (a transient `fem.solve()` and any other `jno.np` expression are deferred). "
            "Evaluate it first: `node.eval()` (the domain is taken from the graph), or `jno.core([node]).eval(node)`."
        )

    def __getitem__(self, key) -> FunctionCall:
        if not isinstance(key, tuple):
            key = (key,)
        concrete_key = tuple(None if k is None else k for k in key)
        if (
            len(concrete_key) == 2
            and concrete_key[0] is Ellipsis
            and isinstance(concrete_key[1], int)
            and _component_keeps_axis(self)
        ):
            # A component of a per-point field is a per-point scalar, (N, 1), like every other one in a trace
            # (see _component_keeps_axis). ``x[..., i, None]`` also handles a negative ``i``.
            fc = FunctionCall(lambda x, _i=concrete_key[1]: x[..., _i, None], [self], name="getitem")
            fc.getitem_key = concrete_key
            return fc
        fc = FunctionCall(lambda x, k=concrete_key: x[k], [self], name="getitem")
        # Record the key so consumers (e.g. the FEM driver) can recover a
        # component index from `u[..., i]` rather than it being hidden in the closure.
        fc.getitem_key = concrete_key
        return fc

    def __call__(self, *args):
        """Call this expression with different variables (auto-wraps in operation).

        An attached property, ``d.k``, called with FIELDS rather than coordinate variables -- ``d.k(T)`` --
        is the same coefficient with its material laws evaluated at them (``domain._attached_coefficient``)."""
        prop = getattr(self, "_jno_property", None)
        if prop is not None and args and not all(isinstance(a, Variable) for a in args):
            domain, name = prop
            return domain._attached_coefficient(name, args)
        # Auto-wrap this expression in an OperationDef if not already one
        if not hasattr(self, "_auto_op"):
            self._auto_op = OperationDef(self)
        return self._auto_op(*args)

    def __matmul__(self, other) -> FunctionCall:
        """Matrix multiplication: self @ other"""
        other = self._wrap(other)

        # symbolic path
        if isinstance(other, Placeholder):
            return FunctionCall(_matmul, [self, other])

        # eager path (other is ndarray)
        return FunctionCall(lambda a: _matmul(a, other), [self])

    def __rmatmul__(self, other) -> FunctionCall:
        """Matrix multiplication: other @ self"""
        other = self._wrap(other)

        if isinstance(other, Placeholder):
            return FunctionCall(_matmul, [other, self])

        return FunctionCall(lambda b: _matmul(other, b), [self])

    def reshape(self, *shape) -> FunctionCall:
        """Reshape this placeholder to a new shape."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return FunctionCall(lambda x, s=shape: x.reshape(s), [self], name="reshape")

    def assemble(self, domain=None, target=None, **kwargs):
        """Assemble this weak-form expression on a domain (the unified assembly entry point).

        Args:
            domain: the ``jno.domain`` to assemble on. ``None`` infers it from the Variables, trial and
                test functions the expression contains.
            target: the solver route to assemble for. ``None`` lets the weak-form assembler pick the
                steady route from the expression.
            **kwargs: passed on to ``jno.utils.solver.weak_form.assemble_weak_form`` (for example
                ``quad_degree``).

        Returns:
            The assembled operator for the chosen route.
        """
        from ..utils.solver.weak_form import assemble_weak_form

        return assemble_weak_form(domain, self, target=target, **kwargs)

    def print(
        self,
        what: Union[str, Callable[[jnp.ndarray], Any]] = "shape",
        label: Optional[str] = None,
    ):
        """Emit runtime debug info for this placeholder and pass it through.

        Args:
            what: Either a preset string or a callable:
                - ``"shape"``: print array shape only.
                - ``"stats"``: print shape + min/max/mean/std.
                - ``"value"``: print full value.
                - ``"all"``: print shape + stats + value.
                - ``callable``: called as ``what(x)`` and the result is printed.
            label: Optional message prefix in the log output.

        Returns:
            A traced node that prints at runtime and returns the unchanged input.

        Example::

            ``constraints.append((NN(*inpt) - u).print("stats", "residual"))``
            ``constraints.append((NN(*inpt) - u).print(lambda x: x.shape, "residual"))``
        """
        prefix = "Placeholder" if label is None else label
        allowed = {"shape", "stats", "value", "all"}

        if callable(what):

            def _debug_print_custom(x, _fn=what, _prefix=prefix):
                arr = jnp.asarray(x)
                value = _fn(arr)
                jax.debug.print("{p}: {v}", p=_prefix, v=value)
                return x

            return FunctionCall(_debug_print_custom, [self], name="print")

        mode = str(what).lower().strip()
        if mode not in allowed:
            raise ValueError(f"Unsupported print mode '{what}'. Use one of {sorted(allowed)} or pass a callable.")

        def _debug_print(x, _mode=mode, _prefix=prefix):
            arr = jnp.asarray(x)

            if _mode in ("shape", "all"):
                jax.debug.print("{p}: shape={s}", p=_prefix, s=arr.shape)

            if _mode in ("stats", "all"):
                arr_f = arr.astype(jnp.float32)
                jax.debug.print(
                    "{p}: min={mn}, max={mx}, mean={mu}, std={sd}",
                    p=_prefix,
                    mn=jnp.min(arr_f),
                    mx=jnp.max(arr_f),
                    mu=jnp.mean(arr_f),
                    sd=jnp.std(arr_f),
                )

            if _mode in ("value", "all"):
                jax.debug.print("{p}: value={v}", p=_prefix, v=arr)

            return x

        return FunctionCall(_debug_print, [self], name="print")

    def tracker(self, interval: int = 1, reduce=None) -> "Tracker":
        """Mark this expression as a tracked metric.

        Trackers are evaluated during training logs but do not contribute to
        the optimization loss.

        Args:
            interval: Evaluate every ``interval`` epochs (must be >= 1).
            reduce: Optional callable applied to the numpy array after device
                transfer to produce a scalar for W&B and the progress line.
                Defaults to ``np.mean`` for non-scalar outputs.  Example::

                    u.d(x).tracker(100, reduce=lambda v: v.max())

        Returns:
            ``Tracker`` wrapper for this expression.
        """
        if not isinstance(interval, int) or interval < 1:
            raise ValueError(f"interval must be an integer >= 1, got {interval}")
        return Tracker(self, interval, reduce=reduce)

    @property
    def shape(self) -> FunctionCall:
        """A boolean array of ones shaped like this node's value, as a traced node.

        Useful to broadcast a constant to the shape of a field (``u.shape * 0.0 + c``) without
        evaluating anything.

        Returns:
            FunctionCall: the node; it evaluates to ``jnp.ones(value.shape, bool)``.
        """
        # The trailing ``True`` is the ``reduces_axis`` slot. ``shape`` and ``T`` below are NOT
        # reductions, but they are marked as such on purpose: it is what stops them propagating the
        # weak-form mark to their operand. Left as-is deliberately -- see ``FunctionCall.reduces``.
        return FunctionCall(lambda x: jnp.ones(x.shape, dtype="bool"), [self], "shape", True)

    @property
    def mean(self) -> FunctionCall:
        """The arithmetic mean over every point, as a traced scalar.

        The reduction runs over all axes (points and channels) and the result is squeezed to a scalar,
        so it drops straight into ``jno.core([...])`` as a loss term or a tracked metric.

        Returns:
            FunctionCall: the scalar node.
        """
        return FunctionCall(lambda x: jnp.squeeze(x.mean()), [self], "mean", True)

    @property
    def sum(self) -> FunctionCall:
        """The sum over every point, as a traced scalar.

        The reduction runs over all axes (points and channels) and the result is squeezed to a scalar,
        so it drops straight into ``jno.core([...])`` as a loss term or a tracked metric.

        Returns:
            FunctionCall: the scalar node.
        """
        return FunctionCall(lambda x: jnp.squeeze(jnp.sum(x)), [self], "sum", True)

    @property
    def min(self) -> FunctionCall:
        """The minimum over every point, as a traced scalar.

        The reduction runs over all axes (points and channels) and the result is squeezed to a scalar,
        so it drops straight into ``jno.core([...])`` as a loss term or a tracked metric.

        Returns:
            FunctionCall: the scalar node.
        """
        return FunctionCall(lambda x: jnp.squeeze(jnp.min(x)), [self], "min", True)

    @property
    def max(self) -> FunctionCall:
        """The maximum over every point, as a traced scalar.

        The reduction runs over all axes (points and channels) and the result is squeezed to a scalar,
        so it drops straight into ``jno.core([...])`` as a loss term or a tracked metric.

        Returns:
            FunctionCall: the scalar node.
        """
        return FunctionCall(lambda x: jnp.squeeze(jnp.max(x)), [self], "max", True)

    @property
    def start(self) -> FunctionCall:
        """This expression's value at the start of the optimisation: a constant, the reference of a relative target::

            jno.core([loss / loss.start,                       # starts at 1
                      jno.le(jno.np.abs(L / L.start - 1), 0.01)])   # L within 1 % of where it started

        ``jno.core`` evaluates every ``.start`` among its entries, all in one evaluation, at its first ``solve`` or
        ``eval`` (before any step), and the value then stays, whatever the design does, also across a remesh. No
        gradient flows through it. One node per expression (``e.start is e.start``). A scalar is stored as one;
        an array keeps the shape ``crux.eval`` gives it. Outside a ``jno.core`` it has no value and says so."""
        node = self.__dict__.get("_start_node")
        if node is None:
            node = self.__dict__["_start_node"] = _start_node(self)
        return node

    @property
    def std(self) -> FunctionCall:
        """The standard deviation over every point, as a traced scalar.

        The reduction runs over all axes (points and channels) and the result is squeezed to a scalar,
        so it drops straight into ``jno.core([...])`` as a loss term or a tracked metric.

        Returns:
            FunctionCall: the scalar node.
        """
        return FunctionCall(lambda x: jnp.squeeze(jnp.std(x)), [self], "std", True)

    def norm(
        self,
        space: "str | None" = None,
        *,
        bc: str = "dirichlet",
        scale: float = 1.0,
        method=None,
        solver=None,
        precond=None,
    ):
        """A norm of this field: per point (``space=None``) or over its domain region (a function-space norm).

        Without ``space`` this is the pointwise norm, ``|r(x)|`` (the absolute value of a scalar; vector and
        matrix views keep their own pointwise ``.norm()``). With a ``space`` it is a scalar, the norm of the
        whole field, so ``r.norm("H-1")**2`` is a loss term like ``r.mse``:

        - ``"l2"``: the root mean square over the evaluated points and components; ``r.norm("l2")**2``
          is ``r.mse`` exactly (for a vector field that is the mean of ``|r|^2`` divided by its size).
        - ``"L2"``, ``"L1"``, ``"Linf"``: over the region with its measure (mesh nodal weights; boundary
          tags use the boundary measure).
        - ``"H1"``, ``"H-1"``, ``"H^s"``: the Sobolev norm ``<r, (scale - Laplace)^s r>^(1/2)``. ``H-1`` is
          the Riesz-preconditioned residual loss (SV-PINNs, Marcondes 2026, arXiv:2605.03542): for a
          second-order PDE it turns the |k|^4 curvature of the L2 residual loss into |k|^2.

        The backend comes from the domain: a structured lattice uses per-axis sine/cosine transforms (any real
        ``s``), a simplex mesh P1 mass and stiffness matrices (``s`` in {-1, 1}; ``H^-1`` costs one CG solve
        per evaluation). A shape domain without a mesh is a point cloud: ``"L2"``, ``"L1"``, ``"Linf"`` by the point
        rule on its sampled points, ``"H-1"`` by the Green's kernel of ``(scale - Laplace)`` in R^d (no boundary
        condition, ``|Omega|`` from the geometry, O(N^2) per evaluation); no mesh is built. The
        field is evaluated at all nodes of its region (as :meth:`integrate` does), not at sampled points.
        ``norm(...)**2`` is fused into the squared norm, so its gradient has no square root.

        Batched fields (``n * domain``, operator learning) and time-dependent ones are normed per batch sample
        and per time level, like every constraint; the training loss averages them, as it does ``mse``.

        Args:
            space: ``None`` (pointwise) or a space name, see above.
            bc: ``"dirichlet"`` (test functions vanish on the boundary, the dual of ``H^1_0``) or
                ``"neumann"`` (the dual of ``H^1``); only negative orders use it.
            scale: the ``scale`` in ``(scale - Laplace)^s``, 1 by default; 0 gives the seminorm.
            method: force a backend, ``"grid"``, ``"mesh"`` (builds a mesh-free shape's mesh) or ``"points"``;
                ``None`` picks it from the domain.
            solver: the ``jno.solve`` linear solver of the mesh ``H^-1`` solve (default ``jno.solve.cg``).
            precond: its ``jno.precond`` preconditioner, built once from the constant matrix
                (``jno.precond.amg()``, ``fsai()``, ...; default Jacobi). Ignored by a direct solver.

        Returns:
            Placeholder: the pointwise field, or a scalar :class:`Norm` node.
        """
        if space is None:
            return FunctionCall(jnp.abs, [self], "abs")
        return Norm(self, space, bc=bc, scale=scale, method=method, solver=solver, precond=precond)

    @property
    def mse(self) -> FunctionCall:
        """The mean of the squares over every point, as a traced scalar.

        The reduction runs over all axes (points and channels) and the result is squeezed to a scalar,
        so it drops straight into ``jno.core([...])`` as a loss term or a tracked metric.
        For a residual ``r`` this is the usual collocation loss: ``jno.core([pde.mse, bc.mse])``.

        Returns:
            FunctionCall: the scalar node.
        """

        def fn(x):
            return jnp.squeeze(jnp.mean(jnp.square(x)))

        return FunctionCall(fn, [self], "mse", True)

    @property
    def mae(self) -> FunctionCall:
        """The mean of the absolute values over every point, as a traced scalar.

        The reduction runs over all axes (points and channels) and the result is squeezed to a scalar,
        so it drops straight into ``jno.core([...])`` as a loss term or a tracked metric.

        Returns:
            FunctionCall: the scalar node.
        """
        return FunctionCall(lambda x: jnp.squeeze(jnp.mean(jnp.abs(x))), [self], "mae", True)

    def patch(self) -> "FunctionCall":
        """Physical density from the design density — the patch filter, eq. (17)-(19), as a node.

        Sugar for ``jno.fn(domain.patch_filter(), [self])``; see
        :meth:`~jno.domain.Domain.patch_filter` for what the filter does and why the **physics**
        route is ``rho.constrain(d.patch_filter())`` rather than this node. Use this one for the
        constraints, the reporting and ``crux.eval`` — anywhere outside the weak form.

        Returns:
            A ``(n_cells,)`` node, differentiable in the design density.
        """
        dom = _cell_density_domain(self, "patch")
        import jno as _jno

        return _as_cell_density(_jno.fn(dom.patch_filter(), [self], name="patch"), dom)

    def perimeter(self, zeta: float = 0.1) -> "FunctionCall":
        """Smoothed structural perimeter of a P0 density — eq. (38), as a scalar node.

        Jung, Yun & Kim, *Computers & Structures* **331** (2026) 108403, Sec. 3.5, after Haber,
        Jog & Bendsoe, *Struct. Optim.* **11**, 1996, 1-12:

            P = sum_k  l_k * ( sqrt( (1 + 2 zeta) <rho>_k^2 + zeta^2 ) - zeta )

        over the **interior facets**, with ``<rho>_k`` the density jump across facet ``k`` and
        ``l_k`` its measure. The bracket is a smoothed ``|<rho>|``: it is exactly 0 for no jump and
        exactly 1 for a full one, so ``P`` measures the total extent of the material boundary while
        staying differentiable where a bare absolute value would not be.

        **In 3-D this is an AREA.** The facets are triangles rather than edges and ``l_k`` is their
        area, so ``P`` has units of length squared and a target ``P*`` has to be given in them; the
        formula, the smoothing and the barrier are otherwise unchanged.

        This is the **feature-scale** lever, and the one constraint here that is about
        manufacturability rather than mesh validity. A design fragmented into many thin members has
        a large perimeter for the same volume; bounding it forces fewer, thicker members. Used as a
        logarithmic barrier against a target ``P*`` (eq. 39-40)::

            P = rho.perimeter(zeta=0.1)
            penalty = jno.fn(lambda p: -P_star * jnp.log(P_star - p), [P], name="R")
            jno.core([C, beta * penalty, jno.le(...)], domain=d)

        The barrier diverges as ``P`` approaches ``P*`` from below, so the design can never cross
        it; ``beta`` is decayed geometrically (eq. 41) to tighten it as the run proceeds.

        Evaluated on whatever this parameter currently *is* — under
        ``rho.constrain(d.patch_filter())`` that is the physical density, which is the field whose
        boundary one actually wants to measure. Differentiable in the density **and** in the mesh,
        since the facet measures come from the moving vertices.

        Args:
            zeta: Smoothing parameter; the paper uses 0.1. Smaller is a sharper approximation to
                ``|<rho>|`` and a worse-conditioned one.
        """
        dom = _cell_density_domain(self, "perimeter")
        import jno as _jno

        facets = dom._interior_facets()
        ecells = jnp.asarray(facets["cells"], dtype=jnp.int32)
        enodes = jnp.asarray(facets["nodes"], dtype=jnp.int32)
        args, rebuild = dom._moving_points()
        z = float(zeta)
        n_fn = int(enodes.shape[1])  # 2 = edge (2-D), 3 = triangle (3-D)

        def _perimeter(rv, *coord_vals):
            r = jnp.asarray(rv).reshape(-1)
            pts = rebuild(*coord_vals)
            # The facet's MEASURE: a length across an edge in 2-D, a triangle's area in 3-D. Both
            # are read off the moving coordinates, so P stays differentiable in the mesh as well as
            # in the density.
            if n_fn == 2:
                measure = jnp.linalg.norm(pts[enodes[:, 0]] - pts[enodes[:, 1]], axis=-1)
            else:
                e1 = pts[enodes[:, 1]] - pts[enodes[:, 0]]
                e2 = pts[enodes[:, 2]] - pts[enodes[:, 0]]
                measure = 0.5 * jnp.linalg.norm(jnp.cross(e1, e2), axis=-1)
            jump = r[ecells[:, 0]] - r[ecells[:, 1]]
            smooth = jnp.sqrt((1.0 + 2.0 * z) * jump**2 + z * z) - z
            return jnp.sum(measure * smooth)

        return _jno.fn(_perimeter, [self, *args], name="perimeter")

    def curvature(self, zeta: float = 0.1) -> "FunctionCall":
        """Discrete bending energy of the material boundary, **per ridge** — the local smoothness
        handle.

        :meth:`perimeter` bounds the boundary's total extent, which is a *global* budget: a design
        can meet it exactly and still be locally serrated, by paying for spikes here with flatness
        elsewhere. Measured on a converged 3-D bracket, the angle between adjacent surface facets
        had a median of 33.8 degrees and a 99th percentile of 88.9 with the perimeter barrier
        active and satisfied. Nothing in eq. (38) sees that, because nothing in it compares one
        piece of boundary with the next. This does::

            S = sum_r  w_r  sum_{i<j}  a_i a_j ( 1 - v_i . v_j )

        The outer sum runs over the **ridges** — a mesh vertex in 2-D, a mesh edge in 3-D — and the
        inner over pairs of interior facets meeting there (:meth:`~jno.domain.Domain._facet_ridges`),
        with ``w_r`` the ridge's measure (1 for a point, its length for an edge). For a facet with
        density jump ``D`` and unit normal ``n``::

            a = sqrt( (1 + 2z) D^2 + z^2 ) - z          how much boundary the facet carries
            v = n D sqrt(1 + z^2) / sqrt( D^2 + z^2 )   which way it faces, |v| <= 1

        ``a`` is eq. (38)'s own bracket, reused unchanged. In the sharp limit on a black-and-white
        design each term is ``|D_i| |D_j| (1 - cos t_ij)`` for ``t_ij`` the angle between the two
        facets: **zero unless both facets carry boundary, and then growing with the angle between
        them.** That is the discrete bending energy of a triangle mesh (Grinspun, Hirani, Desbrun &
        Schroeder, *Discrete Shells*, SCA 2003, Sec. 3) — the discrete counterpart of the Willmore
        energy ``int H^2`` (Willmore, *An. Sti. Univ. Iasi* **11B**, 1965, 493-496) — with the
        density jump selecting which facets are boundary at all. Four properties make it usable as
        written rather than as a hand-tuned surrogate:

        * **Orientation-free.** ``n``'s sign depends on which of the two cells is listed first;
          ``D``'s does too, so ``v`` does not. No consistent global orientation of the boundary is
          needed, which is what would otherwise fail the moment the design is not yet a clean
          two-sided surface.
        * **Non-negative**, since ``|v_i . v_j| <= 1``. A bending energy that can pay for a fold
          here with a flat patch there would be worse than none.
        * **Exactly zero on a flat boundary, and on no boundary at all.** ``a`` vanishes exactly at
          ``D = 0`` and ``v`` reaches unit length exactly at ``|D| = 1``, so a coplanar full-jump
          pair costs 0 and a pair involving a facet in the bulk costs 0 — for any ``z``, with no
          floor to subtract off. Both matter: without the first this measures a perimeter rather
          than a curvature, and without the second it charges every boundary facet for its
          interior neighbours, which is the same thing again.
        * **Differentiable in the density and in the mesh**, since the normals and the ridge
          measures are read off the moving vertices. Under a deformable mesh this is the term that
          gives node migration a reason to *align* the boundary rather than merely shorten it.

        **A geometrically flat interface still costs something on an unstructured mesh**, because
        its facets zig-zag between tetrahedra rather than lying in the plane they approximate —
        the same reason the perimeter of a straight bar measures above its length. The floor is a
        property of the mesh, not of the design, and it is what node migration can work off.

        A ridge in 3-D is shared by a fan of faces, not by two, and every pair in the fan is
        summed. The cost is not: the double sum collapses to an ``O(N)`` scatter through
        ``2 sum_{i<j} x_i x_j = (sum_i x_i)^2 - sum_i x_i^2``, so this is a handful of segment sums
        over the interior facets and never materialises a pair.

        **Returned per ridge, not summed**, like :meth:`~jno.domain.Domain.cell_volume` and
        :meth:`~jno.domain.Domain.cell_aspect` and unlike :meth:`perimeter` — because the choice of
        aggregate is the whole difference between two designs, and it is not ours to make. The
        total is an L1 aggregate: it buys down the *bulk* of the boundary and lets a few sharp folds
        survive, which is exactly what remains when it is used. Measured on a converged 3-D bracket,
        the iso-surface of a design penalised on the sum still had 9% of its edges folded past 60
        degrees, against **0%** for a smooth sphere on the same mesh. A p-norm attacks that tail
        instead::

            S = rho.curvature(zeta=0.1)
            terms.append(WEIGHT * S.sum)                       # the total bending
            terms.append(WEIGHT * S.pnorm(50, normalize=True)) # the WORST folds

        or, if a hard ceiling is wanted, ``S.sum.log_barrier(S_star)`` exactly as eq. (39)-(40) does
        for the perimeter. Prefer a penalty over a barrier: it is one more row in the objective,
        whereas a barrier is one more constraint for MMA to trade against the volume.

        Args:
            zeta: Jump smoothing, shared with :meth:`perimeter` and used for the same reason.
                Smaller is a sharper approximation to ``|D|`` and a worse-conditioned one.
        """
        dom = _cell_density_domain(self, "curvature")
        import jno as _jno

        topo = dom._facet_ridges()
        ecells = jnp.asarray(topo["cells"], dtype=jnp.int32)  # (F, 2)
        enodes = jnp.asarray(topo["nodes"], dtype=jnp.int32)  # (F, 2 or 3)
        fridge = jnp.asarray(topo["facet_ridge"], dtype=jnp.int32)  # (F, 2 or 3)
        rnodes = jnp.asarray(topo["ridge_nodes"], dtype=jnp.int32)  # (R, 1 or 2)
        cells = jnp.asarray(dom._cells_topo()[0], dtype=jnp.int32)
        args, rebuild = dom._moving_points()
        z = float(zeta)
        n_fn, n_ridges, n_local = int(enodes.shape[1]), int(rnodes.shape[0]), int(fridge.shape[1])
        seg = fridge.reshape(-1)

        def _curvature(rv, *coord_vals):
            r = jnp.asarray(rv).reshape(-1)
            pts = rebuild(*coord_vals)

            # The facet's unit normal: perpendicular to its edge in 2-D, to its plane in 3-D.
            if n_fn == 2:
                e = pts[enodes[:, 1]] - pts[enodes[:, 0]]
                raw = jnp.stack([-e[:, 1], e[:, 0]], axis=-1)
            else:
                e1 = pts[enodes[:, 1]] - pts[enodes[:, 0]]
                e2 = pts[enodes[:, 2]] - pts[enodes[:, 0]]
                raw = jnp.cross(e1, e2)
            nhat = raw / (jnp.linalg.norm(raw, axis=-1, keepdims=True) + 1e-30)

            # Point it from the first cell to the second, so that `g = jump * nhat` is the same
            # vector whichever way the pair happens to be listed. The flip is where an element
            # would have to inverted, which eq. (26)-(28)'s volume bounds exist to prevent.
            cen = jnp.mean(pts[cells], axis=1)
            away = cen[ecells[:, 1]] - cen[ecells[:, 0]]
            side = jnp.where(jnp.sum(nhat * away, axis=-1) >= 0.0, 1.0, -1.0)
            nhat = nhat * side[:, None]

            jump = r[ecells[:, 0]] - r[ecells[:, 1]]  # (F,)
            # How much boundary this facet carries: eq. (38)'s own bracket, exactly 0 at no jump
            # and exactly 1 at a full one -- so a facet in the interior of the material, or in the
            # interior of the void, contributes nothing to any pair it takes part in.
            amp = jnp.sqrt((1.0 + 2.0 * z) * jump * jump + z * z) - z  # (F,)
            # Which way it faces, as a vector of length <= 1 that reaches 1 exactly at a full jump.
            # Carrying the jump's SIGN is what makes the pair term orientation-free.
            unit = jump * jnp.sqrt(1.0 + z * z) / jnp.sqrt(jump * jump + z * z)  # (F,) in [-1, 1]
            q = (amp * unit)[:, None] * nhat  # (F, dim)

            # Every facet is counted once per ridge it borders; the pair sums then come from the
            # totals alone, never from an (i, j) list.
            def ssum(v):
                tail = v.shape[1:]  # () for a scalar per facet, (dim,) for a vector
                wide = jnp.broadcast_to(v[:, None], (v.shape[0], n_local, *tail))
                return jax.ops.segment_sum(wide.reshape(-1, *tail), seg, num_segments=n_ridges)

            s_a, s_a2 = ssum(amp), ssum(amp * amp)
            s_q, s_q2 = ssum(q), ssum(jnp.sum(q * q, axis=-1))
            # Clamped because the identity is exact but its EVALUATION is not: on a ridge carrying
            # no boundary the two bracketed terms are equal and large, and their difference is pure
            # cancellation -- which lands a few ulp below zero in float32. Every pair is provably
            # >= 0, so the clamp restores the true value rather than imposing a bound, and it keeps
            # a p-norm aggregate (which raises these to a power) real.
            pairs = jnp.maximum(0.5 * ((s_a * s_a - s_a2) - (jnp.sum(s_q * s_q, axis=-1) - s_q2)), 0.0)

            measure = (
                jnp.ones(n_ridges, dtype=pairs.dtype)
                if rnodes.shape[1] == 1
                else jnp.linalg.norm(pts[rnodes[:, 1]] - pts[rnodes[:, 0]], axis=-1)
            )
            return measure * pairs

        return _jno.fn(_curvature, [self, *args], name="curvature")

    def project(self, beta, eta: float = 0.5) -> "FunctionCall":
        """Smoothed-Heaviside projection — Wang, Lazarov & Sigmund eq. (1), as a node.

        Lives on every node rather than only on a density, because the map is POINTWISE: it needs no
        mesh, no neighbourhood and no cell-field provenance, so ``rho.patch().project(beta)`` has to
        work and there is nothing to check that would make it not.

        *Struct. Multidisc. Optim.* **43**(6), 2011, 767-784::

            rho_hat = (tanh(beta*eta) + tanh(beta*(rho - eta)))
                      / (tanh(beta*eta) + tanh(beta*(1 - eta)))

        Pushes density away from ``eta`` and towards 0 or 1, so the design goes black-and-white
        instead of paying for grey. ``beta`` sets how hard; ``eta`` is the threshold that stays put.

        **A node, not a ``constrain()`` transform, and that is the point.** The filter is a callable
        because it is NON-LOCAL -- an element's filtered density depends on its whole neighbourhood,
        so it cannot be written inside the weak form. Projection is POINTWISE, so it can be, and it
        must be: a ``constrain()`` transform lives in the static half of the partition, which makes
        any ``beta`` it reads a trace-time constant. Mutating that constant to ramp the sharpness --
        the obvious way to write continuation -- changes nothing the step-program key can see, so the
        gradient keeps being taken at the ORIGINAL beta while ``crux.eval`` reports the new one.
        Measured: a ramp written that way moved the design at ``beta = 1`` for its whole run while
        logging a rising beta and a falling grey-level indicator. Passing ``beta`` as a parameter
        NODE here makes it a traced argument, and the schedule then actually reaches the physics.

        So the composition rule is: **non-local maps reparameterise, pointwise maps compose**::

            rho.patch().project(beta)      # filter in constrain(), projection in the form

        :func:`jno.optimizers.heaviside_continuation` ramps ``beta``.

        No floor is applied and none is offered. ``E(r) = EMIN + r**p * (E0 - EMIN)`` is already
        regular at ``r = 0``, so clipping the result buys no conditioning -- what it does buy is a
        floor under the physical density and therefore under ``M_nd = 4*mean(r(1-r))``, which is the
        quantity a continuation schedule watches to decide it is done. The void stiffness belongs in
        ``EMIN``, once.

        Args:
            beta: Sharpness. A scalar ``jno.np.parameter`` node (schedulable, and traced) or a plain
                float (fixed). ``beta -> 0`` is the identity; large ``beta`` approaches a step.
            eta: Threshold, the fixed point of the map. Defaults to 0.5.

        Returns:
            A node of the same shape as ``self``, differentiable in the density and in ``beta``.
        """
        import jno as _jno

        if not 0.0 < float(eta) < 1.0:
            raise ValueError(
                f"ModelCall.project(): eta must be strictly between 0 and 1, got {eta!r}. It is the "
                "threshold the projection pushes away from, and the map is only monotone onto "
                "[0, 1] for an interior threshold."
            )
        out = _jno.fn(lambda r, b: _heaviside_project(r, b, float(eta)), [self, beta], name="project")
        # Pointwise, so no domain is REQUIRED -- but a projected density is still a density, and
        # `rho.patch().project(b).perimeter()` has to keep working.
        dom = getattr(self, "_fem_field_domain", None) or getattr(getattr(self, "model", None), "_fem_field_domain", None)
        return _as_cell_density(out, dom) if dom is not None else out

    def pnorm(self, p: float = 50.0, *, normalize: bool = False) -> FunctionCall:
        """``(Σ xᵢ^p)^(1/p)`` — a smooth, differentiable stand-in for the maximum.

        The standard aggregation for a constraint that must hold at *every* element: imposing it
        pointwise would add one inequality per element, so the p-norm collapses them into one at
        the cost of a slight, predictable violation near the bound. Larger ``p`` is a tighter
        approximation and a more nonlinear one; ``p = 50`` is the usual compromise.

        Written for quantities already normalised so the bound is ``1`` (``g.pnorm(50) <= 1``),
        which is what keeps the aggregation numerically sane across constraints of different
        magnitudes. Negative entries are not meaningful here — normalise first.

        Args:
            p: The exponent.
            normalize: Scale the result by ``max(x) / pnorm(x)``, held constant under
                differentiation, so the constraint's **value** is the true maximum while its
                **gradient** stays the p-norm's smooth one. Without this the aggregation
                overshoots with the element count -- ``N`` entries all at ``r`` give
                ``N^(1/p) · r``, which for 840 angles at ``p = 50`` is already a 14 % inflation,
                enough to report a satisfied constraint as violated from the first iteration and
                stall the optimiser on it. This is the normalisation of Le et al., *Struct.
                Multidisc. Optim.* **41**(4), 2010, 605-620, as adopted by Jung, Yun & Kim,
                *Computers & Structures* **331** (2026) 108403, eq. (29)-(30) -- there with an
                extra ``α``-damped lag over iterations, which is dropped here so the value stays a
                pure function of the design.
        """

        def fn(x, _p=float(p), _n=bool(normalize)):
            v = jnp.abs(x)
            agg = jnp.squeeze(jnp.sum(v**_p) ** (1.0 / _p))
            if not _n:
                return agg
            return jax.lax.stop_gradient(jnp.max(v) / (agg + 1e-30)) * agg

        return FunctionCall(fn, [self], f"pnorm{p:g}" + ("n" if normalize else ""), True)

    def log_barrier(self, bound: float, *, tau: float = 1e-3) -> "FunctionCall":
        """``-b log(b - x)`` — a logarithmic barrier keeping ``x`` below ``bound``.

        The interior-point penalty for a one-sided constraint: it is finite and smooth for
        ``x < b`` and diverges as ``x`` approaches ``b``, so a descent method cannot step across.
        Used for the perimeter target of Jung, Yun & Kim, *Computers & Structures* **331** (2026)
        108403, eq. (39)-(40), where the objective is ``C - beta R`` with ``R = P* log(P* - P)``.

        Above ``b - tau*|b|`` it continues as the second-order Taylor extension of the log, matching
        value and slope, so it **keeps a gradient everywhere**. That is the whole point of this
        existing rather than being written inline: the obvious safeguard,
        ``log(maximum(b - x, eps))``, is a trap. It stops the NaN, but it also makes the penalty
        *constant* once the bound is crossed, so its gradient is exactly zero and the constraint it
        was guarding silently switches off. Measured: a perimeter target of 350 ended at 992 with
        no sign that anything had gone wrong, because nothing ever pushed back.

        A design that starts feasible never reaches the extension. It exists so that one that does
        -- through an overshooting step, or a bound tightened mid-run -- is pushed back rather than
        set free.

        Args:
            bound: The upper bound ``b``. ``x`` is kept strictly below it.
            tau: Switch point as a fraction of ``|b|``. Smaller follows the true log further and
                gives a stiffer extension.
        """
        b = float(bound)
        t = float(tau) * abs(b)
        if t <= 0.0:
            raise ValueError(f"log_barrier: tau must be positive, got {tau!r}.")

        def fn(x, _b=b, _t=t):
            switch = _b - _t
            # Clamped inside the log so the UNTAKEN branch is finite too -- jnp.where propagates
            # NaN gradients from a branch it does not select.
            gap = jnp.maximum(_b - x, _t)
            inside = -_b * jnp.log(gap)
            dx = x - switch
            outside = -_b * jnp.log(_t) + (_b / _t) * dx + 0.5 * (_b / _t**2) * dx**2
            return jnp.squeeze(jnp.where(x <= switch, inside, outside))

        return FunctionCall(fn, [self], f"log_barrier{b:g}", True)

    @property
    def T(self) -> FunctionCall:
        """The transpose over the LAST TWO axes (the matrix axes); a 0-/1-D value is returned as is.

        The array ``.T`` reverses every axis, which is the transpose only for a plain 2-D array. In a trace
        the leading axes are points (and, at assembly, quadrature points and test DOFs), so on a field of
        2x2 tensors -- ``grad(u).T`` -- reversing them all produced a ``(2, 2, n)`` array: a broadcast error
        at best, and for ``n = 2`` a silently wrong number. For a 2-D array both readings agree."""
        return FunctionCall(lambda x: jnp.swapaxes(x, -1, -2) if jnp.ndim(x) >= 2 else x, [self], "transpose", True)

    def eval(self, domain=None):
        """Eagerly evaluate this node and return the array — no ``jno.core`` boilerplate.

        The domain is taken from the graph (a ``fem.solve()`` node records the domain it
        discretizes, a ``Variable`` the domain it was sampled from), so the common case is
        just::

            u = jno.fem([...]).solve()
            arr = u.eval()                  # instead of jno.core([u]).eval(u)

        Pass ``domain=`` to re-sample the expression's ``Variable``\\s on a *different*
        domain — e.g. a finer grid to plot a trained network on::

            arr = (net(x, y)).eval(domain=finer)

        This re-samples points; it does **not** re-discretize. A ``fem.solve()`` node owns
        the mesh it was assembled on, so ``domain=`` is rejected there (it would otherwise
        silently hand back the original coarse solve) — rebuild the ``jno.fem`` on the new
        domain instead.

        **Trainable parameters are rejected.** A trained parameter's weights live in the
        ``core`` that trained it; evaluating here would spin up a fresh core, re-run the
        initializers, and silently return the value at the *initial guess*. Read those back
        through the core that owns them — ``crux.eval(node)``. Frozen parameters are fine:
        they are baked into the assembly as constants.
        """
        import jno

        from ..core import _infer_domain_from_constraints, _reachable_models

        trainable = [m for m in _reachable_models([self]).values() if not getattr(m, "_frozen", False)]
        if trainable:
            labels = ", ".join(sorted(getattr(m, "_parameter_name", None) or f"layer_{m.layer_id}" for m in trainable))
            raise ValueError(
                f"Placeholder.eval(): the graph contains trainable parameter(s) [{labels}], whose trained "
                "weights live in the core that trained them — a fresh core would re-initialize them and "
                "silently return the initial guess. Use `crux.eval(node)` on the core that trained them "
                "(or `.freeze()` the parameter to bake its current value in)."
            )

        own = getattr(self, "_domain", None)
        if domain is not None and own is not None and domain is not own:
            raise ValueError(
                "Placeholder.eval(domain=...): this node is a solve node — it owns the mesh it was "
                "assembled on, so a different domain cannot re-discretize it (you would silently get the "
                "original solve back). Rebuild the `jno.fem([...])` on the new domain and solve that."
            )
        dom = domain if domain is not None else _infer_domain_from_constraints([self])
        return jno.core([self], domain=dom).eval(self, domain=dom)

    def trainable(self, *, name: str | None = None):
        """Promote this placeholder to a trainable :func:`jno.np.parameter`, seeded at its current values.

        Generic over placeholders: reads this node's current concrete values (via :meth:`eval`), mints a
        parameter of the **same shape and dtype**, and initializes it to those values -- so an existing
        coefficient / data tag becomes a design variable in one call and trains through ``jno.core`` exactly
        like a hand-written parameter::

            k  = domain.variable("kappa", sample=k0)   # a coefficient tag (data today)
            kp = k.trainable()                          # -> trainable parameter, seeded at k0
            u  = jno.fem([kp * (u.x * v.x + u.y * v.y) - f * v, u(b) - g]).solve()

        A **spatial coordinate** placeholder (the ``x, y[, z]`` returned by ``domain.variable(region)``) is a
        mesh *geometry* design variable: it promotes to a **per-component vertex-coordinate** parameter over
        that region's mesh vertices (``x.trainable()`` moves only the x column — the API is literal), seeded at
        their current positions and registered on the domain so ``jno.fem`` routes it into the assembly
        Jacobian. Differentiating a solve w.r.t. it yields the shape derivative ``∂(solve)/∂X``. The
        **temporal** variable is not a design variable and raises.

        Args:
            name: Optional readable label for the parameter (see :func:`jno.np.parameter`).

        Returns:
            The parameter (a ``ModelCall``); read its trained value with ``crux.eval(p)``.
        """
        axis = getattr(self, "axis", None)
        if axis == "temporal":
            raise NotImplementedError("Placeholder.trainable(): the temporal variable is not a design variable.")
        if axis == "spatial":
            return self._trainable_coordinate(name=name)
        return self._seeded_parameter(jnp.asarray(self.eval()), name)

    def _seeded_parameter(self, values, name):
        """Mint a :func:`jno.np.parameter` of ``values``' shape and dtype, initialized to ``values``."""
        import jno

        values = jnp.asarray(values)
        param = jno.np.parameter(tuple(values.shape), name=name)
        if values.dtype == jnp.float64:
            param = param.dtype(jnp.float64)

        def _seed(key, shape, dtype=None):  # a constant JAX initializer -> the captured current values
            arr = jnp.asarray(values)
            return arr.astype(dtype) if dtype is not None else arr

        return param.initialize(_seed)

    # ------------------------------------------------------------------
    # Native complex-dtype helpers (work on jnp.complex64/complex128)
    # ------------------------------------------------------------------

    @property
    def real(self) -> FunctionCall:
        """Real part via ``jnp.real`` (works on native complex arrays)."""
        return FunctionCall(jnp.real, [self], "real")

    @property
    def imag(self) -> FunctionCall:
        """Imaginary part via ``jnp.imag``."""
        return FunctionCall(jnp.imag, [self], "imag")

    # ------------------------------------------------------------------
    # Typed semantic views — see jno.trace.views for the full API
    # ------------------------------------------------------------------

    @property
    def scalar(self):
        """Scalar view — typed scalar ops and cross-type ``*`` dispatch."""
        from .views import ScalarView

        return ScalarView(self)

    @property
    def vector(self):
        """Vector field view — ``.div(*v)``, ``.curl(*v)``, ``.norm()``, ``.dot(other)``,
        ``.cross(other)``, ``.normalize()``, ``.outer(other)``, ``v @ A``."""
        from .views import VectorView

        return VectorView(self)

    @property
    def complex(self):
        """Complex field view (last dim = 2, ``[re, im]``) — ``.real``, ``.imag``,
        ``.abs``, ``.angle``, ``.conj``, ``.mul(other)``, ``.to_native()``."""
        from .views import ComplexView

        return ComplexView(self)

    @property
    def matrix(self):
        """Full matrix view (``[..., n, m]``) — ``.trace()``, ``.det()``, ``.inv()``,
        ``.eigvals()``, ``.sym()``, ``.skew()``, ``.log()``, ``.exp()``, ``.pow(n)``,
        plus packed constructors ``.from_upper_tri()`` / ``.from_lower_tri()`` /
        ``.from_flat(n, m)`` / ``.from_diag()`` and ``.coords([names])``."""
        from .views import MatrixView

        return MatrixView(self)

    @property
    def voigt(self):
        """Voigt symmetric-tensor view (last dim = 3 for 2-D, 6 for 3-D) —
        ``.von_mises()``, ``.trace()``, ``.hydrostatic()``, ``.deviatoric()``,
        ``.principal()``, ``.invariants()``, ``.max_shear()``, ``.to_full()``."""
        from .views import VoigtView

        return VoigtView(self)

    @property
    def field(self):
        """Field view for neural-operator outputs — FD-only partial derivatives.

        Use ``.field.bind(x=x_var, y=y_var, t=t_var)`` when the underlying
        ``Placeholder`` is the full mesh-shaped output of a neural operator
        (Poseidon, FNO, etc.) and ``x``/``y``/``t`` are NOT inputs to the
        network. All derivatives via the returned view are evaluated with
        the structured-grid finite-difference scheme.
        """
        from .views import FieldView

        self._mesh_field = True  # declared a field on the mesh: jno.fem reads it as nodal values
        return FieldView(self)

    # ------------------------------------------------------------------
    # Differential operators — method-style API
    # ------------------------------------------------------------------

    def d(self, variable: "Variable", scheme: str = "automatic_differentiation") -> "Jacobian":
        """Return ∂self/∂variable — shorthand for ``jnn.grad(self, variable)``.

        Can be chained for higher-order derivatives::

            u_xx = u.d(x).d(x)   # ∂²u/∂x²
            u_xy = u.d(x).d(y)   # ∂²u/∂x∂y

        Args:
            variable: The Variable to differentiate with respect to.
            scheme: First-order scheme string.

                * ``"automatic_differentiation"`` (default) — uses the global
                  AD mode set via :func:`jno.setup` (see :mod:`jno.utils.ad_mode`).
                * ``"automatic_differentiation:forward"`` — ``jax.jacfwd``.
                * ``"automatic_differentiation:reverse"`` — ``jax.jacrev``.
                * ``"finite_difference"`` (optional sub-schemes:
                  ``":lsq"`` / ``":uniform"`` / ``":inverse_distance"``).
        """
        _guard_ad_on_fd(self, scheme)
        return Jacobian(self, [variable], scheme)

    # docstring-from: jno.trace.Placeholder.d
    def diff(self, variable: "Variable", scheme: str = "automatic_differentiation") -> "Jacobian":
        """Return ∂self/∂variable — shorthand for ``jnn.grad(self, variable)``.

        Can be chained for higher-order derivatives::

            u_xx = u.d(x).d(x)   # ∂²u/∂x²
            u_xy = u.d(x).d(y)   # ∂²u/∂x∂y

        Args:
            variable: The Variable to differentiate with respect to.
            scheme: First-order scheme string.

                * ``"automatic_differentiation"`` (default) — uses the global
                  AD mode set via :func:`jno.setup` (see :mod:`jno.utils.ad_mode`).
                * ``"automatic_differentiation:forward"`` — ``jax.jacfwd``.
                * ``"automatic_differentiation:reverse"`` — ``jax.jacrev``.
                * ``"finite_difference"`` (optional sub-schemes:
                  ``":lsq"`` / ``":uniform"`` / ``":inverse_distance"``).
        """
        _guard_ad_on_fd(self, scheme)
        return Jacobian(self, [variable], scheme)

    def d2(self, variable: "Variable", scheme: str = "automatic_differentiation") -> "Hessian":
        """Return ∂²self/∂variable² — shorthand for ``jnn.hessian(self, [variable])``.

        Example::

            u_xx = u.d2(x)

        Args:
            variable: The Variable to differentiate with respect to (twice).
            scheme: Second-order scheme string.

                * ``"automatic_differentiation"`` (default) — uses the global Hessian mode set via
                  :func:`jno.setup` (see :mod:`jno.utils.ad_mode`).
                * ``"automatic_differentiation:fwd-over-rev"`` — ``jacfwd(jacrev(f))``.
                * ``"automatic_differentiation:fwd-over-fwd"`` — ``jacfwd(jacfwd(f))``.
                * ``"automatic_differentiation:rev-over-rev"`` — ``jacrev(jacrev(f))``.
                * ``"automatic_differentiation:rev-over-fwd"`` — ``jacrev(jacfwd(f))``.
                * ``"finite_difference"`` (optional sub-schemes: ``":cotangent"`` (2-D), ``":lsq"``).

        Returns:
            Hessian: the second-derivative node.
        """
        _guard_ad_on_fd(self, scheme)
        return Hessian(self, [variable], scheme, trace=True)

    # docstring-from: jno.trace.Placeholder.d2
    def dd(self, variable: "Variable", scheme: str = "automatic_differentiation") -> "Hessian":
        """Return ∂²self/∂variable² — shorthand for ``jnn.hessian(self, [variable])``.

        Example::

            u_xx = u.d2(x)

        Args:
            variable: The Variable to differentiate with respect to (twice).
            scheme: Second-order scheme string.

                * ``"automatic_differentiation"`` (default) — uses the global Hessian mode set via
                  :func:`jno.setup` (see :mod:`jno.utils.ad_mode`).
                * ``"automatic_differentiation:fwd-over-rev"`` — ``jacfwd(jacrev(f))``.
                * ``"automatic_differentiation:fwd-over-fwd"`` — ``jacfwd(jacfwd(f))``.
                * ``"automatic_differentiation:rev-over-rev"`` — ``jacrev(jacrev(f))``.
                * ``"automatic_differentiation:rev-over-fwd"`` — ``jacrev(jacfwd(f))``.
                * ``"finite_difference"`` (optional sub-schemes: ``":cotangent"`` (2-D), ``":lsq"``).

        Returns:
            Hessian: the second-derivative node.
        """
        _guard_ad_on_fd(self, scheme)
        return Hessian(self, [variable], scheme, trace=True)

    def i(self, offset: int) -> "HistoryRef":
        """Step-time **history index**: ``v.i(-1)`` is this variable one load-step back (``0`` = the
        current step, ``-1`` the previous, ``-2`` two back, …; ``offset`` must be ``<= 0``).

        Reading ``v.i(-n)`` in a form declares that the load-step driver must keep ``n`` past states of
        ``v``; the keep-depth is *inferred* from the most-negative index the form uses (see
        :func:`history_variables`), and the buffer rides the driver's ``lax.scan`` carry so the whole
        history-dependent solve stays reverse-mode differentiable. Use it for path-dependent internal
        variables (plastic strain ``ep.i(-1)``) or multistep time schemes (``u.i(-2)``).

        The step axis ``i`` is orthogonal to the spatial axis — it is *not* a coordinate and may not be
        passed to ``.bind()``.

        On the march's pseudo-time coordinate itself, ``tau.i(-1)`` is the value of ``tau`` at the
        previous step, so ``tau - tau.i(-1)`` is the size of the step being taken -- also when
        ``fem.solve(tau=jno.solve.adaptive(...))`` or an explicit schedule chooses the steps. The march
        starts by solving at the first grid point from the initial state; for that first step the previous
        value is taken one first-step size back, ``tau_0 - (tau_1 - tau_0)``, so the step size is never
        zero. Only ``-1`` is offered on ``tau``.
        """
        if isinstance(self, Variable) and getattr(self, "axis", None) == "temporal":
            return _previous_time(self, offset)
        return HistoryRef(self, offset)

    def bounds(self, lo=None, hi=None) -> "BoundConstraint":
        """Declare a **box constraint** ``lo <= self <= hi`` on this unknown.

        A bound is part of the problem *statement* — the inequality sibling of a Dirichlet condition —
        so it goes in the ``jno.fem([...])`` list beside the equations and ``fem.solve()`` still takes
        nothing. It turns the solve into a **variational inequality**: instead of ``R(u) = 0``
        everywhere, the solution satisfies the KKT conditions ``R = 0`` strictly inside the box,
        ``R >= 0`` where ``u`` sits on ``lo`` and ``R <= 0`` where it sits on ``hi`` (the contact
        reaction / multiplier). That is a *solve*, not a clip: clipping an unconstrained solution
        satisfies the bound too, and puts the free boundary in the wrong place.

        Pass ``None`` for either side to leave it unbounded::

            dm.bounds(0.0, 1.0)          # a damage variable is a fraction
            u.bounds(psi, None)          # an obstacle from below (one-sided)
            dm.bounds(dm.i(-1), 1.0)     # bound-constrained irreversibility on a load-path march

        ``lo``/``hi`` accept a number, a coordinate expression (evaluated at this field's DOF points,
        like a Dirichlet value), or ``self.i(-1)`` — the previous load step's values on a
        ``domain(tau=...)`` march. They may not depend on the *live* unknown; that would be a general
        complementarity problem, not a box, and is rejected.

        The residual must be written in the standard variational orientation ``a(u,v) - L(v)`` (the
        gradient of an energy), which is what fixes the sign of the multiplier above. A form written
        with the opposite sign states a different inequality — see ``docs/fem/boundary-conditions.md``."""
        return BoundConstraint(self, lo, hi)

    def evolves(self, formula, *, region=None) -> "StateUpdate":
        """Declare a per-step **state update** for this (internal-state) field: at the current step it
        *becomes* ``formula`` — which typically reads its own past via ``self.i(-1)`` and the solved
        unknown (e.g. ``ep.evolves(ep.i(-1) + rt*dg*n)``). Put it in the ``jno.fem([...])`` list beside the
        equations; the load-step march evaluates ``formula`` at the quadrature points after each solve to
        advance the buffer that ``self.i(-1)`` reads. Reads use ``.i(-k)``, writes use ``.evolves`` — a
        *named* update, not an operator (``==`` is reserved for identity, ``<`` for comparison).

        Args:
            region: restrict the update to one region — a ``domain.tag`` name, a ``shape.regions()``
                sub-region, or a geometry part. ``None`` (default) advances the state on every cell, and
                is what the update did before this argument existed. Outside the region the state is
                **frozen**: its next value is the value it already has. That is what makes an ordinary
                multi-material problem expressible — a plastic strip drawn over an elastic die is::

                    ep.evolves(ep.i(-1) + rt * dg * n, region="strip")

                and the die's cells never evaluate the strip's return map at all. A zero-initialised
                state left frozen stays zero, so the unrestricted region simply stays elastic, with no
                second constitutive branch to write. Note for a state kept deeper than one step: freezing
                writes the current value forward, so a frozen cell's ``.i(-2)`` also converges to it —
                the state is constant there, which is what not evolving means.
        """
        return StateUpdate(self, formula, region=region)

    def laplacian(
        self,
        *variables: "Variable",
        scheme: str = "automatic_differentiation",
    ) -> "Hessian":
        """Return ∇²self — shorthand for ``jnn.laplacian(self, list(variables))``.

        Example::

            lap_u = u.laplacian(x, y)   # ∂²u/∂x² + ∂²u/∂y²

        Args:
            *variables: Variables to include in the Laplacian.
            scheme: Second-order scheme string.

                * ``"automatic_differentiation"`` (default) — uses the global
                  Hessian mode set via :func:`jno.setup`
                  (see :mod:`jno.utils.ad_mode`).
                * ``"automatic_differentiation:fwd-over-rev"`` —
                  ``jacfwd(jacrev(f))`` (equivalent to historical ``jax.hessian``).
                * ``"automatic_differentiation:fwd-over-fwd"`` —
                  ``jacfwd(jacfwd(f))``.
                * ``"automatic_differentiation:rev-over-rev"`` —
                  ``jacrev(jacrev(f))``.
                * ``"automatic_differentiation:rev-over-fwd"`` —
                  ``jacrev(jacfwd(f))``.
                * ``"finite_difference"`` (optional sub-schemes:
                  ``":cotangent"`` (2-D), ``":lsq"``).
        """
        _guard_ad_on_fd(self, scheme)
        return Hessian(self, list(variables) if variables else None, scheme, trace=True)

    def hessian(
        self,
        *variables: "Variable",
        scheme: str = "automatic_differentiation",
    ) -> "Hessian":
        """Return the full Hessian matrix of self w.r.t. *variables*.

        Example::

            H = u.hessian(x, y)   # 2×2 Hessian matrix per point

        Args:
            *variables: Variables for the Hessian.
            scheme: Second-order scheme string — see :meth:`laplacian`.
        """
        _guard_ad_on_fd(self, scheme)
        return Hessian(self, list(variables), scheme, trace=False)

    # ------------------------------------------------------------------
    # Integration — method-style API
    # ------------------------------------------------------------------

    def integrate(
        self, var: "Variable | None" = None, *, quadrature: "str | int" = "nodal", solver=None
    ) -> "Integral | IntegralTime":
        """Integrate this expression over its mesh domain region or over time.

        **Spatial scalar integral** (``var=None``, default):
        The region (boundary vs volume) is auto-detected from the Variable
        tags inside the expression.  The expression is evaluated at all mesh
        nodes and reduced to a scalar via a weighted sum.

        ``quadrature`` selects the rule for a **volume** integral:

        - ``"nodal"`` (default): the P1 nodal-volume (vertex) rule — evaluate at
          mesh nodes, weight by each node's share of incident-cell volume. Exact
          for P1, and the cheapest rule, but it only samples at the nodes.
        - ``"gauss"`` or an integer degree: element Gauss quadrature of that
          degree (``"gauss"`` → degree 4) — evaluate at the per-element Gauss
          points, weight by ``w·|det J|``. Higher-order and far harder for an
          expressive integrand (e.g. a network energy in a Deep-Ritz loss) to
          *alias*, because it samples inside each element, not only at its
          vertices. Volume regions only (a boundary integral raises).

        **Vectorized spatial integral** (``var=x`` — the outer/collocation variable):
        When the expression contains two distinct Variable objects from the
        same mesh (e.g. an outer collocation variable ``x`` and an inner
        dummy ``t``), pass the outer one as ``var``.  The integral is then
        evaluated for every collocation point via ``jax.vmap``, returning an
        ``(N, 1)`` array — a function of the outer variable.  This enables
        non-separable Fredholm-type kernels without any special flag on
        ``domain.variable()``::

            x, _ = domain.variable("interior")   # outer (collocation)
            t, _ = domain.variable("interior")   # inner (dummy) — no flag needed
            integral = (K(x, t) * net(t)).integrate(var=x)

        **Temporal integral** (``var=t`` — the temporal Variable):
        When a temporal Variable (``axis='temporal'``) is passed, the integral
        is computed over the time window visible in the current forward pass
        using the trapezoidal rule::

            x, t = domain.variable("interior")
            loss = (u_net(x, t).integrate(t) - target).mse

        Requires ``min_consecutive >= 2`` in ``solve()`` (trapezoidal integration
        over a single point is identically zero — a silent wrong answer).
        Chain with spatial integration for space-time integrals::

            space_time_integral = u_net(x, t).integrate().integrate(t)

        **Domain integral of known fields** (``var=d`` — a domain): an expression of frozen fields (data, or
        solutions of any number of forms frozen with ``u.bind(...).freeze(fem.solve())``), parameters and
        coordinates, integrated over the volume with each field's own element -- so a reciprocity matrix is its
        formula, e.g. ``C_jk = (eps * inner(grad(Phi[k]), grad(Phi[j]))).integrate(d)``. See
        ``Domain._integral_node``.

        **FEM integral** (``var=fem`` — a ``jno.fem(...)`` object):
        Integrates an expression built from that FEM's own symbols over its basis, at its
        solution, returning a differentiable scalar. This is the FEM twin of the collocation
        integral above: where Deep Ritz integrates a network's energy density at the mesh
        quadrature points, this integrates a *solved field's*::

            C = inner(sig(u, rho), eps(u)).integrate(fem)      # compliance, an energy integral
            V = rho.integrate(fem) / (VOLFRAC * d.measure())   # the volume fraction
            jno.core([C, jno.le(V, 1.0)], domain=d).solve(400)

        The ``fem`` is named because it is the one thing the expression cannot supply. The BASIS
        is inferred -- a trial symbol carries its ``order``, ``space`` and ``_domain`` -- but the
        solution values, the assembly quadrature degree and the system to differentiate through
        are not on the symbol, and a domain may carry more than one ``jno.fem``.

        ``quadrature=`` does not apply: a FEM functional inherits the rule its operator was
        assembled with, which is what makes ``∫ σ(u):ε(u) dΩ`` equal ``uᵀKu`` exactly. Every
        functional over one ``fem`` shares a single solve. See :meth:`jno.fem.eval` for the eager
        form and for the scope limits (steady problems; the whole volume and tagged boundary regions
        of a native-Lagrange form, the whole volume of a non-nodal one, real or complex).

        ``solver=`` picks the backend for that shared solve, the same spec ``fem.solve()`` takes::

            C = (E(rho) * a(eps(u), eps(u))).integrate(fem, solver=jno.solve.lu(backend="pardiso"))

        It matters more than it looks in a design loop, where the solve runs once forward and once
        adjoint per iteration and the sparsity never changes: a backend that caches its symbolic
        analysis pays only the numeric re-factorisation. Measured on a 3-D SIMP cantilever,
        ``backend="pardiso"`` against the default: **3.6x per design iteration at 8,802 elements**
        (3174 ms to 893 ms), and the margin grows with the mesh, because the default's SuperLU costs
        ``O(n^1.9)`` against PARDISO's ``O(n^1.55)`` on this operator.

        Because the solve is shared, the choice belongs to the system: the FIRST functional over a
        given ``fem`` fixes it, and a later one asking for a different spec is refused rather than
        silently ignored.
        """
        if var is not None and hasattr(var, "_integral_node"):
            return var._integral_node(self, solver)
        if solver is not None:
            raise TypeError(
                "integrate(solver=...) applies only to a FEM functional -- `expr.integrate(fem, "
                "solver=...)`. A collocation or temporal integral runs no linear solve, so there is "
                "no solver for it to select."
            )
        if var is not None and getattr(var, "axis", None) == "temporal":
            return IntegralTime(self, time_var=var)
        return Integral(self, integration_var=var, quadrature=quadrature)

    def grad(self, *args):
        """Gradient operator with two forms (dispatched by argument type).

        **1. Spatial gradient** — ``grad(x, y, [z])`` with ``Variable`` arguments
        returns a :class:`VectorView` of the spatial gradient
        ``[∂self/∂x, ∂self/∂y, ...]``. Use inside PDE residuals — e.g.
        ``flux = kappa * u.grad(x, y)`` builds a flux vector that chains
        into ``.div(x, y)``.

        **2. Parameter gradient** — ``grad(model)`` with a single :class:`Model`
        argument returns a :class:`NetworkGradient` ``(N, P)`` array — N
        spatial points × P selected trainable parameters (flattened). For
        multi-dimensional output ``(N, D)`` the result is ``(N, D, P)``.

        To restrict to a subset of parameters, call ``model.mask(bool_pytree)``
        first using a boolean pytree built with :func:`equinox.tree_at`.  Since
        ``mask()`` returns the model itself, you can write the selection inline::

            import equinox as eqx, jax

            # All parameters — Neural Tangent Kernel
            J = crux.eval([u.grad(net)])[0]             # (N, P_total)
            K = J @ J.T                                  # (N, N)

            # Subset — only the output-layer weight matrix
            all_false = jax.tree_util.tree_map(lambda _: False, net.module)
            mask = eqx.tree_at(lambda m: m.output_layer.weight, all_false, True)
            J_w = crux.eval([u.grad(net.mask(mask))])[0]  # (N, P_weight)

        Args:
            *args: either the spatial Variables (``x, y`` or ``x, y, z``) for the spatial gradient,
                or a single :class:`Model` for the parameter gradient.

        Returns:
            VectorView | NetworkGradient: the spatial gradient vector, or the per-point parameter
            Jacobian.

        Raises:
            TypeError: if called with no arguments.
        """
        if not args:
            raise TypeError("grad() requires at least one Variable (spatial gradient) or a Model (parameter gradient).")
        if len(args) == 1 and isinstance(args[0], Model):
            # Parameter-gradient form (existing behaviour).
            model = args[0]
            selector = getattr(model, "_param_mask", None)
            return NetworkGradient(self, model, selector=selector)
        # Spatial-gradient form (new): one or more Variables → VectorView.
        from ..jnp_ops import concat
        from .views import VectorView

        return VectorView(concat([self.d(v) for v in args]))


class Literal(Placeholder):
    """Concrete scalar/array embedded in the trace (no trainable params).

    Args:
        value: the number or array; stored as ``jnp.asarray(value)``.
    """

    def __init__(self, value):
        self.value = jnp.asarray(value)

    def __repr__(self):
        return f"Literal({self.value})"


class AttachedLiteral(Literal):
    """A region's attached value inside ``d.<prop>``, read from the domain each time it is lowered.

    ``domain.attach`` can change the value after the term is written; reading it here rather than
    copying it is what lets a built ``jno.fem`` re-assemble with the new value (the fem watches the
    property's version, see ``FEM._refresh_attachments``). Only values that resolve to a plain number or
    array are carried this way. It prints as the ``Literal`` it stands for.

    Args:
        domain: the domain the value is attached to.
        prop: the attached property's name (the ``<prop>`` in ``d.<prop>``).
        target: the region (tag) whose value this node reads.
    """

    def __init__(self, domain, prop: str, target: str):
        self._domain, self.prop, self.target = domain, prop, target

    @property
    def value(self):
        """The attached value as it is now, resolved to a ``jnp`` array (read on every access)."""
        raw = self._domain.__dict__["_region_attachments"][self.prop][self.target]
        return jnp.asarray(self._domain._resolve_attached(raw))

    def __repr__(self):
        return f"Literal({self.value})"


class FunctionCall(Placeholder):
    """Call to a pure function over traced arguments: the node behind every ``jno.np`` operation.

    Args:
        fn: the pure JAX function, called with the evaluated ``args`` (and ``kwargs``).
        args: the arguments, Placeholders or constants; a single non-sequence is wrapped in a list.
        name: display name used in printing and ``jno.info``; ``None`` derives one from ``fn``.
        reduces_axis: set when ``fn`` reduces its input (``mean``, ``sum``, ...). A reduction does not
            pass the weak-form mark of its operand on to the result.
        kwargs: extra keyword arguments passed to ``fn`` unchanged.
    """

    def auglag(self, mu: float = 10.0, every: int = 100) -> "AugLagConstraint":
        """``(a <= b).auglag(...)``: enforce the comparison by an augmented Lagrangian.

        The comparison becomes a :class:`Constraint` with the same treatment as
        ``jno.le(a, b).auglag(...)``: it stays a reported row, a multiplier penalty is added to the loss,
        and every ``every`` steps the multiplier is updated from the current violation (method of
        multipliers, Nocedal & Wright 2006, Sec. 17.4). Only ``<=`` and ``>=`` qualify. A strict ``<`` /
        ``>`` bound is refused: its optimum sits on the boundary it excludes, so it has none::

            jno.core([loss, (volume <= 0.4).auglag(mu=10.0, every=100)]).solve(5000)

        Args:
            mu: Starting penalty weight (> 0), in units of the objective per unit violation squared.
                It grows tenfold while the violation stops shrinking.
            every: Optimiser steps between multiplier updates: enough for the optimiser to settle on the
                current augmented loss (a quasi-Newton optimiser needs far fewer than Adam).

        Returns:
            AugLagConstraint: the constraint; its multiplier is ``.multiplier``.
        """
        if self.fn is jnp.less_equal or self.fn is jnp.greater_equal:
            a, b = self.args
            if not isinstance(a, Placeholder):  # `2.0 <= x` reached here as x >= 2.0 already; this is defensive
                a, b = b, a
                sense = "ge" if self.fn is jnp.less_equal else "le"
            else:
                sense = "le" if self.fn is jnp.less_equal else "ge"
            return AugLagConstraint(a, b, sense, mu=mu, every=every)
        if self.fn is jnp.less or self.fn is jnp.greater:
            op = "<" if self.fn is jnp.less else ">"
            raise ValueError(
                f"auglag: a strict `{op}` has no optimum (it sits on the excluded boundary); write `{op}=` instead."
            )
        raise TypeError(
            f".auglag() applies to a comparison `a <= b` / `a >= b` or to jno.le/jno.ge, not to a "
            f"call of {getattr(self.fn, '__name__', self.fn)!r}."
        )

    def __init__(
        self,
        fn: Callable,
        args: Union[list, tuple],
        name: str | None = None,
        reduces_axis: Optional[int] = None,
        kwargs: Optional[Dict] = None,
    ):
        self.fn = fn
        self.args = args if isinstance(args, (list, tuple)) else [args]
        self._name = name
        self.reduces_axis = reduces_axis
        self.kwargs = kwargs
        weak_children = [a for a in self.args if isinstance(a, Placeholder)]
        if not self.reduces:
            _propagate_weak(self, *weak_children)

    @property
    def reduces(self) -> bool:
        """Whether this call reduces an axis — ask this, never ``bool(reduces_axis)``.

        ``reduces_axis`` doubles as the axis *value*, so a falsy-but-real axis reads as "not a
        reduction" under a plain truth test: ``jno.np.mean(x, axis=0)`` stores ``0``, and every
        consumer that tested truthiness therefore treated it as an ordinary call — it kept the
        weak-form mark it should have stopped, and neither the ENGD Gram builder nor
        ``_strip_reduction_inner`` would unwrap it to reach the vector residual.

        ``None`` deliberately stays "not a reduction", because it is genuinely ambiguous: a
        full reduction (``jno.np.sum(x)``, no axis) and the public escape hatch
        (``jno.fn(f, args)``, whose ``reduces_axis`` default is ``None``) both pass it. Telling
        those apart needs a distinct sentinel and a change to ``jno.fn``'s signature; until then
        a full reduction is not registered as one. Pass an explicit axis if you need it to be.
        """
        return self.reduces_axis is not None

    def __repr__(self):
        name = self._name or getattr(self.fn, "__name__", str(self.fn))
        args_str = ", ".join(str(a) for a in self.args)
        return f"{name}({args_str})"

    def copy_with_args(self, new_args):
        """Return a copy of this call with different arguments (same function, name and options).

        Args:
            new_args: the replacement argument list.

        Returns:
            FunctionCall: the new node.
        """
        return FunctionCall(
            fn=self.fn,
            args=new_args,
            name=self._name,
            reduces_axis=self.reduces_axis,
            kwargs=self.kwargs,
        )

    def __call__(self, args):
        """Return a new FunctionCall with the given args."""
        return self.copy_with_args([args])


class Choice(Placeholder):
    """Tunable categorical choice between multiple traced expressions.

    The tuner (:mod:`jno.tuner`) switches between the options; outside a tuning run the ``default``
    option is used.

    Args:
        options: the candidate expressions; constants are wrapped as :class:`Literal`. Must not be empty.
        name: name under which the tuner reports the choice; ``None`` gives ``choice_<id>``.
        default: index of the option used until :meth:`select` picks another.
    """

    def __init__(self, options: Union[list, tuple], name: str | None = None, default: int = 0):
        if not isinstance(options, (list, tuple)) or len(options) == 0:
            raise ValueError("Choice requires a non-empty list/tuple of options")

        self.options = [opt if isinstance(opt, Placeholder) else Literal(opt) for opt in options]
        self.op_id = _next_op_id()
        self.name = name or f"choice_{self.op_id}"
        self.selected = int(default)

        if not (0 <= self.selected < len(self.options)):
            raise ValueError(f"Choice default index {self.selected} out of range for {len(self.options)} option(s)")

    def select(self, index: int) -> "Choice":
        """Select which option this choice evaluates to.

        Args:
            index: position in ``options``; must be in ``range(len(options))``.

        Returns:
            Choice: ``self``, for chaining.

        Raises:
            ValueError: if ``index`` is out of range.
        """
        idx = int(index)
        if not (0 <= idx < len(self.options)):
            raise ValueError(f"Choice index {idx} out of range for {len(self.options)} option(s)")
        self.selected = idx
        return self

    def __repr__(self):
        return f"Choice(name={self.name!r}, selected={self.selected}, n={len(self.options)})"


class ConstantNamespace:
    """Wrapper that allows attribute access to constants (``P.k`` syntax).

    All numeric values are converted to JAX arrays at load time; nested dictionaries become nested
    ``ConstantNamespace`` objects.

    Args:
        tag: name of this namespace (shown in printing and used to build constant tags).
        data: the constants, as a dict or as a path (``str``/``Path``) to a ``.json``, ``.yaml``,
            ``.yml``, ``.toml``, ``.pkl`` or ``.pickle`` file.
    """

    def __init__(
        self,
        tag: str | None,
        data: Union[dict, str, Path],
        _parent_tag: str | None = None,
    ):
        self._tag = tag
        self._full_tag = f"{_parent_tag}.{tag}" if _parent_tag else tag
        self._data = self._load_and_convert(data)
        self._constants: Dict[str, Any] = {}

    def _load_and_convert(self, data: Union[dict, str, Path]) -> dict:
        """Load data from dict or file path and convert values to JAX arrays."""
        raw_data = self._load_data(data)
        return self._convert_to_jax(raw_data, self._full_tag)

    @staticmethod
    def _convert_to_jax(data: dict, parent_tag: str | None = None) -> dict:
        """Recursively convert all numeric values to JAX arrays and dicts to namespaces."""
        converted = {}
        for key, value in data.items():
            converted[key] = ConstantNamespace._convert_value(value, key, parent_tag)
        return converted

    @staticmethod
    def _convert_value(value: Any, key: str | None = None, parent_tag: str | None = None) -> Any:
        """Convert a single value to JAX array if numeric, or ConstantNamespace if dict."""
        # Nested dictionary -> nested ConstantNamespace
        if isinstance(value, dict):
            return ConstantNamespace(key, value, _parent_tag=parent_tag)

        # Already a JAX array
        if isinstance(value, jnp.ndarray):
            return value

        # NumPy array -> JAX array
        try:
            import numpy as np

            if isinstance(value, np.ndarray):
                return jnp.asarray(value)
        except ImportError:
            pass

        # Numeric scalar (int, float)
        if isinstance(value, (int, float)):
            return jnp.asarray(value)

        # List/tuple - check if numeric or contains dicts
        if isinstance(value, (list, tuple)):
            # Check if it contains dicts (don't convert to array)
            if any(isinstance(item, dict) for item in value):
                # Convert each dict to ConstantNamespace, keep others as-is
                return [
                    (
                        ConstantNamespace(f"{key}[{i}]", item, _parent_tag=parent_tag)
                        if isinstance(item, dict)
                        else ConstantNamespace._convert_value(item, f"{key}[{i}]", parent_tag)
                    )
                    for i, item in enumerate(value)
                ]
            # Check if it's numeric (could be nested arrays)
            if ConstantNamespace._is_numeric_sequence(value):
                return jnp.asarray(value)
            # Otherwise keep as-is (e.g., list of strings)
            return value

        # Non-numeric (strings, etc.) -> keep as-is
        return value

    @staticmethod
    def _is_numeric_sequence(seq) -> bool:
        """Check if a sequence contains only numeric values (possibly nested)."""
        if not seq:
            return True

        for item in seq:
            if isinstance(item, (int, float)):
                continue
            elif isinstance(item, (list, tuple)):
                if not ConstantNamespace._is_numeric_sequence(item):
                    return False
            else:
                # numpy arrays are numeric
                try:
                    import numpy as np

                    if isinstance(item, (np.ndarray, np.generic)):
                        continue
                except ImportError:
                    pass

                # JAX arrays are numeric
                if isinstance(item, jnp.ndarray):
                    continue

                return False
        return True

    def _load_data(self, data: Union[dict, str, Path]) -> dict:
        """Load data from dict or file path."""
        # Already a dict
        if isinstance(data, dict):
            return data

        # Convert to Path
        path = Path(data)

        if not path.exists():
            raise FileNotFoundError(f"Constant file not found: {path}")

        suffix = path.suffix.lower()

        # JSON
        if suffix == ".json":
            return self._load_json(path)

        # YAML
        elif suffix in (".yaml", ".yml"):
            return self._load_yaml(path)

        # TOML
        elif suffix == ".toml":
            return self._load_toml(path)

        # Pickle (for numpy arrays, etc.)
        elif suffix in (".pkl", ".pickle"):
            return self._load_pickle(path)

        # NumPy .npz
        elif suffix == ".npz":
            return self._load_npz(path)

        # NumPy .npy (single array - wrap in dict)
        elif suffix == ".npy":
            return self._load_npy(path)

        else:
            raise ValueError(
                f"Unsupported file format: '{suffix}'. "
                f"Supported formats: .json, .yaml, .yml, .toml, .pkl, .pickle, .npz, .npy"
            )

    @staticmethod
    def _load_json(path: Path) -> dict:
        """Load JSON file."""
        with open(path, "r") as f:
            return json.load(f)

    @staticmethod
    def _load_yaml(path: Path) -> dict:
        """Load YAML file."""
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError:
            raise ImportError("PyYAML is required to load .yaml/.yml files. Install with: pip install pyyaml")

        with open(path, "r") as f:
            return yaml.safe_load(f)

    @staticmethod
    def _load_toml(path: Path) -> dict:
        """Load TOML file."""
        try:
            # Python 3.11+ has tomllib in stdlib
            import tomllib

            with open(path, "rb") as f:
                return tomllib.load(f)
        except ImportError:
            try:
                import toml  # type: ignore[import-untyped]

                with open(path, "r") as f:
                    return toml.load(f)
            except ImportError:
                raise ImportError("toml package is required to load .toml files. Install with: pip install toml")

    @staticmethod
    def _load_pickle(path: Path) -> dict:
        """Load pickle file."""
        import pickle

        with open(path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict):
            raise TypeError(f"Pickle file must contain a dict, got {type(data).__name__}")
        return data

    @staticmethod
    def _load_npz(path: Path) -> dict:
        """Load NumPy .npz file."""
        try:
            import numpy as np
        except ImportError:
            raise ImportError("NumPy is required to load .npz files.")

        npz = np.load(path, allow_pickle=True)
        return dict(npz)

    @staticmethod
    def _load_npy(path: Path) -> dict:
        """Load NumPy .npy file (single array, wrapped in dict with filename as key)."""
        try:
            import numpy as np
        except ImportError:
            raise ImportError("NumPy is required to load .npy files.")

        arr = np.load(path, allow_pickle=True)
        key = path.stem  # Use filename without extension as key
        return {key: arr}

    def __getattr__(self, key: str):
        # Avoid recursion for private attributes
        if key.startswith("_"):
            raise AttributeError(key)

        if key not in self._data:
            available = list(self._data.keys())
            raise AttributeError(f"Constant '{self._full_tag}' has no key '{key}'. Available keys: {available}")

        value = self._data[key]

        # If it's already a ConstantNamespace, return it directly
        if isinstance(value, ConstantNamespace):
            return value

        # Lazy creation of Constant objects for leaf values
        if key not in self._constants:
            self._constants[key] = Constant(self._full_tag, key, value)

        return self._constants[key]

    def __getitem__(self, key: str):
        """Support P["key"] syntax as well."""
        try:
            return self.__getattr__(key)
        except AttributeError as e:
            raise KeyError(str(e))

    def __contains__(self, key: str) -> bool:
        """Support 'key in P' syntax."""
        return key in self._data

    def __iter__(self):
        """Iterate over keys."""
        return iter(self._data.keys())

    def keys(self):
        """Return available keys."""
        return self._data.keys()

    def values(self):
        """Return Constant objects or nested namespaces for all keys."""
        return [self.__getattr__(k) for k in self._data.keys()]

    def items(self):
        """Return (key, Constant/ConstantNamespace) pairs."""
        return [(k, self.__getattr__(k)) for k in self._data.keys()]

    def to_dict(self) -> dict:
        """Recursively convert back to a plain dictionary."""
        result: Dict[str, Any] = {}
        for key, value in self._data.items():
            if isinstance(value, ConstantNamespace):
                result[key] = value.to_dict()
            elif isinstance(value, jnp.ndarray):
                result[key] = value
            elif isinstance(value, list):
                result[key] = [item.to_dict() if isinstance(item, ConstantNamespace) else item for item in value]
            else:
                result[key] = value
        return result

    def __repr__(self):
        def format_keys(data, indent=0):
            lines = []
            for key, value in data.items():
                if isinstance(value, ConstantNamespace):
                    lines.append(f"{'  ' * indent}{key}:")
                    lines.extend(format_keys(value._data, indent + 1))
                else:
                    lines.append(f"{'  ' * indent}{key}")
            return lines

        keys_repr = ", ".join(format_keys(self._data))
        return f"ConstantNamespace({self._full_tag}, keys=[{keys_repr}])"

    def __len__(self):
        return len(self._data)


class Constant(Placeholder):
    """Concrete scalar/array embedded in the trace, as read from a :class:`ConstantNamespace`.

    Values are pre-converted to JAX arrays at creation time.

    Args:
        tag: the namespace tag the constant came from.
        key: the constant's key inside that namespace.
        value: the value, already a ``jnp`` array.
    """

    def __init__(self, tag: str | None, key: str | None, value: Any):
        self.tag = tag
        self.key = key
        self.value = value  # Already a jnp.ndarray from ConstantNamespace

    def __repr__(self):
        # Truncate large arrays for display
        if hasattr(self.value, "shape"):
            if self.value.shape == ():
                val_repr = f"{float(self.value)}"
            else:
                val_repr = f"array{self.value.shape}"
        elif isinstance(self.value, (list, tuple)) and len(self.value) > 5:
            val_repr = f"{type(self.value).__name__}[{len(self.value)}]"
        else:
            val_repr = repr(self.value)
        return f"Constant({self.tag}.{self.key}={val_repr})"


class Variable(Placeholder):
    """Independent variable placeholder (e.g. ``x``, ``y``, ``t``).

    Carries the domain tag and dimension index so the solver can bind sampled coordinates when
    evaluating traced expressions. Created by ``domain.variable(...)`` rather than directly.

    For time-dependent problems, spatial variables (``axis='spatial'``) index into the spatial
    context array ``context[tag]`` shaped ``(N, D_spatial)`` (after the outer B and T vmaps peel off
    their axes). The temporal variable (``axis='temporal'``) reads from a separate
    ``context["__time__"]`` entry that is a scalar (after the T vmap).

    Args:
        tag: the domain tag (point set) the variable reads, e.g. ``"interior"``.
        dim: ``[start, stop]`` column slice of the tag's coordinate array; ``stop=None`` runs to the end.
        domain: the domain holding ``tag``; the tag must exist in ``domain.context``.
        axis: ``"spatial"`` or ``"temporal"``.
        fem_meta: optional FEM metadata (element type, node positions) attached by the FEM paths.

    Raises:
        KeyError: if ``tag`` is not in ``domain.context``.
    """

    def __init__(
        self,
        tag: str,
        dim: list,
        domain: Any,
        axis: str = "spatial",
        fem_meta: dict | None = None,
    ):
        self.tag = tag
        self.dim = dim
        self.axis = axis  # 'spatial' or 'temporal'
        self.fem_meta = fem_meta  # Optional dict for FEM-specific metadata (e.g., element type, node positions)
        if tag in domain.context.keys():
            self.size = dim[1] - dim[0] if dim[1] is not None else domain.context[tag].shape[-1]
        else:
            raise KeyError(f"Variable tag '{tag}' not found in domain.context. Available: {list(domain.context.keys())}")
        self._domain = domain  # Reference to parent domain for inference

    def __getitem__(self, key):
        # A Variable that spans several columns (a coordinate array, a coefficient field read from the context)
        # is a per-point vector: `w[1]` is its component 1, as `w[..., 1]` is, not quadrature point 1 -- which
        # `x[1]` on an array would pick, silently giving the wrong value. One column is a per-point scalar and
        # keeps the array meaning, as does any key that is not a single integer.
        if isinstance(key, (int, np.integer)) and not isinstance(key, bool) and self.size > 1:
            return Placeholder.__getitem__(self, (Ellipsis, int(key)))
        return Placeholder.__getitem__(self, key)

    def __repr__(self):
        if self.axis == "temporal":
            return "Var(t)"
        if self.fem_meta is not None:
            support = self.fem_meta.get("support")
            region = self.fem_meta.get("region_id")
            return f"Var({self.tag}[{self.dim}], support={support}, region={region})"
        return f"Var({self.tag}[{self.dim}])"

    def _trainable_coordinate(self, *, name: str | None = None):
        """Promote this spatial coordinate component to a mesh-geometry design variable (per-component
        vertex leaf). Mints a :func:`jno.np.parameter` over this region's mesh vertices, seeded at their
        current positions in this component's axis, and registers it on the domain so ``jno.fem`` scatters
        it into the assembly geometry (``fem_native._apply_coord_params``). See
        ``plans/differentiable-r-adaptivity.md`` (Feature 2)."""
        import numpy as _np

        from ..utils.solver.parametric_helpers import _collect_runtime_parameter_exprs

        dom = self._domain
        axis_idx = int(self.dim[0])  # x=0, y=1, z=2 (the component slice [i, i+1])
        pts = _np.asarray(dom.mesh.points)
        ids = _np.asarray(self._region_vertex_ids(dom, self.tag, pts), dtype=int)
        if ids.size == 0:
            raise ValueError(f"Variable.trainable(): region {self.tag!r} has no mesh vertices to make trainable.")

        param = self._seeded_parameter(jnp.asarray(pts[ids, axis_idx]), name)
        # Canonical runtime-parameter name -- the same key the assembler uses to read the value from ``args``.
        _named: dict = {}
        _collect_runtime_parameter_exprs(param, _named)
        pname = next(iter(_named))

        registry = getattr(dom, "_trainable_coords", None)
        if registry is None:
            registry = []
            dom._trainable_coords = registry
        # `tag` as well as `ids`: a vertex INDEX is meaningless the moment a remesh changes the node
        # set, while the region it came from still names the same piece of boundary, so an adaptive
        # march can re-derive which vertices are movable instead of losing them.
        registry.append({"ids": ids, "axis": axis_idx, "expr": param, "name": pname, "tag": self.tag})
        return param

    @staticmethod
    def _region_vertex_ids(dom, tag, pts):
        """Mesh-vertex ids of region ``tag`` for coordinate trainability -- interior OR boundary.

        Three routes, in order:

        1. A ``where=`` predicate, applied to **all** nodes (not intersected with the domain boundary
           as the Dirichlet location fn is), so an interior region selects its interior vertices.
        2. The assembler's region resolver -- polygon tags (``domain.region(name, polygon)``) and
           named boundaries with a location function.
        3. The mesh's own tag, ``domain.tag_indices[tag]``.

        Route 3 is what makes the built-in ``"interior"`` work. On a gmsh / ``jno.shape`` domain it is
        a **volume** tag: it lives in ``tag_indices`` and never in ``_boundary_regions``, and it has no
        location function, so routes 1 and 2 both have nothing to say about it and this used to raise --
        even though ``domain.variable("interior").trainable()`` is the r-adaptivity API's own example.

        A volume tag names **every** vertex of that volume, the ones on its boundary included (gmsh's
        surface tag does; ``Sampled 28 points for 'interior'`` on a 28-node rect is all of them). That is
        the literal reading of "this region's vertices" and is what the mesh-motion driver wants, but it
        does mean the domain outline is free to move. Pass a ``where=`` predicate instead to promote a
        strict subset -- which is also what a topology optimisation wants, since the nodes carrying a
        boundary condition or a load must stay put.
        """
        import numpy as _np

        preds = getattr(dom, "_tag_predicates", {}) or {}
        if preds.get(tag, None) is not None:
            where = preds[tag]
            cols = [jnp.asarray(pts[:, i]) for i in range(pts.shape[1])]
            try:
                hits = where(*cols)  # a (x, y[, z]) predicate over the node coordinates
            except TypeError:
                hits = where(*cols[:2])  # a 2-arg (x, y) predicate on a 3-column mesh
            return list(_np.where(_np.asarray(hits).reshape(-1))[0])

        from ..utils.solver.fem_native import _region_node_ids_from_pts

        try:
            return list(_region_node_ids_from_pts(dom, tag, pts))
        except ValueError:
            # No polygon and no location function. The resolver stays authoritative -- it is tried
            # first and its answer is never overridden -- so this branch changes nothing that already
            # worked; it only fills the case that used to be a dead end.
            ids = _np.asarray((getattr(dom, "tag_indices", None) or {}).get(tag, ()), dtype=int).reshape(-1)
            if ids.size:
                return list(ids)
            raise


class TensorTag(Placeholder):
    """Named tensor tag used for parametric inputs or coefficients.

    Backed by arrays attached to the domain; when domains merge, tags stack along the batch dimension.

    Args:
        tag: the name of the attached array.
        domain: the domain the array is attached to.
        dim_index: if set, the node reads only this index of the array's last axis.
    """

    def __init__(self, tag: str, domain=None, dim_index: int | None = None):
        self.tag = tag
        self._domain = domain
        self.dim_index = dim_index  # For slicing multi-dimensional tensors

    def __repr__(self):
        if self.dim_index is not None:
            return f"Tensor({self.tag})[{self.dim_index}]"
        return f"Tensor({self.tag})"


class RegionMask(Placeholder):
    """Per-cell indicator for an interior sub-region, multiplied into a weak term by ``jno.fem`` so the
    term integrates over that region's cells only.

    A cell belongs to the region iff its **centroid** does -- classified once at assembly build time
    against a geometry part (``domain._source_regions`` shapely polygon) or a ``domain.tag`` predicate
    (concrete numpy/shapely, never traced). The volume kernel resolves it from a constant per-cell
    ``volume_var``. It is a leaf (no children) and carries no coordinates, so it composes as a plain
    scalar coefficient: ``RegionMask(region) * weak_term``.
    """

    def __init__(self, region: str):
        self.region = str(region)

    def __repr__(self):
        return f"RegionMask({self.region})"


def region_mask_key(region: str) -> str:
    """The context key under which a point sampler hands :class:`RegionMask` ``region``'s 0/1 membership
    to the trace evaluator."""
    return f"__region_mask__{region}"


class TagMask(Placeholder):
    """Per-**boundary-facet** indicator for a named tag — the surface mirror of :class:`RegionMask`,
    multiplied into a surface term by ``jno.fem`` so a coefficient can vary across ONE boundary term.

    A facet belongs to the tag iff the tag owns it, resolved by the assembler's own facet selection
    (``fem_native._region_faces``) rather than by re-evaluating the tag predicate. That is deliberate:
    it makes ``TagMask("wall")`` select *exactly* the facets a Dirichlet condition bound to ``"wall"``
    pins, and it avoids re-running a tolerance-tight predicate under float32, where ``x > 1 - 1e-9``
    rounds to ``x > 1.0`` and silently matches nothing (see ``domain.tag_node_mask``).

    It is a leaf (no children) and carries no coordinates, so it composes as a plain scalar
    coefficient: ``TagMask(tag) * surface_term``. Built by :meth:`jno.domain.attach`.

    Surface terms only. In a **volume** term there is no facet to indicate, and the evaluator raises
    rather than integrating over the whole boundary or silently contributing nothing.
    """

    def __init__(self, tag: str):
        self.tag = str(tag)

    def __repr__(self):
        return f"TagMask({self.tag})"


class BinaryOp(Placeholder):
    """Binary arithmetic/elementwise op (e.g., +, -, *, /, **).

    Stores the operator string plus left/right operands so evaluation and
    visualization can rebuild the expression tree.
    """

    def __init__(self, op: str, left: Placeholder, right: Placeholder):
        self.op = op
        self.left = left
        self.right = right
        _propagate_weak(self, left, right)

    def __repr__(self):
        return f"({self.left} {self.op} {self.right})"


class Tracker(Placeholder):
    """Wraps an expression to be monitored during training without contributing to the loss.

    Built by :meth:`Placeholder.tracker`.

    Args:
        expr: the expression to evaluate.
        interval: evaluate every ``interval`` epochs (>= 1).
        reduce: optional callable applied to the evaluated numpy array to produce a scalar for W&B
            and the progress line; ``None`` uses ``np.mean`` for non-scalar outputs.
    """

    def __init__(self, expr: Placeholder, interval: int = 1, reduce=None):
        self.expr = expr
        self.interval = interval
        self.reduce = reduce
        self.op_id = _next_op_id()

    def __repr__(self):
        return f"Tracker({self.expr!r}, interval={self.interval})"


_SENSE_OP = {"le": "<=", "ge": ">=", "eq": "=="}


class Constraint(Placeholder):
    """Wraps an expression that is a **constraint**, not a loss to minimise.

    ``jno.core`` evaluates it exactly like a constraint entry -- same compiled function, same
    differentiation -- so its value and gradient are available to a constrained optimiser. What it
    does *not* do is enter the loss the optimiser descends. That distinction is the whole point:
    summing a constraint into the objective makes it a soft penalty, which double-counts against an
    optimiser (MMA, OC, SQP) that already handles it in the dual.

    ``sense`` is ``"le"`` (``expr <= bound``), ``"ge"`` or ``"eq"`` (``expr == bound``, enforced only
    through :meth:`auglag`); the stored residual is normalised to the ``g <= 0`` convention (``g == 0``
    for an equality), so a consumer never has to branch on ``le`` versus ``ge``.

    Contrast with :class:`Tracker`, which is also kept out of the loss but is evaluated by a
    *separate* function on an interval, is not differentiated, and is invisible to the optimiser.
    """

    def __init__(self, expr: Placeholder, bound: float = 0.0, sense: str = "le"):
        if sense not in ("le", "ge", "eq"):
            raise ValueError(f"Constraint: sense must be 'le', 'ge' or 'eq', got {sense!r}.")
        from .views import _VIEW_TYPES

        # a typed view (u.scalar, or an expression of frozen fields that stays a view) is its Placeholder here,
        # as in jno.np.* and jno.core.eval: the evaluator has no handler for the view wrapper
        expr = expr._expr if isinstance(expr, _VIEW_TYPES) else expr
        self.expr = expr
        self.bound = bound
        self.sense = sense
        # g <= 0 when feasible, whichever way the user wrote it; g == 0 for an equality.
        self.residual = (bound - expr) if sense == "ge" else (expr - bound)
        self.op_id = _next_op_id()

    def __repr__(self):
        return f"Constraint({self.expr!r} {_SENSE_OP[self.sense]} {self.bound})"

    def auglag(self, mu: float = 10.0, every: int = 100) -> "AugLagConstraint":
        """Enforce this constraint by an augmented Lagrangian, so ANY optimiser can be used.

        The constraint stays a reported row; a multiplier penalty is added to the loss, and every
        ``every`` steps the multiplier is updated from the current violation (method of
        multipliers, Nocedal & Wright 2006, Sec. 17.4). An equality ``jno.eq`` gets the same treatment
        with a multiplier of either sign (Sec. 17.3). ``mu`` is the starting penalty weight; it
        grows tenfold while the violation stops shrinking. The design between updates may violate
        the constraint: feasibility comes as the multiplier converges, unlike with ``mma``/``gcmma``.
        The multiplier is ``.multiplier`` (evaluate it with ``crux.eval``)::

            jno.core([loss, jno.le(volume, 0.4).auglag(mu=10.0, every=100)]).solve(5000)

        Args:
            mu: Starting penalty weight (> 0), in units of the objective per unit violation squared.
            every: Optimiser steps between multiplier updates: enough for the optimiser to settle
                on the current augmented loss (a quasi-Newton optimiser needs far fewer than Adam).
        """
        return AugLagConstraint(self.expr, self.bound, self.sense, mu=mu, every=every)


class AugLagConstraint(Constraint):
    """A :class:`Constraint` enforced by an augmented Lagrangian, built by :meth:`Constraint.auglag`.

    ``jno.core`` keeps it as the constraint row it is and adds :attr:`penalty`, the multiplier term,
    to the loss UNAVERAGED (the multiplier update reads its exact gradient). It is an ordinary
    expression marked ``_auglag_penalty``, so its multiplier parameter is collected like any other.
    ``multiplier`` is the Lagrange multiplier as a node.

    Args:
        expr: the constrained expression.
        bound: the bound it is compared against.
        sense: ``"le"`` (``expr <= bound``), ``"ge"`` or ``"eq"``.
        mu: Starting penalty weight (> 0), in units of the objective per unit violation squared.
            It grows tenfold while the violation stops shrinking.
        every: Optimiser steps between multiplier updates: enough for the optimiser to settle on the
            current augmented loss (a quasi-Newton optimiser needs far fewer than Adam).
    """

    def __init__(self, expr, bound=0.0, sense="le", *, mu: float = 10.0, every: int = 100):
        super().__init__(expr, bound, sense)
        from ..optimizers.auglag import penalty

        self.mu, self.every = float(mu), int(every)
        self.state, psi = penalty(
            self.residual, mu=mu, every=every, name=getattr(expr, "_user_name", None), equality=sense == "eq"
        )
        self.multiplier = self.state[0]
        psi._auglag_penalty = True
        self.penalty = psi

    def __repr__(self):
        return f"AugLagConstraint({self.expr!r} {_SENSE_OP[self.sense]} {self.bound}, mu={self.mu}, every={self.every})"


class Model(Placeholder):
    """Wrapper for user-defined Equinox models: the object ``jno.nn(...)`` returns.

    Allows using any Equinox module within the jNO trace. Calling it on Variables gives a
    :class:`ModelCall`; training options (``optimizer``, ``freeze``, ``lora``, ``initialize``, ...) are
    set on the model or, chained, on the call::

        class MLP(eqx.Module):
            ...
            def __call__(self, x, y, *, key=None):
                z = jnp.concat([x, y], axis=-1)
                ...
                return z

        uv_net = jno.nn(MLP(..., key=key))
        u = uv_net(x, y)[..., 0]

    Args:
        module: an Equinox module instance (already constructed), or a callable / Flax ``nn.Module``
            for backward compatibility.
        name: display name in logs and ``jno.info``; empty uses the module's class name.
        weight_path: optional checkpoint to load at initialisation (same forms as :meth:`initialize`).
    """

    def __init__(self, module: Any, name: str = "", weight_path: str | None = None):
        self.module = module
        self.name = name
        self.input_dim = None
        self.weight_path = weight_path
        self.layer_id = _next_op_id()
        self.show = True  # Whether or not to print the model

        # ── training config (plain Python, not JAX arrays) ──
        self._frozen: bool = False
        self._lora_config: list[dict] | None = None  # [{"target", "rank", "alpha", "wrappers"}, ...]
        self._opt_fn = None  # optax optimizer factory / instance
        self._lr = LearningRateSchedule(1.0)
        self._bayesian_cfg = None  # {"factory", "kernel_kwargs", "prior", "warmup", "keep", "thin"}
        self._vi_cfg = None  # {"factory", "optimizer", "num_samples", "posterior_draws", "prior"}
        self._posterior_samples_pytree = None  # stacked module pytree, leading axis = N; populated by solve()
        # Per-step blackjax info aggregated post-solve into a
        # ``{field_name: (K, N) array}`` dict — populated for HMC-family
        # kernels (NUTS/HMC: is_divergent, acceptance_rate, energy; MALA:
        # acceptance_rate).  ``None`` for SG-MCMC / VI / non-Bayesian.
        self._posterior_diagnostics: dict | None = None
        self._dtype = None  # target dtype (e.g. jnp.bfloat16) or None
        self._param_mask = None  # current mask scope for grouped optimizer/lr calls
        self._trainable_param_mask = None  # persistent trainability mask used by mask(...).freeze()
        self._lora_param_mask = None  # param mask passed to mask().lora() → restricts which modules get LoRA
        self._mask_scope_pending: bool = False  # transient flag for mask(...).optimizer()/scale() group scoping
        self._param_groups: list = []  # [{target, mask, opt_fn, lr}] for per-group optimizer config
        self._weight_tree = None  # pretrained weights as a pytree (alternative to weight_path file)
        self._initialize_mask = None  # optional bool pytree consumed by initialize() for partial preload
        self._initializer_fn = None  # callable initializer used at compile time
        self._initializer_key = None  # optional PRNG key for callable initializer
        # Phase 12 — logdensity-aware initializer (jno.bayesian.pathfinder, future Laplace, …).
        # Detected by .initialize() via the requires_logdensity = True marker.
        # Runs *inside* solve() after the loss is built but before the kernel state is finalised.
        self._bayesian_initializer = None
        self._bayesian_initializer_key = None
        self._tunable_opts: Dict[str, list] = {}  # per-model tunable options for sweeps

    # ── public API ───────────────────────────────────────────

    @property
    def params(self):
        """The wrapped Equinox module, i.e. :attr:`module`: always the current (post-training) weights."""
        return self.module

    @property
    def posterior_samples(self):
        """Post-warmup MCMC samples for this model, or ``None`` if it was not
        configured with :meth:`bayesian`.

        Returns the stacked module pytree (leading axis = number of kept
        samples).  For :func:`jno.np.parameter` models, the single-leaf
        ``_Parameter(value=…)`` wrapper is unwrapped to a plain array, so
        ``a.posterior_samples`` has shape ``(N, *a_shape)`` directly.
        """
        pytree = getattr(self, "_posterior_samples_pytree", None)
        if pytree is None:
            return None
        if getattr(self, "_is_jno_scalar_parameter", False):
            return pytree.value
        return pytree

    @property
    def posterior_diagnostics(self):
        """Per-step blackjax kernel info aggregated across the chain.

        Returns a ``{field: (K, N) array}`` dict — one entry per field
        the kernel surfaces:

        * **NUTS / HMC** — ``is_divergent`` (bool), ``acceptance_rate``
          (float), ``energy`` (float).
        * **MALA** — ``acceptance_rate`` only.
        * **SG-MCMC / VI** — ``None``: those kernels expose no
          per-step info object.

        Returns ``None`` if this model is not Bayesian, or if its
        kernel doesn't surface per-step diagnostics.  Inspect
        ``is_divergent`` first — non-zero counts mean the integrator
        is repeatedly failing and the chain cannot be trusted at the
        posted ``step_size`` / ``inverse_mass_matrix``.
        """
        return getattr(self, "_posterior_diagnostics", None)

    def __call__(self, *args) -> "ModelCall":
        """Call this module with variables and return a traced ``ModelCall``."""
        return ModelCall(self, list(args))

    def __repr__(self):
        return f"Model({type(self.module).__name__})"

    def dont_show(self):
        """If called will NOT display the network architecture."""
        self.show = False
        return self

    def summary(self):
        """Print and persist a complete model-control summary.

        The summary is always printed to stdout. If a default jNO logger is
        active, the same content is appended to ``<logger.path>/log.log``.

        Returns:
            self (for chaining).
        """
        log = get_logger(use_default=True)

        # Basic identity
        module_name = type(self.module).__name__
        lines = [
            f"Model Summary (layer {self.layer_id})",
            "=" * 60,
            f"name:                 {self.name or module_name}",
            f"module_type:          {module_name}",
            f"show_architecture:    {self.show}",
            "",
            "Training Controls",
            "-" * 60,
            f"frozen:               {self._frozen}",
            f"dtype:                {self._dtype}",
            f"optimizer:            {getattr(self._opt_fn, '__name__', str(self._opt_fn))}",
            f"lr_schedule:          {self._lr}",
            f"lora_config:          {self._lora_config}",
            f"mask_scope_pending:   {self._mask_scope_pending}",
            "",
            "Initialization",
            "-" * 60,
            f"weight_path:          {self.weight_path}",
            f"weight_tree_set:      {self._weight_tree is not None}",
            f"initialize_mask_set:  {self._initialize_mask is not None}",
            f"initializer_fn_set:   {self._initializer_fn is not None}",
            f"initializer_key_set:  {self._initializer_key is not None}",
            "",
            "Mask Diagnostics",
            "-" * 60,
            f"mask_active:          {self._param_mask is not None}",
            f"trainable_mask_set:   {self._trainable_param_mask is not None}",
            f"lora_mask_set:        {self._lora_param_mask is not None}",
            "",
            "Parameter Groups",
            "-" * 60,
            f"num_groups:           {len(self._param_groups)}",
        ]

        for i, g in enumerate(self._param_groups):
            target = g.get("target")
            opt_fn = g.get("opt_fn")
            lr = g.get("lr")
            mask = g.get("mask")
            n_true = None
            try:
                leaves = jax.tree_util.tree_leaves(mask) if mask is not None else []
                n_true = sum(1 for x in leaves if isinstance(x, bool) and x)
            except Exception:
                n_true = None
            lines.append(
                f"  [{i}] target={target!r}, opt={getattr(opt_fn, '__name__', str(opt_fn))}, "
                f"scale={lr}, matched_leaves={n_true}"
            )

        # Param summary
        try:
            leaves = jax.tree_util.tree_leaves(self.module)
            arr_leaves = [leaf for leaf in leaves if eqx.is_array(leaf)]
            n_params = int(sum(int(leaf.size) for leaf in arr_leaves))
            lines.extend(
                [
                    "",
                    "Parameters",
                    "-" * 60,
                    f"array_leaves:         {len(arr_leaves)}",
                    f"total_parameters:     {n_params}",
                ]
            )
        except Exception as exc:
            lines.extend(
                [
                    "",
                    "Parameters",
                    "-" * 60,
                    f"count_failed:         {exc}",
                ]
            )

        # Always print summary to stdout.
        for line in lines:
            print(line)

        # Also append to files under the active logger path when available.
        summary_file = None
        try:
            if getattr(log, "path", None) is not None:
                summary_file = Path(log.path) / "mode_summary.txt"
        except Exception:
            summary_file = None

        if summary_file is not None:
            try:
                summary_file.parent.mkdir(parents=True, exist_ok=True)
                with open(summary_file, "a", encoding="utf-8") as f:
                    for line in lines:
                        f.write(f"{line}\n")
                    f.write("\n")
                print(f"Model summary appended to {summary_file}")
            except Exception as exc:
                print(f"Model summary could not be written to summary file: {exc}")

        return self

    def flow(
        self,
        x0: Any,
        *cond: Any,
        time: Any,
        save: bool = False,
        noise: Any = None,
        key: Any = None,
    ) -> Any:
        r"""March this network as an ODE **velocity field**: :math:`dx/dt = v(x, t, \ldots)`.

        The network is called as ``v(x, t, *cond)`` -- state first, time second -- and must return the
        same pytree structure as the state.

        Args:
            x0: Initial state. Any **pytree** of arrays; the trailing axis is the feature axis, so a
                scalar field over ``N`` points is ``(N, 1)``, not ``(N,)``. Pass it explicitly rather
                than drawing it inside: it is the thing an inverse problem optimises.
            *cond: Extra arguments forwarded to the network unchanged every step -- a class label, a
                physics parameter, a coefficient field.
            time: The grid POINTS, as an array/sequence (the primary form) or a ``(t0, t1, n)``
                triple. Step sizes are the consecutive differences, so a non-uniform schedule needs
                no extra argument and a **decreasing** grid marches backwards, mapping data to its
                latent. ``n`` counts points, matching ``domain(time=...)``, and must be a Python int
                -- it is the scan length.
            save: Return the whole trajectory (leading axis ``len(time)``) instead of the endpoint.
            noise: A ``jno.noise`` spec turning the march into an **SDE** -- the deterministic step
                plus ``draw * sqrt(|dt|)``, redrawn independently at every step. Here the node names
                a *distribution*, not a draw: its shape comes from the state, so ``ndim=`` and
                ``like=`` are rejected. Its parameters may be **schedules** -- callables of the march
                time -- which is what an SDE sampler's ``sigma_t`` needs::

                    v.flow(x0, time=ts, key=k,
                           noise=jno.noise.gaussian(std=lambda t: 0.3 * jnp.sqrt(t / (1 - t))))

            key: PRNG key for *noise*. Required on the eager path, where there is no solver key to
                inherit; inside a term list the solver's step key is used and this may be omitted.

        Returns:
            Any: The final state (same pytree structure as *x0*), or the whole trajectory when
                *save* is set -- each leaf gaining a leading axis of ``len(time)``. Returns a
                :class:`Flow` node instead when *x0* or any *cond* is symbolic, in which case the
                march composes into a ``jno.core([...])`` term list::

                x  = v.flow(x0_array, time=ts)                        # sample after training
                xg = v.flow(jno.noise.gaussian(ndim=2), time=ts)      # inside a constraint

        Limitations:
            Heun's method, fixed step, explicit -- no adaptive control and no error estimate, so the
            step count is the accuracy knob: second order for the ODE, strong order 1/2 with ``noise=``
            (the Euler--Maruyama increment sets it). No log-density: that needs the divergence of ``v`` with
            respect to the state, which :func:`jno.np.divergence` (defined over coordinate
            ``Variable``\ s) does not provide. Dropout must be off: the network is handed the evaluation key unchanged at every
            step -- only the SDE increment folds in the step index -- so a mask would repeat
            rather than resample.
            Reverse mode stores every step, so a march inside a training loss costs its step count in
            both compute and activation memory -- ``core.solve(checkpoint_gradients=True)`` trades
            ~30 % compute back for the memory.
        """
        ts = resolve_flow_times(time)
        _validate_flow_noise(noise, key)
        if any(isinstance(a, Placeholder) for a in (x0, *cond)):
            return Flow(self, x0, cond, ts, save, noise=noise, key=key)

        # Concrete initial state: run it now. Routed through the evaluator rather than calling the
        # Equinox module directly so that freeze / lora / dtype apply exactly as they do in training.
        from ..trace_evaluator import TraceEvaluator

        evaluator = TraceEvaluator({self.layer_id: self.params})
        ctx = TraceEvaluator._EvalCtx(context={}, var_bindings={}, key=None)
        n_args = 2 + len(cond)

        def apply(state, t):
            return evaluator._apply_model(self, [state, t, *cond], [False] * n_args, ctx)

        if noise is not None and key is None:
            raise ValueError(
                "flow(noise=...) needs key= on the eager path. A concrete initial state marches "
                "outside the solver, so there is no step key to inherit; without one the march would "
                "silently drop the noise and return a deterministic ODE result labelled as an SDE. "
                "Pass key=jax.random.PRNGKey(seed)."
            )
        return march_velocity(apply, x0, ts, save, diffusion=_diffusion_from_noise(noise), key=key)

    # ── finetuning helpers ───────────────────────────────────

    def freeze(self):
        """Mark this model as frozen (not trained).

        When preceded by ``mask(...)``, only the currently selected
        parameters are frozen and everything else remains trainable::

            NN.mask(param_mask).freeze()         # True leaves frozen, False leaves trainable
            NN.freeze()                          # whole model frozen

        Order matters: ``mask()`` must be called before ``freeze()``.
        """
        if self._mask_scope_pending and self._param_mask is not None:
            # mask(...).freeze(): invert the current scope mask so
            # selected=True leaves become frozen (False), and non-selected
            # leaves remain trainable (True).
            self._trainable_param_mask = jax.tree_util.tree_map(
                lambda x: (not x) if isinstance(x, bool) else False,
                self._param_mask,
            )
            self._mask_scope_pending = False
            self._frozen = False
        else:
            self._trainable_param_mask = None
            self._frozen = True
            self._mask_scope_pending = False
        return self

    def unfreeze(self):
        """Unfreeze this model so it is trained normally."""
        self._frozen = False
        self._trainable_param_mask = None
        return self

    def derives(self, expr):
        """Take this parameter's value from ``expr`` each solve instead of training it.

        A coupled problem has coefficients that are neither constants nor unknowns: they are
        *computed* from the rest of the state. The ohmic loss driving a thermal solve is the
        canonical one -- it is whatever the electromagnetic solve just produced, and re-deriving it
        is the coupling::

            q = jno.np.parameter(qs, name="q").derives(jno.fn(cell_loss, [rho]))
            fem = jno.fem([d.k * grad(T) . grad(s) - q * s, T(sink) - 300.0])

        ``expr`` is a trace EXPRESSION, not a value and not a callable: a graph description, so
        nothing is captured and nothing is stored. It is dispatched wherever the parameter would
        have been read, which is once per solve at the whole-field level -- never inside the element
        kernel -- so it may return the parameter's full array and the usual per-cell/per-node
        threading applies to the result unchanged.

        That is what makes the coupling jittable. A value handed over by mutation (``.update(...)``)
        would have to be a tracer to carry a gradient, and a tracer stored on a python object
        belongs to the trace that made it -- reusing one later raises ``UnexpectedTracerError``,
        far from the cause. An expression has no such problem, and it also keeps the coupling part
        of the problem statement rather than an ordering of calls.

        A derived parameter is **not trained**: it carries no design freedom of its own, so it takes
        no optimizer and needs no bounds. It stays a *runtime* parameter rather than a frozen
        coefficient, because its value still changes every solve.
        """
        self._derived_expr = expr
        self._frozen = True  # not a design variable: its value is computed, never searched
        self._trainable_param_mask = None
        self._mask_scope_pending = False
        return self

    def constrain(self, transform: Callable) -> "Model":
        """Apply a paramax reparameterization to trainable parameter leaves.

        Parameters are stored in their unconstrained form and transformed by
        ``transform`` before every forward pass via ``paramax.unwrap()``,
        which jno's training loop calls automatically.

        When preceded by ``mask(...)``, only leaves where the mask is ``True``
        are wrapped — all other leaves remain unconstrained::

            k_net.mask(output_mask).constrain(jax.nn.softplus)  # output layer only
            k_net.constrain(jax.nn.softplus)                    # all parameters

        Args:
            transform: A jit-compatible callable (e.g. ``jax.nn.softplus``,
                ``jax.nn.sigmoid``).

        Returns:
            self  (for chaining)
        """
        import paramax as _pm

        use_mask = self._mask_scope_pending and self._param_mask is not None
        mask = self._param_mask if use_mask else None
        self._mask_scope_pending = False

        def _wrap(leaf, selected=True):
            if eqx.is_inexact_array(leaf) and selected:
                return _pm.Parameterize(transform, leaf)
            return leaf

        if mask is not None:
            self.module = jax.tree_util.tree_map(_wrap, self.module, mask)
        else:
            self.module = jax.tree_util.tree_map(lambda leaf: _wrap(leaf), self.module)
        return self

    def mask(self, param_mask=None):
        """Set the current mask scope using an explicit boolean pytree mask.

        ``param_mask`` must mirror the parameter tree structure and contain
        boolean leaves where ``True`` selects leaves in the masked scope.

        This scope is consumed by grouped optimizer/lr calls and by
        ``mask(...).freeze()``.  It is also read by ``u.grad(net.mask(...))``
        to restrict the Jacobian to only the selected parameters.

        Example::

            import equinox as eqx, jax

            all_false = jax.tree_util.tree_map(lambda _: False, model.module)
            param_mask = eqx.tree_at(
                lambda m: (m.layers[0].weight, m.layers[0].bias),
                all_false, (True, True),
            )
            model.mask(param_mask).optimizer(optax.adam(1e-3))
            J = crux.eval([u.grad(model.mask(param_mask))])[0]  # (N, P_selected)
        """
        self._param_mask = param_mask
        self._mask_scope_pending = self._param_mask is not None
        return self

    def lora(
        self,
        rank: int = 4,
        alpha: float = 1.0,
        *,
        target: str | None = None,
        wrapper: type[LoRAWrapper] | Sequence[type[LoRAWrapper]] | None = None,
        specs: list[dict] | None = None,
    ):
        """Enable LoRA fine-tuning for this model.

        Two calling conventions:

        1. **Uniform**::

               NN.lora(rank=8, alpha=16)
               NN.lora(rank=4, wrapper=MyConvAdapter)          # custom adapter
               NN.lora(rank=4, wrapper=[LoRALinear, MyConv])   # tried in order

        2. **Per-target** — different rank/alpha/adapter per layer group::

               NN.lora(specs=[
                   {"target": "encoder", "rank": 4,  "alpha": 1.0},
                   {"target": "conv",    "rank": 8,  "alpha": 2.0, "wrapper": MyConvAdapter},
               ])

           Each ``target`` is a regex matched against the pytree path.
           The first matching spec wins.

        By default only the low-rank adapters are trained; base weights are
        frozen.  Layers that are NOT wrapped by LoRA remain fully trainable.
        Call ``freeze()`` before ``lora()`` to also freeze any parameters
        outside LoRA-wrapped layers::

            NN.freeze().lora(rank=8, alpha=16)

        Use ``mask(M)`` to restrict which layers receive LoRA adapters::

            NN.mask(M).lora(rank=8, alpha=16)  # only M-selected layers are wrapped

        Args:
            rank: LoRA rank (uniform mode).
            alpha: LoRA scaling factor (uniform mode).
            target: Regex to restrict *which layers get LoRA adapters* (uniform
                mode only).  Layers whose pytree path does not match are left
                completely untouched.  Use ``specs=`` for per-group targeting.
            wrapper: Adapter class or list of classes to try in order.
                Defaults to ``(LoRALinear, LoRAConv)`` — wraps both linear
                and conv layers.  Pass a single class or list to override.
            specs: Per-target specs (per-target mode).  Each dict has keys
                ``target`` (str regex), ``rank`` (int), ``alpha`` (float),
                and optionally ``wrapper``.
        """
        if self._mask_scope_pending and self._param_mask is not None:
            self._lora_param_mask = self._param_mask
        else:
            self._lora_param_mask = None
        # lora() always clears any stale freeze mask — it overrides mask().freeze() semantics.
        self._trainable_param_mask = None
        self._mask_scope_pending = False

        default_wrappers = _normalize_wrappers(wrapper)

        if specs is not None:
            self._lora_config = [
                {
                    "target": s.get("target"),
                    "rank": s["rank"],
                    "alpha": s["alpha"],
                    "wrappers": _normalize_wrappers(s["wrapper"]) if "wrapper" in s else default_wrappers,
                }
                for s in specs
            ]
        else:
            self._lora_config = [{"target": target, "rank": rank, "alpha": alpha, "wrappers": default_wrappers}]

        return self

    def optimizer(self, opt_fn: Any):
        """Attach an optimizer to this model.

        When preceded by ``mask(param_mask)``, the optimizer applies only
        to matching parameters; everything else uses the global optimizer
        (set via a bare ``optimizer()`` call)::

            NN.mask(mask_decoder).optimizer(optax.adam)  # decoder group
            NN.mask(mask_encoder).optimizer(optax.sgd)   # encoder group
            NN.optimizer(optax.adam)                   # global fallback

        Bake the learning rate into the optax optimizer (e.g. ``optax.adam(1e-3)``);
        use :meth:`scale` to multiply it -- e.g. with a ``dlrs(...)`` schedule for
        loss-adaptive learning-rate scaling. ``mask(...)`` is one-shot, so to scale a
        masked group call ``mask(...)`` again before ``scale(...)``::

            NN.mask(mask_decoder).optimizer(optax.adam(1e-3))
            NN.mask(mask_decoder).scale(my_schedule)

        A bare/global call (not preceded by ``mask(...)``) replaces any
        previously configured parameter groups.

        Args:
            opt_fn: An optax optimizer factory, e.g. ``optax.adam``,
                or an already-constructed transform.
        """
        if getattr(self, "_jno_fixed_by_eager_solve", False):
            # jno.fdm decides what is trainable when `.solve()` runs, and an eager solve already baked this
            # network into its result at the stored weights: an optimizer attached now would train nothing.
            raise RuntimeError(
                "Model.optimizer: this network was already used as a FIXED coefficient by an eager "
                "`jno.fdm(...).solve()` (it had no optimizer then), so an optimizer attached now cannot reach that "
                "result and would train nothing. jno.fdm decides what is trainable when `.solve()` runs: attach "
                "the optimizer before calling `.solve()`."
            )
        if self._mask_scope_pending and self._param_mask is not None:
            # One-shot masked scope: consume mask on this call.
            group = self._get_or_create_group()
            if self._opt_fn is None:
                self._opt_fn = opt_fn
            group["opt_fn"] = opt_fn
            self._mask_scope_pending = False
        else:
            self._opt_fn = opt_fn
            # Global optimizer replacement should discard stale group overrides.
            self._param_groups = []
            self._mask_scope_pending = False

        return self

    def bayesian(
        self,
        kernel_factory,
        *,
        prior=None,
        warmup: int = 500,
        keep: int = 1000,
        thin: int = 1,
        adapt: bool = True,
        num_chains: int = 1,
        init_jitter: float = 0.0,
        likelihood_scale: float = 1.0,
        **kernel_kwargs,
    ):
        """Sample this model's parameters from a posterior via blackjax.

        Mirrors :meth:`optimizer` but uses an MCMC kernel instead of an
        optax update.  The model's parameters become the *position* of a
        chain initialised at the current weights; each training step is
        one transition of ``kernel_factory(logdensity_fn, **kernel_kwargs)``
        for full-data kernels (NUTS/HMC/MALA), or
        ``kernel_factory(grad_estimator, **kernel_kwargs)`` for SG-MCMC
        (SGLD/SGHMC).  jno chooses the dispatch shape by inspecting the
        factory's signature.

        After :meth:`jno.core.core.solve` returns, the chain is available
        on the model via :attr:`posterior_samples` — a pytree mirroring
        the model parameters with a leading sample axis of length
        ``keep // thin``.

        Example — NUTS on a scalar PDE coefficient::

            import blackjax, jax.numpy as jnp
            a = jno.np.parameter((1,), key=jax.random.PRNGKey(0), name="a")
            a.bayesian(
                blackjax.nuts,
                step_size=1e-2,
                inverse_mass_matrix=jnp.ones(1),
                warmup=500,
                keep=1000,
            )
            crux = jno.core([residual.mse])
            crux.solve(2000)
            chain = a.posterior_samples            # (1000, 1)

        Example — SGLD on a small MLP (BNN PINN)::

            import blackjax
            net = jno.nn.wrap(foundax.mlp(...))
            net.bayesian(blackjax.sgld, step_size=1e-5, warmup=2000, keep=1000)

        References:
            * NUTS — Hoffman & Gelman (2014), *The No-U-Turn Sampler*, JMLR
              15(1), 1593-1623.
            * SGLD — Welling & Teh (2011), *Bayesian Learning via Stochastic
              Gradient Langevin Dynamics*, ICML 2011, 681-688.

        Args:
            kernel_factory: A blackjax kernel constructor, e.g.
                ``blackjax.nuts`` or ``blackjax.sgld``.  Any callable that
                takes ``logdensity_fn`` (full-data) or ``grad_estimator``
                (SG-MCMC) as its first positional argument is accepted.
            prior: Optional ``pytree -> float`` log-prior.  Default: a wide
                isotropic Gaussian with σ=10 over all inexact-array leaves.
            warmup: For adaptive HMC-family kernels (``blackjax.nuts`` /
                ``blackjax.hmc``) with ``adapt=True``: number of
                ``blackjax.window_adaptation`` steps run before the main
                loop.  Adapted ``step_size`` and ``inverse_mass_matrix``
                replace the initial values, and the main loop collects
                samples from epoch 0.  For non-adaptive kernels (MALA,
                SGLD, SGHMC) and ``adapt=False``: number of initial outer
                epochs whose samples are discarded.  Default 500.
            keep: Number of post-warmup samples to retain (after thinning).
                Default 1000.
            thin: Keep one sample every ``thin`` post-warmup steps.
                Default 1.
            adapt: When ``True`` (default) and the kernel is in the HMC
                family, ``blackjax.window_adaptation`` runs for ``warmup``
                steps before the main loop and adapts step size + inverse
                mass matrix.  Silently no-op for non-adaptive kernels.
                Set ``False`` to revert to the "discard first N samples"
                semantics with the user-supplied hyperparameters.
            num_chains: Number of parallel MCMC chains run via
                ``jax.vmap``.  Default 1.  Output
                :attr:`posterior_samples` has leading axes ``(K, N, *)``
                regardless of K (arviz / `az.from_dict` compatible).
                All ``.bayesian()`` models in a single :meth:`solve` call
                must share the same ``num_chains``.
            init_jitter: When ``num_chains > 1``, perturb each chain's
                initial position by ``N(0, init_jitter)`` for
                over-dispersion (gives a more conservative R-hat).
                Default 0.0 = all chains start from the same point with
                different PRNG keys.
            likelihood_scale: Multiplier on the negative log-likelihood
                term in the per-step logdensity.  Default ``1.0``.  The
                canonical Gaussian-noise log-likelihood is a *sum* over
                data points; jno's ``residual.mse`` returns a *mean*.
                Pass ``N_obs`` (the data-point count) — or
                ``N_obs / sigma**2`` more generally — to recover the
                correct posterior magnitude.  Without this, MCMC chains
                on multi-thousand-point PINN losses move much more
                slowly than they should and VI is often stuck near the
                prior.
            **kernel_kwargs: Forwarded to ``kernel_factory``.  ``step_size``
                is optional for HMC-family kernels (NUTS / HMC) when
                ``adapt=True`` and ``warmup > 0`` — window adaptation
                picks one.  **Required** for ``adapt=False``, MALA, and
                SG-MCMC.  May include e.g. ``inverse_mass_matrix=``
                (NUTS/HMC), ``num_integration_steps=`` (HMC/SGHMC).

        Returns:
            self, for chaining.
        """
        if int(num_chains) < 1:
            raise ValueError(f"num_chains must be >= 1, got {num_chains}.")
        if float(likelihood_scale) <= 0.0:
            raise ValueError(f"likelihood_scale must be positive, got {likelihood_scale!r}.")
        if getattr(self, "_vi_cfg", None) is not None:
            raise ValueError("Model already has .vi(...) configured; .bayesian() and .vi() are mutually exclusive.")
        cfg = {
            "factory": kernel_factory,
            "kernel_kwargs": dict(kernel_kwargs),
            "prior": prior,
            "warmup": int(warmup),
            "keep": int(keep),
            "thin": int(thin),
            "adapt": bool(adapt),
            "num_chains": int(num_chains),
            "init_jitter": float(init_jitter),
            "likelihood_scale": float(likelihood_scale),
        }
        if self._mask_scope_pending and self._param_mask is not None:
            # Masked branch: register this kernel as a per-group backend
            # on the currently pending ``.mask(M)`` scope.  The remaining
            # leaves (not covered by any group) use the global optimizer
            # (if set via a bare ``.optimizer(...)``), or are frozen.
            group = self._get_or_create_group()
            if group.get("backend") not in (None, "optax"):
                raise ValueError(
                    "Model: this mask scope already has a non-optax backend "
                    f"({group['backend']!r}).  One backend per mask scope."
                )
            group["backend"] = "bayesian"
            group["bayesian_cfg"] = cfg
            self._mask_scope_pending = False
        else:
            # Global branch — unchanged.
            self._bayesian_cfg = cfg
        # `.bayesian()` IS the update — clear any prior `.freeze()` flag so
        # solve() does not skip this model.
        self._frozen = False
        self._trainable_param_mask = None
        return self

    def vi(
        self,
        factory,
        *,
        optimizer,
        num_samples: int = 8,
        posterior_draws: int = 500,
        prior=None,
        likelihood_scale: float = 1.0,
        init_log_std: float = -3.0,
        init_mu_at_position: bool = True,
        **factory_kwargs,
    ):
        """Fit a variational approximation to this model's posterior.

        Mirrors :meth:`bayesian` but optimises the **evidence lower bound**
        (ELBO) of a variational family ``q`` instead of running an MCMC
        chain.  After :meth:`jno.core.core.solve` returns, ``posterior_draws``
        i.i.d. samples are drawn from the fitted ``q`` and stored on the
        model as :attr:`posterior_samples` — same ``(1, N, *param)`` layout
        as the MCMC path, so all downstream code (:func:`crux.eval` with
        ``samples="auto"``, :func:`jno.bayesian.rhat`, wandb stats) keeps
        working transparently.

        Example — mean-field VI on a scalar PDE coefficient::

            import blackjax, optax
            a = jno.np.parameter((1,), key=jax.random.PRNGKey(0), name="a")
            a.vi(
                blackjax.meanfield_vi,
                optimizer=optax.adam(1e-3),
                num_samples=8,
                posterior_draws=500,
            )
            crux = jno.core([residual.mse])
            crux.solve(2000)            # 2000 ELBO optimisation steps
            chain = a.posterior_samples  # (1, 500, 1) — draws from fitted q

        References:
            * Kucukelbir, A., Tran, D., Ranganath, R., Gelman, A., & Blei,
              D. M. (2017).  *Automatic Differentiation Variational
              Inference.*  JMLR 18(1), 430–474.
            * Hoffman, M. D., Blei, D. M., Wang, C., & Paisley, J. (2013).
              *Stochastic Variational Inference.*  JMLR 14(1), 1303–1347.

        Args:
            factory: A blackjax VI factory, e.g. :func:`blackjax.meanfield_vi`.
                Detected via signature (first arg ``logdensity_fn``, second
                ``optimizer``).
            optimizer: An optax ``GradientTransformation`` used to
                optimise the ELBO.  Common choice: ``optax.adam(1e-3)``.
            num_samples: Monte-Carlo sample count used to estimate the ELBO
                at each step.  Higher = lower-variance gradient, slower
                step.  Default 8.
            posterior_draws: After solve(), draw this many i.i.d. samples
                from the fitted variational distribution and store them on
                :attr:`posterior_samples`.  Default 500.
            prior: Optional ``pytree -> float`` log-prior.  Default: the
                same wide isotropic Gaussian (σ=10) used by
                :meth:`bayesian`.
            likelihood_scale: Multiplier on the negative log-likelihood
                term in the ELBO.  Default ``1.0``.  The canonical
                Gaussian-noise log-likelihood is a *sum* over data
                points; jno's ``residual.mse`` returns a *mean*.  For
                mean-field VI in particular, pass ``N_obs`` (or
                ``N_obs / sigma**2``) so the likelihood actually pulls
                the variational mean away from the prior.  Without
                this, VI is often stuck near its initialisation
                because the prior dominates by a factor of
                ``N_obs``.
            init_log_std: Initial value for ``state.rho`` (log-std of the
                variational ``q``) on every weight.  Default ``-3.0``
                (σ ≈ 0.05) — keeps the initial MC ELBO sample tight so
                gradients are low-variance from the start; the
                optimiser then grows rho where the posterior is wide.
                Pass ``0.0`` (σ ≈ 1.0) to restore blackjax's default
                broad init.
            init_mu_at_position: When ``True`` (default), initialise
                ``state.mu`` at the user-supplied position (matches
                numpyro's autoguide).  ``False`` keeps blackjax's
                zero start — only useful on toy problems where the
                MAP is exactly zero.
            **factory_kwargs: Forwarded to ``factory``.  E.g. an explicit
                ``objective=blackjax.vi.meanfield_vi.RenyiAlpha(alpha=0.5)``
                or ``stl_estimator=False``.

        Returns:
            self, for chaining.
        """
        if getattr(self, "_bayesian_cfg", None) is not None:
            raise ValueError("Model already has .bayesian(...) configured; .bayesian() and .vi() are mutually exclusive.")
        if int(num_samples) < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        if int(posterior_draws) < 1:
            raise ValueError(f"posterior_draws must be >= 1, got {posterior_draws}.")
        if float(likelihood_scale) <= 0.0:
            raise ValueError(f"likelihood_scale must be positive, got {likelihood_scale!r}.")
        cfg = {
            "factory": factory,
            "optimizer": optimizer,
            "num_samples": int(num_samples),
            "posterior_draws": int(posterior_draws),
            "prior": prior,
            "factory_kwargs": dict(factory_kwargs),
            "likelihood_scale": float(likelihood_scale),
            "init_log_std": float(init_log_std),
            "init_mu_at_position": bool(init_mu_at_position),
        }
        if self._mask_scope_pending and self._param_mask is not None:
            # Masked branch — register VI as a per-group backend on the
            # currently pending ``.mask(M)`` scope.  Mirror of the
            # masked branch in ``Model.bayesian(...)``.
            group = self._get_or_create_group()
            if group.get("backend") not in (None, "optax"):
                raise ValueError(
                    "Model: this mask scope already has a non-optax backend "
                    f"({group['backend']!r}).  One backend per mask scope."
                )
            group["backend"] = "vi"
            group["vi_cfg"] = cfg
            self._mask_scope_pending = False
        else:
            # Global branch — unchanged.
            self._vi_cfg = cfg
        # .vi() IS the update — clear freeze.
        self._frozen = False
        self._trainable_param_mask = None
        return self

    def scale(self, scale: LearningRateSchedule | float | None):
        """Scale this model's learning rate.

        ``scale`` multiplies the rate the optimizer already carries (applied as
        ``optax.scale(...)``). Pass a loss-adaptive ``dlrs(...)`` schedule here to
        change the scale **dynamically during training**, a static float for a fixed
        factor, or any ``LearningRateSchedule``. For a bare optimizer factory (e.g.
        ``optax.adam`` with no baked-in rate) the scale *is* the learning rate.

        When preceded by ``mask(param_mask)``, the scale applies only to that
        parameter group. ``mask(...)`` is one-shot, so call it immediately before
        ``scale(...)``::

            NN.mask(mask_decoder).scale(dlrs(lr0=1e-3))

        Args:
            scale: A ``LearningRateSchedule`` / ``dlrs(...)`` (or float) for this
                model. If *None*, a constant 1e-3 is used.
        """
        if self._mask_scope_pending and self._param_mask is not None:
            # Ensure a global fallback exists for uncovered leaves.
            if self._lr is None:
                self._lr = scale
            self._get_or_create_group()["lr"] = scale
            self._mask_scope_pending = False
        else:
            self._lr = scale
        return self

    def _current_group_key(self) -> str:
        """Stable key for the currently active mask scope."""
        return f"<mask:{id(self._param_mask)}>"

    def _get_or_create_group(self):
        """Return the param group dict for the current mask scope, creating it if needed."""
        key = self._current_group_key()
        for g in self._param_groups:
            if g["target"] == key:
                g["mask"] = self._param_mask  # refresh in case mask() was called again
                return g
        g = {"target": key, "mask": self._param_mask, "opt_fn": None, "lr": None}
        self._param_groups.append(g)
        return g

    def initialize(self, weights: Any, *, key: Any = None) -> "Model":
        """Load pretrained weights into this model, or set how its parameters are initialised.

        Applied when the model is initialised (at the first compile), so it can be called before
        ``jno.core(...)`` is built::

            net.initialize("./weights.eqx")                 # an Equinox file
            net.initialize("./runs/ckpts/2000::1")          # an Orbax checkpoint, model key 1
            net.initialize(other_model.module)              # copy another model's weights

            p = jno.np.parameter((1,), key=jax.random.PRNGKey(0))
            p.initialize(jax.nn.initializers.ones)          # a JAX initializer

        Args:
            weights: what to load or how to initialise:

                * ``str`` / ``Path`` — a checkpoint: an Equinox ``.eqx`` file or an Orbax checkpoint
                  directory, optionally ``"<path>::<model_key>"`` to pick one model out of a
                  multi-model checkpoint.
                * a pytree (e.g. another model's ``.module``) — its array leaves are copied directly.
                * a callable initializer ``(key, shape, dtype) -> array`` (e.g.
                  ``jax.nn.initializers.zeros``) — applied to every floating-point array leaf at
                  compile time.
                * a log-density-aware initializer (an object with ``requires_logdensity = True``) —
                  used by the Bayesian samplers to draw the starting state.
            key: PRNG key passed to a callable initializer; ignored for the other forms.

        Returns:
            ``self``, for chaining.
        """
        self._initialize_mask = None
        self._initializer_fn = None
        self._initializer_key = None

        # Phase 12 — logdensity-aware initializer.  Detected via the
        # class-level ``requires_logdensity = True`` marker so the existing
        # stateless ``(shape, dtype, key) -> array`` callable path is
        # unaffected (those callables don't carry the attribute).
        if getattr(weights, "requires_logdensity", False):
            self._bayesian_initializer = weights
            self._bayesian_initializer_key = key
            self.weight_path = None
            self._weight_tree = None
            return self

        # Other branches reset the logdensity-aware slot so .initialize()
        # is last-write-wins regardless of which path was previously set.
        self._bayesian_initializer = None
        self._bayesian_initializer_key = None

        if isinstance(weights, (str, Path)):
            self.weight_path = str(weights)
            self._weight_tree = None
        elif isinstance(weights, eqx.Module):
            self._weight_tree = weights
            self.weight_path = None
        elif callable(weights):
            self._initializer_fn = weights
            self.weight_path = None
            self._weight_tree = None
            if key is not None:
                self._initializer_key = key
        else:
            self._weight_tree = weights
            self.weight_path = None
        return self

    def dtype(self, dtype: Any) -> "Model":
        """Set this model's working dtype (parameters **and** compute).

        Casts all floating-point parameters to *dtype* and — at the forward
        seam — casts the model's inputs to match, so the network actually
        *computes* in *dtype* rather than promoting back to float32.  The cast is
        symmetric: it lowers (float32 → bfloat16) **and** promotes (load a
        bfloat16 checkpoint, then ``.dtype(jnp.float32)``), and applies to both
        training and inference.  Integer arrays (e.g. indices) are left unchanged.

        This is the model-precision knob.  **Data** precision (float32 vs
        float64) is JAX's ``jax_enable_x64`` flag — *not* a jNO setting.  Enable
        it before building models/domains (``JAX_ENABLE_X64=1`` or
        ``jax.config.update("jax_enable_x64", True)``).

        Args:
            dtype: A JAX floating dtype object, e.g. ``jnp.bfloat16``,
                ``jnp.float16``, ``jnp.float32`` or ``jnp.float64``.

        Caveats:
            * bfloat16 *compute* degrades autodiff derivatives
              (``.laplacian`` / ``.hessian``) — keep derivative-critical (PINN)
              models in float32 and opt only data-loss / operator backbones into
              bf16.
            * bfloat16 parameters mean the optimizer update also runs in
              bfloat16, which can stall on very small updates.

        Example::

            backbone.dtype(jnp.bfloat16)   # real bf16 compute for this model
            pinn_net.dtype(jnp.float32)    # keep its derivatives full precision
        """
        if isinstance(dtype, str):
            raise ValueError(
                f"Model.dtype() takes a JAX dtype object, not a string {dtype!r}. "
                "Pass e.g. jnp.bfloat16 / jnp.float32 for model precision. "
                "Data precision (float32 vs float64) is JAX's jax_enable_x64 flag "
                "(set JAX_ENABLE_X64=1 or jax.config.update('jax_enable_x64', True) "
                "before building models) — it is not a jNO setting."
            )
        self._dtype = dtype
        return self

    @property
    def model_key(self) -> str:
        """Stable key identifying this model in a sweep space."""
        return self.name if self.name else f"model_{self.layer_id}"

    def tune(
        self,
        *,
        freeze: list | None = None,
        lora: list | None = None,
        optimizer: list | None = None,
        lr: list | None = None,
        dtype: list | None = None,
    ) -> "Model":
        """Declare per-model tunable options for hyperparameter sweeps.

        Each argument accepts a list of candidate values.  During a sweep
        the tuner searches over all combinations.

        Args:
            freeze: List of bool, e.g. ``[True, False]``.
            lora: List of ``(rank, alpha)`` tuples **or** ``None`` values,
                e.g. ``[(4, 1.0), (8, 1.0), None]``.
            optimizer: List of optax factories, e.g. ``[optax.adam]``.
            lr: List of :class:`LearningRateSchedule` objects.
            dtype: List of dtypes, e.g. ``[jnp.float32, jnp.bfloat16]``.

        Returns:
            self (for chaining).

        Example::

            backbone = nn.poseidon(...)
            backbone.initialize("weights.msgpack")
            backbone.tune(
                freeze=[True, False],
                lora=[(4, 1.0), None],
                optimizer=[optax.adam],
                lr=[lrs.constant(1e-4), lrs.constant(1e-5)],
            )
        """
        self._tunable_opts = {}
        if freeze is not None:
            self._tunable_opts["freeze"] = list(freeze)
        if lora is not None:
            self._tunable_opts["lora"] = list(lora)
        if optimizer is not None:
            self._tunable_opts["optimizer"] = list(optimizer)
        if lr is not None:
            self._tunable_opts["lr"] = list(lr)
        if dtype is not None:
            self._tunable_opts["dtype"] = list(dtype)
        return self

    def reset(self):
        """Reset all training configuration to defaults.

        .. note:: This does **not** clear ``_tunable_opts`` — those
           persist across trials so that the tuner can re-apply them.
        """
        self._frozen = False
        self._lora_config = None
        self._opt_fn = None
        self._lr = None
        self._dtype = None
        self._param_mask = None
        self._trainable_param_mask = None
        self._lora_param_mask = None
        self._mask_scope_pending = False
        self._weight_tree = None
        self._initialize_mask = None
        self._initializer_fn = None
        self._bayesian_initializer = None
        self._bayesian_initializer_key = None
        self._merge_lora_flag = False
        # ``_posterior_samples_pytree`` and ``_posterior_diagnostics``
        # are populated by solve() — clearing them here ensures a stale
        # chain from a prior run doesn't bleed into the next.
        self._posterior_samples_pytree = None
        self._posterior_diagnostics = None
        return self

    def to_iree(
        self,
        sample_inputs: tuple,
        *,
        target_backend: str = "llvm-cpu",
        optimization_level: int = 3,
    ) -> IREEModel:
        """Compile this model to an :class:`IREEModel` for deployment.

        The Equinox module's current weights are baked into the compiled
        artefact as constants.  The result is serialisable via
        ``jno.save`` / ``jno.load``.

        Args:
            sample_inputs: Tuple of arrays (NumPy, JAX, or jno.numpy) whose
                shapes match the positional arguments of this call.
            target_backend: IREE target backend (default ``"llvm-cpu"``).
            optimization_level: IREE optimisation level 0–3 (default ``3``).

        Returns:
            A compiled :class:`IREEModel` ready for inference.

        Example::

            iree_m = net.to_iree(
                (jnp.ones((1, 100, 1)), jnp.ones((1, 100, 1)))
            )
            jno.save(iree_m, "model.pkl")
            output = iree_m(x_np, y_np)
        """
        module = self.module
        module_name = type(module).__name__.lower()

        # Convert all inputs to JAX arrays (handles numpy, jnp, jno.numpy)
        jax_inputs = tuple(jnp.asarray(inp) for inp in sample_inputs)

        def infer(*args):
            return module(*args)

        infer.__name__ = module_name

        return IREEModel.compile(
            infer,
            jax_inputs,
            target_backend=target_backend,
            optimization_level=optimization_level,
        )


def _cell_density_domain(node, method: str):
    """The domain a P0 density node belongs to, or a refusal naming what was wrong.

    Reads the provenance from the node itself first and from its model second, so a node BUILT from
    a density carries the same answer the density does. Without that, `rho.patch()` returns a
    `FunctionCall` and every non-local method downstream of it -- perimeter, curvature -- refuses a
    field that is perfectly well defined, and the caller is pushed back into writing the composition
    by hand.

    One helper rather than the three copies of this guard that existed, so the wording and the
    lookup cannot drift apart.
    """
    dom = getattr(node, "_fem_field_domain", None) or getattr(getattr(node, "model", None), "_fem_field_domain", None)
    kind = getattr(node, "_fem_field", None) or getattr(getattr(node, "model", None), "_fem_field", None)
    if kind != "cell" or dom is None:
        raise TypeError(
            f"ModelCall.{method}(): needs a P0 (per-element) density -- "
            '`jno.np.parameter(<symbol>)` on a symbol made with `space="P0"`, or a node built from '
            "one. A nodal field is continuous and has no element to be the reference."
        )
    return dom


def _as_cell_density(out, dom):
    """Stamp cell-field provenance onto a derived node, so the chain keeps working."""
    out._fem_field, out._fem_field_domain = "cell", dom
    return out


def _heaviside_project(rho, beta, eta: float = 0.5):
    """The smoothed-Heaviside map itself, on plain arrays.

    Wang, Lazarov & Sigmund, *Struct. Multidisc. Optim.* **43**(6), 2011, 767-784, eq. (1). Kept as a
    free function so :meth:`ModelCall.project` and any caller that needs the map OUTSIDE the trace --
    a continuation schedule measuring the grey-level indicator, say -- apply the same arithmetic
    rather than two transcriptions of it.

    The denominator is what makes the map onto ``[0, 1]`` exactly: it is the numerator evaluated at
    ``rho = 1``, so ``H(0) = 0`` and ``H(1) = 1`` for every ``beta``, and the volume constraint keeps
    its units. ``eta`` is the fixed point, ``H(eta) = eta``.

    ``beta -> 0`` degenerates: numerator and denominator both vanish and the ratio is 0/0. jNO does
    not special-case it, because a schedule that reaches zero sharpness is a schedule with a bug, and
    silently returning the identity would hide it. Start at 1.
    """
    import jax.numpy as jnp

    tb = jnp.tanh(beta * eta)
    return (tb + jnp.tanh(beta * (rho - eta))) / (tb + jnp.tanh(beta * (1.0 - eta)))


def heaviside(rho, beta, eta: float = 0.5):
    """Smoothed-Heaviside projection on arrays -- the free-function form of :meth:`ModelCall.project`."""
    return _heaviside_project(rho, beta, eta)


class ModelCall(Placeholder):
    """A call of a :class:`Model` on specific arguments: what ``net(x, y)`` returns.

    All training-configuration methods (``freeze``, ``lora``, ``optimizer``, ``dtype``,
    ``initialize``, ``tune``, ...) are forwarded to the underlying :class:`Model`, so they chain
    after the call::

        u = jno.nn(foundax.mlp(2, hidden_dims=64))(x, y).freeze()

    Args:
        model: the called model.
        args: the call's arguments (Variables or other expressions); typed views are unwrapped to the
            expressions they stand for.
    """

    def __init__(self, model: Model, args: list):
        self.model = model
        # Unwrap typed semantic views (``u.bind(...)``, ``ui.x``, …) to their traced Placeholder:
        # a view delegates via ``__getattr__`` and is NOT a Placeholder subclass, so left wrapped it
        # would be invisible to every tree walker (linearity/trial detection, coordinate retagging)
        # and unevaluable by the evaluators — e.g. a constitutive-law coefficient ``net(ui)``.
        self.args = [a._expr if (not isinstance(a, Placeholder) and hasattr(a, "_expr")) else a for a in args]
        self.op_id = _next_op_id()

    def __repr__(self):
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.model}({args_str})"

    def partials(self, **named_vars):
        """Bind named coordinate Variables for attribute-style / ``.d`` derivatives.

        The same idiom as the FEM trial from :meth:`fem_symbols` (``u.bind(x=x, y=y).d2(x)``, ``ui.x``)
        and the PINN field ``net(x).scalar.bind(x=x)``, so a valued field (``jno.np.parameter`` /
        ``domain.unknown()``) is written exactly like a FEM symbol.

        A **nodal field** (``domain.unknown()`` / ``jno.np.parameter(<fem symbol>)``) is a mesh-shaped
        output whose coordinates are not network inputs, so it binds through the :class:`FieldView`
        path, the same view the FEM trial uses. That makes ``.t`` a genuine :class:`TemporalDerivative`
        (not a lexical spatial partial), so the strong form reads identically to the weak form
        (``ui.t - nu*(ui.d2(x) + ui.d2(y))``). A vector or matrix unknown binds as the vector or matrix view.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y`` (``t=t`` for time). The names
                become the attribute and ``.d`` spellings (``u.x``, ``u.d2(y)``).

        Returns:
            The bound view (scalar, vector or matrix, following the field's shape).
        """
        if getattr(self.model, "_fem_field", None) == "node":
            sym = getattr(self.model, "__dict__", {}).get("_unknown_symbol")
            rank = len(getattr(sym, "value_shape", ()) or ()) if sym is not None else 0
            if rank == 1:  # a vector unknown binds as the vector view, as its fem trial does (`ui[0]`, `ui.div()`)
                return self.vector.partials(**named_vars)
            if rank == 2:  # a matrix unknown as the matrix view (`Si[0, 1]`, `Si.T`, `Si @ W`)
                return self.matrix.partials(**named_vars)
            return self.field.partials(**named_vars)
        return self.scalar.partials(**named_vars)

    bind = partials

    def __call__(self, *coords, **named):
        """For a **nodal-field unknown** (``domain.unknown()``), ``u(xb, yb)`` is sugar for
        ``u.bind(x=xb, y=yb)`` — the region-restricted form used to write fem-identical BCs / IC
        (``u(xb, yb) - g``, ``u(x0, y0) - u0``); the region is carried by the coordinate variables'
        tags, exactly as for a fem :class:`TrialFunction`. Any other ``ModelCall`` falls back to the
        expression-reparameterization call (:meth:`Placeholder.__call__`)."""
        if getattr(self.model, "_fem_field", None) == "node" and coords and all(isinstance(c, Variable) for c in coords):
            binding = {axis: c for axis, c in zip(("x", "y", "z"), coords)}
            binding.update(named)
            return self.partials(**binding)
        return super().__call__(*coords, **named)

    # ── an unknown from ``domain.unknown()``: the FEM side of the same field ─────────────

    def _unknown_symbol_or_raise(self, what: str):
        sym = getattr(self.model, "__dict__", {}).get("_unknown_symbol")
        if sym is None:
            raise TypeError(
                f"{what} is defined for an unknown from `domain.unknown(...)` only; this is a "
                f"{type(self.model).__name__} output, not an unknown."
            )
        return sym

    @property
    def basis(self):
        """The spectral space of a spectral unknown (``domain.unknown(space="spectral", order=...)``): its
        ``nodes``, ``coeffs(values)`` / ``values(coeffs)``, interpolation ``basis(values, x, y)``,
        ``refine(values, order)``, ``integrate`` and ``wavenumbers``. See :mod:`jno._spectral.space`."""
        sp = getattr(self.model, "__dict__", {}).get("_spectral_space")
        if sp is None:
            raise AttributeError(
                "`.basis` belongs to a spectral unknown (domain.unknown(space='spectral', order=...)); this is a "
                f"{type(self.model).__name__} output."
            )
        return sp

    def test(self) -> "TestFunction":
        """The FEM **test function** of this unknown (``domain.unknown()``): ``v = u.test()``. In ``jno.fem``
        the unknown is the trial function and ``v`` its test function -- same space, shape and order."""
        return self._unknown_symbol_or_raise("u.test()").test()

    def bounds(self, lo=None, hi=None) -> "BoundConstraint":
        """A **box constraint** ``lo <= u <= hi`` on this unknown (``domain.unknown()``), exactly as
        :meth:`Placeholder.bounds` on its trial symbol. A history bound written on the unknown itself,
        ``d.bounds(d.i(-1), 1.0)``, is re-targeted onto that symbol, which is what the bound reads."""
        sym = self._unknown_symbol_or_raise("u.bounds()")

        def _side(v):
            node = v._expr if hasattr(v, "_expr") else v
            if isinstance(node, HistoryRef) and node.target is self:
                return sym.i(node.offset)
            return v

        return sym.bounds(_side(lo), _side(hi))

    # docstring-from: jno.trace.TrialFunction.pin
    def pin(self, value=0.0, mean=False):
        """Gauge-fix this field's constant null space by pinning one arbitrary DOF to ``value``.

        For an incompressible pressure or a pure-Neumann scalar, whose solution is defined only
        up to an additive constant. Drop the result straight into the ``jno.fem`` constraint
        list -- no ``domain.point_region`` / coordinate plumbing needed::

            fem = jno.fem([momentum, -q * div(u), p.pin(), *wall_bcs])

        ``jno.fem`` pins a deterministic vertex, so the gauge is reproducible: the one nearest the
        mesh min-corner, or -- when the problem has periodic ties ``u(A) - u(B)`` -- the one nearest
        the min-corner that lies on no tied face, so the tie reduction never eliminates it or sums
        another row into it. Pinning works the same under full or partial periodicity, steady or
        transient, single-field or coupled. The location is intentionally not user-specified -- any
        single DOF removes the null space.

        ``mean=True`` swaps the gauge for the **zero-mean** one, ``int p dx == 0``::

            fem = jno.fem([momentum, -q * div(u), p.pin(mean=True), *wall_bcs])

        Reach for it whenever the *level* of the field is read, not just its gradient -- a point
        pin leaves a constant that does not shrink under refinement, which is enough to stop a 3-D
        pressure converging. It is exact, not an approximation: with the velocity fully Dirichlet
        the constant is a genuine null vector, so shifting it changes no other field. An outflow
        (natural) boundary fixes the level on its own and wants no pin at all. See :class:`GaugePin`.
        """
        return self._unknown_symbol_or_raise("u.pin()").pin(value, mean=mean)

    # docstring-from: jno.trace.TrialFunction.dn
    def dn(self, *coords, **named):
        """Normal derivative ``∂u/∂n`` on the boundary region carried by ``coords``.

        For a 4th-order (plate/biharmonic) field on a C¹ (Argyris) or Morley element, this is the second
        essential boundary trace beside the deflection ``u(region)``: the **rotation**. Use it to write the
        classical plate BCs — clamped ``u(reg)-g, u.dn(reg)-0``; simply-supported ``u(reg)-g`` alone; guided
        ``u.dn(reg)-h`` alone; free (write neither). The physical outward normal is recomputed per boundary
        edge at assembly, so no explicit normal is needed.

        Args:
            *coords: the boundary Variables of the region, as in ``u(xb, yb)``.
            **named: the same coordinates by name (``x=xb, y=yb``).

        Returns:
            NormalDerivative: the trace, to be written as an essential condition ``u.dn(xb, yb) - h``.
        """
        return self._unknown_symbol_or_raise("u.dn()").dn(*coords, **named)

    # docstring-from: jno.trace.TrialFunction.gap
    def gap(self, secondary: str, main, *, domain):
        """Signed **contact gap** between two tagged boundary faces, as a symbol usable in a weak form.

        ``g = g0 - n . (u_secondary - u_main . Phi)`` at the secondary face's quadrature points: ``g0`` is the
        initial along-normal separation, the second term how the two bodies have since moved relative
        to each other. Positive is open, negative is penetrating -- the sign the augmented-Lagrangian
        pressure ``max(0, lam + c*(-g))`` expects::

            g = u.gap("sheet", "die", domain=d)
            n = d.variable("sheet", normals=True, split=True)
            p = jno.np.maximum(0.0, lam.i(-1) + c * (-g))      # AL pressure -- a formula
            fem = jno.fem([..., p * jno.np.inner(n, phi.bind(...), n_contract=1), lam.evolves(p)])

        The traction is an ordinary weak boundary term, so nothing is passed to ``fem.solve()``. The
        gap is **non-local** -- it reads DOFs on the main body's cells, not the secondary face's parent
        cell -- so assembly emits a second Jacobian block whose columns are those main DOFs, which is
        what keeps the tangent consistent.

        Write the traction **once**, on the secondary face. The equal-and-opposite traction on the main
        body is the same integrand tested against the main's projected trace, and the pairing supplies
        it -- so Newton's third law holds without restating it, and two bonded bodies converge to the
        single-body answer as ``c`` stiffens. ``n`` is the secondary's *outward* normal, which points at the
        main; ``g > 0`` is open, ``g < 0`` penetrating, and the traction sign is ``+p * inner(n, phi)``
        (with ``dg/du_s = -n``, that is the one that makes the tangent contribution positive-definite).

        Like ``domain.cell_size`` this is a placeholder symbol: the real per-quadrature-point value is
        packed during assembly and overrides the context entry everywhere it is used.

        ``main`` may also be a **list of candidate surfaces**, and each secondary quadrature point then
        pairs with the nearest facet across all of them -- which is what a body that may strike any of
        several others needs. Listing the secondary itself is **self-contact** (``u.gap("strip",
        ["strip"])``): a facet is then barred from pairing with itself or its immediate neighbours, so a
        folding surface can close on itself without every facet trivially contacting its own ring. A
        list requires ``fem.solve(contact=...)`` and is refused without it -- a frozen pairing can only
        ever be built against one configuration, and silently choosing a candidate is the failure this
        whole mechanism exists to remove.

        **Scope:** by default small sliding -- the pairing is frozen at build time, so a configuration
        that slides far must be rebuilt; ``fem.solve(contact=jno.solve.contact())`` is what lifts that,
        re-running the search from ``x + u`` until it settles. Differentiable in the DOF values but
        **not** in the mesh coordinates, since the projection weights are host-computed; and
        non-differentiable at contact onset -- ``max(0, .)`` gives a subgradient, which is what a
        semismooth Newton wants but an optimizer differentiating through contact will see as a kink.
        """
        return self._unknown_symbol_or_raise("u.gap()").gap(secondary, main, domain=domain)

    # docstring-from: jno.trace.TrialFunction.slide
    def slide(self, secondary: str, main, *, domain):
        """Tangential **relative displacement** across a contact interface — the sibling of :meth:`gap`.

        ``s = D - (n . D) n``  with  ``D = u_secondary - u_main . Phi``, at the same quadrature points,
        through the same mortar projection ``Phi`` as the gap. Where ``gap`` returns the scalar normal
        component, ``slide`` returns the **vector** that is left in the tangent plane, in global
        coordinates (not an ``(t1, t2)`` local frame — a consistent tangent basis is discontinuous on a
        curved surface, and the global form composes with ``n`` and ``inner`` like the rest of the
        vocabulary).

        Both come from one packed relative displacement, so they cannot disagree about the geometry.

        This is what lets **Coulomb friction be a formula** — the plasticity return map, read on a
        surface, with the accumulated slip as an ordinary surface state::

            n  = d.variable(sec, normals=True)
            g  = u.gap(sec, main, domain=d)
            st = u.slide(sec, main, domain=d)
            sl, _ = d.fem_symbols(value_shape=(3,))            # the slip STATE
            p    = mx(0.0, -c_n * g)                           # normal pressure
            t_tr = c_t * (st - sl.i(-1))                       # elastic trial traction
            dgam = mx(norm(t_tr) - mu_f * p, 0.0) / c_t        # the return map
            fem = jno.fem([...,
                           p * inner(n, phi, 1) + inner(t_tr * (1 - dgam*c_t/norm(t_tr)), phi, 1),
                           sl.evolves(sl.i(-1) + dgam * t_tr / norm(t_tr))])

        Like :meth:`gap` (and ``domain.cell_size``) this is a placeholder symbol whose real
        per-quadrature-point value is packed during assembly; an unpacked one raises rather than reading
        as zero. Same scope as the gap, and the same ``main`` forms: one surface, or a list of candidates
        (which requires ``fem.solve(contact=...)``). By default **small sliding** — the pairing and the
        projection are frozen at build time; ``fem.solve(contact=jno.solve.contact())`` re-runs the
        search from ``x + u`` and is what a configuration that slides far needs.

        Args:
            secondary: the tag of the secondary (slave) boundary face, where the quadrature points live and
                where the traction is written.
            main: the tag of the main (master) face, or a list of candidate tags (each point pairs with the
                nearest facet; listing ``secondary`` itself is self-contact). A list requires
                ``fem.solve(contact=...)``.
            domain: the domain holding both faces.

        Returns:
            The tangential relative displacement, a vector symbol in global coordinates.
        """
        return self._unknown_symbol_or_raise("u.slide()").slide(secondary, main, domain=domain)

    # ── proxied helpers (delegate to Model) ─────────────

    def dont_show(self):
        """If called will NOT display the network architecture."""
        self.model.show = False
        return self

    # docstring-from: jno.trace.Model.freeze
    def freeze(self):
        """Mark this model as frozen (not trained).

        When preceded by ``mask(...)``, only the currently selected
        parameters are frozen and everything else remains trainable::

            NN.mask(param_mask).freeze()         # True leaves frozen, False leaves trainable
            NN.freeze()                          # whole model frozen

        Order matters: ``mask()`` must be called before ``freeze()``.
        """
        self.model.freeze()
        return self

    # docstring-from: jno.trace.Model.derives
    def derives(self, expr):
        """Take this parameter's value from ``expr`` each solve instead of training it.

        A coupled problem has coefficients that are neither constants nor unknowns: they are
        *computed* from the rest of the state. The ohmic loss driving a thermal solve is the
        canonical one -- it is whatever the electromagnetic solve just produced, and re-deriving it
        is the coupling::

            q = jno.np.parameter(qs, name="q").derives(jno.fn(cell_loss, [rho]))
            fem = jno.fem([d.k * grad(T) . grad(s) - q * s, T(sink) - 300.0])

        ``expr`` is a trace EXPRESSION, not a value and not a callable: a graph description, so
        nothing is captured and nothing is stored. It is dispatched wherever the parameter would
        have been read, which is once per solve at the whole-field level -- never inside the element
        kernel -- so it may return the parameter's full array and the usual per-cell/per-node
        threading applies to the result unchanged.

        That is what makes the coupling jittable. A value handed over by mutation (``.update(...)``)
        would have to be a tracer to carry a gradient, and a tracer stored on a python object
        belongs to the trace that made it -- reusing one later raises ``UnexpectedTracerError``,
        far from the cause. An expression has no such problem, and it also keeps the coupling part
        of the problem statement rather than an ordering of calls.

        A derived parameter is **not trained**: it carries no design freedom of its own, so it takes
        no optimizer and needs no bounds. It stays a *runtime* parameter rather than a frozen
        coefficient, because its value still changes every solve.
        """
        self.model.derives(expr)
        return self

    # docstring-from: jno.trace.Model.unfreeze
    def unfreeze(self):
        """Unfreeze this model so it is trained normally."""
        self.model.unfreeze()
        return self

    # docstring-from: jno.trace.Model.mask
    def mask(self, param_mask=None):
        """Set the current mask scope using an explicit boolean pytree mask.

        ``param_mask`` must mirror the parameter tree structure and contain
        boolean leaves where ``True`` selects leaves in the masked scope.

        This scope is consumed by grouped optimizer/lr calls and by
        ``mask(...).freeze()``.  It is also read by ``u.grad(net.mask(...))``
        to restrict the Jacobian to only the selected parameters.

        Example::

            import equinox as eqx, jax

            all_false = jax.tree_util.tree_map(lambda _: False, model.module)
            param_mask = eqx.tree_at(
                lambda m: (m.layers[0].weight, m.layers[0].bias),
                all_false, (True, True),
            )
            model.mask(param_mask).optimizer(optax.adam(1e-3))
            J = crux.eval([u.grad(model.mask(param_mask))])[0]  # (N, P_selected)
        """
        self.model.mask(param_mask)
        return self

    # docstring-from: jno.trace.Model.lora
    def lora(self, rank: int = 4, alpha: float = 1.0, *, target=None, wrapper=None, specs=None):
        """Enable LoRA fine-tuning for this model.

        Two calling conventions:

        1. **Uniform**::

               NN.lora(rank=8, alpha=16)
               NN.lora(rank=4, wrapper=MyConvAdapter)          # custom adapter
               NN.lora(rank=4, wrapper=[LoRALinear, MyConv])   # tried in order

        2. **Per-target** — different rank/alpha/adapter per layer group::

               NN.lora(specs=[
                   {"target": "encoder", "rank": 4,  "alpha": 1.0},
                   {"target": "conv",    "rank": 8,  "alpha": 2.0, "wrapper": MyConvAdapter},
               ])

           Each ``target`` is a regex matched against the pytree path.
           The first matching spec wins.

        By default only the low-rank adapters are trained; base weights are
        frozen.  Layers that are NOT wrapped by LoRA remain fully trainable.
        Call ``freeze()`` before ``lora()`` to also freeze any parameters
        outside LoRA-wrapped layers::

            NN.freeze().lora(rank=8, alpha=16)

        Use ``mask(M)`` to restrict which layers receive LoRA adapters::

            NN.mask(M).lora(rank=8, alpha=16)  # only M-selected layers are wrapped

        Args:
            rank: LoRA rank (uniform mode).
            alpha: LoRA scaling factor (uniform mode).
            target: Regex to restrict *which layers get LoRA adapters* (uniform
                mode only).  Layers whose pytree path does not match are left
                completely untouched.  Use ``specs=`` for per-group targeting.
            wrapper: Adapter class or list of classes to try in order.
                Defaults to ``(LoRALinear, LoRAConv)`` — wraps both linear
                and conv layers.  Pass a single class or list to override.
            specs: Per-target specs (per-target mode).  Each dict has keys
                ``target`` (str regex), ``rank`` (int), ``alpha`` (float),
                and optionally ``wrapper``.
        """
        self.model.lora(rank, alpha, target=target, wrapper=wrapper, specs=specs)
        return self

    # docstring-from: jno.trace.Model.optimizer
    def optimizer(self, opt_fn: Any) -> "ModelCall":
        """Attach an optimizer to this model.

        When preceded by ``mask(param_mask)``, the optimizer applies only
        to matching parameters; everything else uses the global optimizer
        (set via a bare ``optimizer()`` call)::

            NN.mask(mask_decoder).optimizer(optax.adam)  # decoder group
            NN.mask(mask_encoder).optimizer(optax.sgd)   # encoder group
            NN.optimizer(optax.adam)                   # global fallback

        Bake the learning rate into the optax optimizer (e.g. ``optax.adam(1e-3)``);
        use :meth:`scale` to multiply it -- e.g. with a ``dlrs(...)`` schedule for
        loss-adaptive learning-rate scaling. ``mask(...)`` is one-shot, so to scale a
        masked group call ``mask(...)`` again before ``scale(...)``::

            NN.mask(mask_decoder).optimizer(optax.adam(1e-3))
            NN.mask(mask_decoder).scale(my_schedule)

        A bare/global call (not preceded by ``mask(...)``) replaces any
        previously configured parameter groups.

        Args:
            opt_fn: An optax optimizer factory, e.g. ``optax.adam``,
                or an already-constructed transform.
        """
        self.model.optimizer(opt_fn)
        return self

    def scale(self, scale: float) -> "ModelCall":
        """Declare the characteristic magnitude of this model output.

        Equivalent to :meth:`Placeholder.scale` — sets the dimensional scale used
        by :func:`jno.units.rescale` to map the network output back to physical
        units::

            u = net(x).unit("K").scale(50.0)   # output ∈ O(1); physical = 50 K

        To set the model learning-rate scale, call :meth:`Model.scale` on the model
        object directly (e.g. ``net.optimizer(optax.adam).scale(lrs(1e-3))``)."""
        self._scale = float(scale)
        return self

    # docstring-from: jno.trace.Model.constrain
    def constrain(self, transform: Callable) -> "ModelCall":
        """Apply a paramax reparameterization to trainable parameter leaves.

        Parameters are stored in their unconstrained form and transformed by
        ``transform`` before every forward pass via ``paramax.unwrap()``,
        which jno's training loop calls automatically.

        When preceded by ``mask(...)``, only leaves where the mask is ``True``
        are wrapped — all other leaves remain unconstrained::

            k_net.mask(output_mask).constrain(jax.nn.softplus)  # output layer only
            k_net.constrain(jax.nn.softplus)                    # all parameters

        Args:
            transform: A jit-compatible callable (e.g. ``jax.nn.softplus``,
                ``jax.nn.sigmoid``).

        Returns:
            self  (for chaining)
        """
        self.model.constrain(transform)
        return self

    def regularize(self, kind: str = "h1seminorm", *variables, **kwargs):
        """Regularization loss term for a field -- one surface for FEM and coordinate fields.

        For a **FEM nodal-parameter** field (``jno.np.parameter(<fem symbol>)``) this is the
        FEM-exact penalty assembled on the field's element space. For any **other** field (e.g.
        a coordinate network ``k(x, y)``) it is the autodiff form -- pass the spatial variables
        to differentiate against. Returns a pointwise loss term; reduce with ``.mean`` / ``.sum``
        and weight it::

            crux([data.mse, alpha * k.regularize('smooth', x, y).mean])   # coordinate field
            crux([data.mse, alpha * k.regularize('h1seminorm').mean])     # FEM field parameter

        ``kind``:
          * ``'smooth'`` (``'h1seminorm'``, ``'h1'``) -- H1 seminorm ``∫|∇k|²`` (FEM: ``kᵀLk``).
            Encourages smooth fields.
          * ``'tv'`` -- total variation ``∫|∇k|`` (FEM: eps-smoothed, ``eps=`` kwarg). Sharp interfaces.
          * ``'l2'`` (``'tikhonov'``, ``'ridge'``) -- ``∫(k-ref)²`` (``ref=`` kwarg). **FEM only.**
          * ``'nonneg'`` -- soft positivity ``strength·relu(-k)`` (``strength=`` kwarg). For a hard
            ``k > 0`` use :meth:`constrain` (e.g. ``jax.nn.softplus``).
          * ``'bounded'`` -- soft two-sided barrier outside ``[lo, hi]`` (``lo=``, ``hi=`` kwargs).
        """
        if getattr(self.model, "_fem_field", None) is not None:
            from .._fem import _field_regularizer_term

            return _field_regularizer_term(self, kind, **kwargs)

        # Coordinate field -> autodiff form (no FE space to assemble against).
        k = kind.lower()
        if k in ("smooth", "h1seminorm", "h1"):
            if not variables:
                raise ValueError(
                    "regularize('smooth', ...) on a coordinate field needs the spatial variables, "
                    "e.g. k.regularize('smooth', x, y)."
                )
            acc = self.d(variables[0]) ** 2
            for v in variables[1:]:
                acc = acc + self.d(v) ** 2
            return acc
        if k == "tv":
            if not variables:
                raise ValueError("regularize('tv', ...) needs the spatial variables, e.g. k.regularize('tv', x, y).")
            sq = self.d(variables[0]) ** 2
            for v in variables[1:]:
                sq = sq + self.d(v) ** 2
            return sq**0.5
        if k == "nonneg":
            return FunctionCall(lambda f, _s=kwargs.get("strength", 1.0): _s * jnp.maximum(0.0, -f), [self], name="nonneg")
        if k == "bounded":
            return FunctionCall(
                lambda f, _lo=kwargs["lo"], _hi=kwargs["hi"]: jnp.maximum(0.0, f - _hi) + jnp.maximum(0.0, _lo - f),
                [self],
                name="bounded",
            )
        raise ValueError(
            f"regularize: kind {kind!r} is not available for a coordinate field "
            "('l2'/'tikhonov' is FEM-only); use 'smooth', 'tv', 'nonneg', or 'bounded'."
        )

    # docstring-from: jno.trace.Model.bayesian
    def bayesian(self, kernel_factory, *, prior=None, warmup=500, keep=1000, thin=1, adapt=True, **kernel_kwargs):
        """Sample this model's parameters from a posterior via blackjax.

        Mirrors :meth:`optimizer` but uses an MCMC kernel instead of an
        optax update.  The model's parameters become the *position* of a
        chain initialised at the current weights; each training step is
        one transition of ``kernel_factory(logdensity_fn, **kernel_kwargs)``
        for full-data kernels (NUTS/HMC/MALA), or
        ``kernel_factory(grad_estimator, **kernel_kwargs)`` for SG-MCMC
        (SGLD/SGHMC).  jno chooses the dispatch shape by inspecting the
        factory's signature.

        After :meth:`jno.core.core.solve` returns, the chain is available
        on the model via :attr:`posterior_samples` — a pytree mirroring
        the model parameters with a leading sample axis of length
        ``keep // thin``.

        Example — NUTS on a scalar PDE coefficient::

            import blackjax, jax.numpy as jnp
            a = jno.np.parameter((1,), key=jax.random.PRNGKey(0), name="a")
            a.bayesian(
                blackjax.nuts,
                step_size=1e-2,
                inverse_mass_matrix=jnp.ones(1),
                warmup=500,
                keep=1000,
            )
            crux = jno.core([residual.mse])
            crux.solve(2000)
            chain = a.posterior_samples            # (1000, 1)

        Example — SGLD on a small MLP (BNN PINN)::

            import blackjax
            net = jno.nn.wrap(foundax.mlp(...))
            net.bayesian(blackjax.sgld, step_size=1e-5, warmup=2000, keep=1000)

        References:
            * NUTS — Hoffman & Gelman (2014), *The No-U-Turn Sampler*, JMLR
              15(1), 1593-1623.
            * SGLD — Welling & Teh (2011), *Bayesian Learning via Stochastic
              Gradient Langevin Dynamics*, ICML 2011, 681-688.

        Args:
            kernel_factory: A blackjax kernel constructor, e.g.
                ``blackjax.nuts`` or ``blackjax.sgld``.  Any callable that
                takes ``logdensity_fn`` (full-data) or ``grad_estimator``
                (SG-MCMC) as its first positional argument is accepted.
            prior: Optional ``pytree -> float`` log-prior.  Default: a wide
                isotropic Gaussian with σ=10 over all inexact-array leaves.
            warmup: For adaptive HMC-family kernels (``blackjax.nuts`` /
                ``blackjax.hmc``) with ``adapt=True``: number of
                ``blackjax.window_adaptation`` steps run before the main
                loop.  Adapted ``step_size`` and ``inverse_mass_matrix``
                replace the initial values, and the main loop collects
                samples from epoch 0.  For non-adaptive kernels (MALA,
                SGLD, SGHMC) and ``adapt=False``: number of initial outer
                epochs whose samples are discarded.  Default 500.
            keep: Number of post-warmup samples to retain (after thinning).
                Default 1000.
            thin: Keep one sample every ``thin`` post-warmup steps.
                Default 1.
            adapt: When ``True`` (default) and the kernel is in the HMC
                family, ``blackjax.window_adaptation`` runs for ``warmup``
                steps before the main loop and adapts step size + inverse
                mass matrix.  Silently no-op for non-adaptive kernels.
                Set ``False`` to revert to the "discard first N samples"
                semantics with the user-supplied hyperparameters.
            num_chains: Number of parallel MCMC chains run via
                ``jax.vmap``.  Default 1.  Output
                :attr:`posterior_samples` has leading axes ``(K, N, *)``
                regardless of K (arviz / `az.from_dict` compatible).
                All ``.bayesian()`` models in a single :meth:`solve` call
                must share the same ``num_chains``.
            init_jitter: When ``num_chains > 1``, perturb each chain's
                initial position by ``N(0, init_jitter)`` for
                over-dispersion (gives a more conservative R-hat).
                Default 0.0 = all chains start from the same point with
                different PRNG keys.
            likelihood_scale: Multiplier on the negative log-likelihood
                term in the per-step logdensity.  Default ``1.0``.  The
                canonical Gaussian-noise log-likelihood is a *sum* over
                data points; jno's ``residual.mse`` returns a *mean*.
                Pass ``N_obs`` (the data-point count) — or
                ``N_obs / sigma**2`` more generally — to recover the
                correct posterior magnitude.  Without this, MCMC chains
                on multi-thousand-point PINN losses move much more
                slowly than they should and VI is often stuck near the
                prior.
            **kernel_kwargs: Forwarded to ``kernel_factory``.  ``step_size``
                is optional for HMC-family kernels (NUTS / HMC) when
                ``adapt=True`` and ``warmup > 0`` — window adaptation
                picks one.  **Required** for ``adapt=False``, MALA, and
                SG-MCMC.  May include e.g. ``inverse_mass_matrix=``
                (NUTS/HMC), ``num_integration_steps=`` (HMC/SGHMC).

        Returns:
            self, for chaining.
        """
        self.model.bayesian(
            kernel_factory,
            prior=prior,
            warmup=warmup,
            keep=keep,
            thin=thin,
            adapt=adapt,
            **kernel_kwargs,
        )
        return self

    # docstring-from: jno.trace.Model.vi
    def vi(self, factory, *, optimizer, num_samples=8, posterior_draws=500, prior=None, **factory_kwargs):
        """Fit a variational approximation to this model's posterior.

        Mirrors :meth:`bayesian` but optimises the **evidence lower bound**
        (ELBO) of a variational family ``q`` instead of running an MCMC
        chain.  After :meth:`jno.core.core.solve` returns, ``posterior_draws``
        i.i.d. samples are drawn from the fitted ``q`` and stored on the
        model as :attr:`posterior_samples` — same ``(1, N, *param)`` layout
        as the MCMC path, so all downstream code (:func:`crux.eval` with
        ``samples="auto"``, :func:`jno.bayesian.rhat`, wandb stats) keeps
        working transparently.

        Example — mean-field VI on a scalar PDE coefficient::

            import blackjax, optax
            a = jno.np.parameter((1,), key=jax.random.PRNGKey(0), name="a")
            a.vi(
                blackjax.meanfield_vi,
                optimizer=optax.adam(1e-3),
                num_samples=8,
                posterior_draws=500,
            )
            crux = jno.core([residual.mse])
            crux.solve(2000)            # 2000 ELBO optimisation steps
            chain = a.posterior_samples  # (1, 500, 1) — draws from fitted q

        References:
            * Kucukelbir, A., Tran, D., Ranganath, R., Gelman, A., & Blei,
              D. M. (2017).  *Automatic Differentiation Variational
              Inference.*  JMLR 18(1), 430–474.
            * Hoffman, M. D., Blei, D. M., Wang, C., & Paisley, J. (2013).
              *Stochastic Variational Inference.*  JMLR 14(1), 1303–1347.

        Args:
            factory: A blackjax VI factory, e.g. :func:`blackjax.meanfield_vi`.
                Detected via signature (first arg ``logdensity_fn``, second
                ``optimizer``).
            optimizer: An optax ``GradientTransformation`` used to
                optimise the ELBO.  Common choice: ``optax.adam(1e-3)``.
            num_samples: Monte-Carlo sample count used to estimate the ELBO
                at each step.  Higher = lower-variance gradient, slower
                step.  Default 8.
            posterior_draws: After solve(), draw this many i.i.d. samples
                from the fitted variational distribution and store them on
                :attr:`posterior_samples`.  Default 500.
            prior: Optional ``pytree -> float`` log-prior.  Default: the
                same wide isotropic Gaussian (σ=10) used by
                :meth:`bayesian`.
            likelihood_scale: Multiplier on the negative log-likelihood
                term in the ELBO.  Default ``1.0``.  The canonical
                Gaussian-noise log-likelihood is a *sum* over data
                points; jno's ``residual.mse`` returns a *mean*.  For
                mean-field VI in particular, pass ``N_obs`` (or
                ``N_obs / sigma**2``) so the likelihood actually pulls
                the variational mean away from the prior.  Without
                this, VI is often stuck near its initialisation
                because the prior dominates by a factor of
                ``N_obs``.
            init_log_std: Initial value for ``state.rho`` (log-std of the
                variational ``q``) on every weight.  Default ``-3.0``
                (σ ≈ 0.05) — keeps the initial MC ELBO sample tight so
                gradients are low-variance from the start; the
                optimiser then grows rho where the posterior is wide.
                Pass ``0.0`` (σ ≈ 1.0) to restore blackjax's default
                broad init.
            init_mu_at_position: When ``True`` (default), initialise
                ``state.mu`` at the user-supplied position (matches
                numpyro's autoguide).  ``False`` keeps blackjax's
                zero start — only useful on toy problems where the
                MAP is exactly zero.
            **factory_kwargs: Forwarded to ``factory``.  E.g. an explicit
                ``objective=blackjax.vi.meanfield_vi.RenyiAlpha(alpha=0.5)``
                or ``stl_estimator=False``.

        Returns:
            self, for chaining.
        """
        self.model.vi(
            factory,
            optimizer=optimizer,
            num_samples=num_samples,
            posterior_draws=posterior_draws,
            prior=prior,
            **factory_kwargs,
        )
        return self

    # docstring-from: jno.trace.Model.posterior_samples
    @property
    def posterior_samples(self):
        """Post-warmup MCMC samples for this model, or ``None`` if it was not
        configured with :meth:`bayesian`.

        Returns the stacked module pytree (leading axis = number of kept
        samples).  For :func:`jno.np.parameter` models, the single-leaf
        ``_Parameter(value=…)`` wrapper is unwrapped to a plain array, so
        ``a.posterior_samples`` has shape ``(N, *a_shape)`` directly.
        """
        return self.model.posterior_samples

    # docstring-from: jno.trace.Model.posterior_diagnostics
    @property
    def posterior_diagnostics(self):
        """Per-step blackjax kernel info aggregated across the chain.

        Returns a ``{field: (K, N) array}`` dict — one entry per field
        the kernel surfaces:

        * **NUTS / HMC** — ``is_divergent`` (bool), ``acceptance_rate``
          (float), ``energy`` (float).
        * **MALA** — ``acceptance_rate`` only.
        * **SG-MCMC / VI** — ``None``: those kernels expose no
          per-step info object.

        Returns ``None`` if this model is not Bayesian, or if its
        kernel doesn't surface per-step diagnostics.  Inspect
        ``is_divergent`` first — non-zero counts mean the integrator
        is repeatedly failing and the chain cannot be trusted at the
        posted ``step_size`` / ``inverse_mass_matrix``.
        """
        return self.model.posterior_diagnostics

    # docstring-from: jno.trace.Model.initialize
    def initialize(self, weights: Any, *, key: Any = None) -> "ModelCall":
        """Load pretrained weights into this model, or set how its parameters are initialised.

        Applied when the model is initialised (at the first compile), so it can be called before
        ``jno.core(...)`` is built::

            net.initialize("./weights.eqx")                 # an Equinox file
            net.initialize("./runs/ckpts/2000::1")          # an Orbax checkpoint, model key 1
            net.initialize(other_model.module)              # copy another model's weights

            p = jno.np.parameter((1,), key=jax.random.PRNGKey(0))
            p.initialize(jax.nn.initializers.ones)          # a JAX initializer

        Args:
            weights: what to load or how to initialise:

                * ``str`` / ``Path`` — a checkpoint: an Equinox ``.eqx`` file or an Orbax checkpoint
                  directory, optionally ``"<path>::<model_key>"`` to pick one model out of a
                  multi-model checkpoint.
                * a pytree (e.g. another model's ``.module``) — its array leaves are copied directly.
                * a callable initializer ``(key, shape, dtype) -> array`` (e.g.
                  ``jax.nn.initializers.zeros``) — applied to every floating-point array leaf at
                  compile time.
                * a log-density-aware initializer (an object with ``requires_logdensity = True``) —
                  used by the Bayesian samplers to draw the starting state.
            key: PRNG key passed to a callable initializer; ignored for the other forms.

        Returns:
            ``self``, for chaining.
        """
        sym = getattr(self.model, "__dict__", {}).get("_unknown_symbol")
        if sym is not None:
            # `u = d.unknown()`: its start value / initial state (a number, an array, a formula), as on a field
            # from fem_symbols -- see TrialFunction.initialize. Not the weights of a network.
            if key is not None:
                raise TypeError(f"{sym.name}.initialize: an unknown's starting value takes no key=.")
            sym.initialize(weights)
            return self
        self.model.initialize(weights, key=key)
        return self

    # docstring-from: jno.trace.Model.dtype
    def dtype(self, dtype: Any) -> "ModelCall":
        """Set this model's working dtype (parameters **and** compute).

        Casts all floating-point parameters to *dtype* and — at the forward
        seam — casts the model's inputs to match, so the network actually
        *computes* in *dtype* rather than promoting back to float32.  The cast is
        symmetric: it lowers (float32 → bfloat16) **and** promotes (load a
        bfloat16 checkpoint, then ``.dtype(jnp.float32)``), and applies to both
        training and inference.  Integer arrays (e.g. indices) are left unchanged.

        This is the model-precision knob.  **Data** precision (float32 vs
        float64) is JAX's ``jax_enable_x64`` flag — *not* a jNO setting.  Enable
        it before building models/domains (``JAX_ENABLE_X64=1`` or
        ``jax.config.update("jax_enable_x64", True)``).

        Args:
            dtype: A JAX floating dtype object, e.g. ``jnp.bfloat16``,
                ``jnp.float16``, ``jnp.float32`` or ``jnp.float64``.

        Caveats:
            * bfloat16 *compute* degrades autodiff derivatives
              (``.laplacian`` / ``.hessian``) — keep derivative-critical (PINN)
              models in float32 and opt only data-loss / operator backbones into
              bf16.
            * bfloat16 parameters mean the optimizer update also runs in
              bfloat16, which can stall on very small updates.

        Example::

            backbone.dtype(jnp.bfloat16)   # real bf16 compute for this model
            pinn_net.dtype(jnp.float32)    # keep its derivatives full precision
        """
        self.model.dtype(dtype)
        return self

    # docstring-from: jno.trace.Model.summary
    def summary(self):
        """Print and persist a complete model-control summary.

        The summary is always printed to stdout. If a default jNO logger is
        active, the same content is appended to ``<logger.path>/log.log``.

        Returns:
            self (for chaining).
        """
        self.model.summary()
        return self

    # docstring-from: jno.trace.Model.tune
    def tune(self, *, freeze=None, lora=None, optimizer=None, lr=None, dtype=None):
        """Declare per-model tunable options for hyperparameter sweeps.

        Each argument accepts a list of candidate values.  During a sweep
        the tuner searches over all combinations.

        Args:
            freeze: List of bool, e.g. ``[True, False]``.
            lora: List of ``(rank, alpha)`` tuples **or** ``None`` values,
                e.g. ``[(4, 1.0), (8, 1.0), None]``.
            optimizer: List of optax factories, e.g. ``[optax.adam]``.
            lr: List of :class:`LearningRateSchedule` objects.
            dtype: List of dtypes, e.g. ``[jnp.float32, jnp.bfloat16]``.

        Returns:
            self (for chaining).

        Example::

            backbone = nn.poseidon(...)
            backbone.initialize("weights.msgpack")
            backbone.tune(
                freeze=[True, False],
                lora=[(4, 1.0), None],
                optimizer=[optax.adam],
                lr=[lrs.constant(1e-4), lrs.constant(1e-5)],
            )
        """
        self.model.tune(freeze=freeze, lora=lora, optimizer=optimizer, lr=lr, dtype=dtype)
        return self


def _validate_flow_noise(noise, key):
    """Reject the ways ``flow(noise=...)`` could quietly mean something other than an SDE."""
    if noise is None:
        if key is not None:
            raise ValueError(
                "flow(key=...) was given without noise=. The key exists only to drive the SDE "
                "increment, so on a deterministic march it would do nothing -- which reads as "
                "stochastic sampling that is not happening. Pass noise= too, or drop key=."
            )
        return
    if not isinstance(noise, Noise):
        raise TypeError(
            f"flow(noise=...) expects a jno.noise spec (jno.noise.gaussian(...), .uniform(...), "
            f".laplace(...)), got {type(noise).__name__}."
        )
    if getattr(noise, "shape_explicit", False):
        raise ValueError(
            "flow(noise=...) takes the DISTRIBUTION only -- its shape is the state's, resolved per "
            "step from the pytree being marched. `ndim=`/`like=` describe a shape and would be "
            "ignored here, so they are refused rather than silently dropped. Write "
            "jno.noise.gaussian(std=...) with no shape argument."
        )


def _schedule_value(name, value, t, where):
    """Resolve a distribution parameter that may be a **schedule** -- a callable of the march time.

    A plain number passes through. A callable is the sigma_t of an SDE sampler and only has meaning
    while marching, so it raises anywhere there is no march time rather than being silently called
    with the wrong argument (or, worse, used as a float).
    """
    if not callable(value):
        return value
    if t is None:
        raise ValueError(
            f"{name}= was given a schedule (a callable of the march time t), but {where} there is no "
            f"march time to evaluate it at. A schedule is only meaningful inside "
            f"`Model.flow(..., noise=...)`; elsewhere pass a number."
        )
    return value(t)


def draw_distribution(distribution, params, shape, key, t=None, where="at this noise node"):
    """Draw one realisation of *distribution* with *shape*. The single implementation.

    Shared by the evaluator's ``Noise`` handler and by the SDE increment inside
    :func:`march_velocity`, so a noise node means the same thing in a term list and in a march.
    Parameters may be schedules (callables of *t*) only where a march time exists.
    """

    def par(name, default):
        return _schedule_value(name, params.get(name, default), t, where)

    if distribution == "gaussian":
        return jax.random.normal(key, shape) * par("std", 1.0)
    if distribution == "uniform":
        return jax.random.uniform(key, shape, minval=par("low", -1.0), maxval=par("high", 1.0))
    if distribution == "laplace":
        std = par("std", 1.0)
        u = jax.random.uniform(key, shape, minval=1e-6, maxval=1.0 - 1e-6) - 0.5
        return -jnp.sign(u) * jnp.log(1.0 - 2.0 * jnp.abs(u)) * std / jnp.sqrt(2.0)
    raise ValueError(f"Unknown noise distribution {distribution!r}. Choose from: 'gaussian', 'uniform', 'laplace'.")


def _diffusion_from_noise(noise):
    """Build the per-step SDE increment from a ``jno.noise`` spec, or ``None`` for a plain ODE.

    The increment is ``draw * sqrt(|dt|)`` -- Euler--Maruyama on top of the deterministic step. The
    magnitude uses ``|dt|`` so a *decreasing* grid (marching data back to its latent) is a real
    backward SDE rather than a NaN from ``sqrt`` of a negative step.
    """
    if noise is None:
        return None

    def diffusion(t0, dt, state, key):
        leaves, treedef = jax.tree_util.tree_flatten(state)
        keys = jax.random.split(key, len(leaves))
        scale = jnp.sqrt(jnp.abs(dt))
        drawn = [
            draw_distribution(noise.distribution, noise.params, jnp.shape(leaf), k, t=t0, where="in this march") * scale
            for leaf, k in zip(leaves, keys)
        ]
        return jax.tree_util.tree_unflatten(treedef, drawn)

    return diffusion


def resolve_flow_times(time):
    """Normalise the ``time=`` argument of :meth:`Model.flow` to the grid POINTS.

    An array (or any sequence) is the primary form and is taken as the grid itself, so a non-uniform
    schedule needs no extra argument, and a *decreasing* grid marches the ODE backwards -- which is
    how the same trained velocity encodes data back to its latent. A ``(t0, t1, n)`` triple is sugar
    for ``linspace(t0, t1, n)``; ``n`` counts grid POINTS, matching ``domain(time=(t0, t1, n))``, so
    the number of steps is ``n - 1``.
    """
    if isinstance(time, tuple) and len(time) == 3 and isinstance(time[2], int):
        t0, t1, n = time
        if int(n) < 2:
            raise ValueError(f"time=(t0, t1, n): n counts grid POINTS and must be >= 2 (n - 1 steps), got n={n}.")
        return jnp.linspace(float(t0), float(t1), int(n))

    ts = jnp.asarray(time, dtype=jnp.result_type(float))
    if ts.ndim != 1 or ts.shape[0] < 2:
        raise ValueError(
            f"time= must be a 1-D sequence of at least 2 grid points, or a (t0, t1, n) triple; got shape {tuple(ts.shape)}."
        )
    return ts


def march_velocity(apply, x0, ts, save=False, diffusion=None, key=None):
    """March ``dx/dt = apply(x, t)`` over the grid points *ts*, returning the endpoint (or the path).

    Heun's method (explicit trapezoid): second order, two evaluations per step, and no state beyond
    ``x`` -- see Butcher, *Numerical Methods for Ordinary Differential Equations* (2nd ed., 2016),
    §2.3. Fixed-step and explicit: there is no adaptive control and no error estimate, so the step
    count in *ts* is the accuracy knob.

    The step sizes are the consecutive differences of *ts*, so a non-uniform grid and a decreasing
    one both work with no flag. The state is any **pytree**; ``apply`` must return the same structure,
    which is checked at trace time. Written as one :func:`jax.lax.scan`, so the whole march is
    reverse-mode differentiable in ``x0``, in the weights ``apply`` closes over, and in *ts*.

    With *diffusion* the march becomes an **SDE**: the deterministic Heun step is taken first and the
    increment ``diffusion(t0, dt, x, subkey)`` is added after it (Euler--Maruyama). Each step draws
    from ``fold_in(key, i)``, so the increments are **independent across steps** -- a single shared
    draw would not be Brownian motion at all, and its endpoint variance would be wrong by a factor of
    the step count. Mixing a second-order deterministic step with an Euler--Maruyama increment gives
    strong order 1/2 overall, as any explicit fixed-step SDE scheme without Levy-area terms does.
    """
    ts = jnp.asarray(ts)

    def step(x, i):
        t0, t1 = ts[i], ts[i + 1]
        dt = t1 - t0
        k1 = apply(x, t0)
        if jax.tree_util.tree_structure(k1) != jax.tree_util.tree_structure(x):
            raise ValueError(
                f"the velocity must return the same pytree structure as the state it is handed: "
                f"state is {jax.tree_util.tree_structure(x)}, velocity returned "
                f"{jax.tree_util.tree_structure(k1)}."
            )
        predictor = jax.tree_util.tree_map(lambda a, b: a + dt * b, x, k1)
        k2 = apply(predictor, t1)
        nxt = jax.tree_util.tree_map(lambda a, b, c: a + 0.5 * dt * (b + c), x, k1, k2)
        if diffusion is not None:
            # A fresh subkey PER STEP -- reusing one draw across the march is the failure this
            # guards: the increments would be perfectly correlated and the endpoint variance would
            # come out a factor of `len(ts) - 1` too large, worsening as the step count is raised.
            increment = diffusion(t0, dt, nxt, jax.random.fold_in(key, i))
            nxt = jax.tree_util.tree_map(lambda a, b: a + b, nxt, increment)
        return nxt, (nxt if save else None)

    x_end, path = jax.lax.scan(step, x0, jnp.arange(ts.shape[0] - 1))
    if not save:
        return x_end
    # Prepend the initial state so the trajectory lines up with `ts` one-for-one.
    return jax.tree_util.tree_map(lambda a, b: jnp.concatenate([a[None], b], axis=0), x0, path)


class Flow(Placeholder):
    """A network marched as an ODE velocity field, ``dx/dt = v(x, t, *cond)``.

    Produced by :meth:`Model.flow` when its initial state is *symbolic*, so the march composes into a
    ``jno.core([...])`` term list rather than only running after training. That is what makes a
    constraint on **generated** samples expressible (a PDE residual on what the model produces) and
    what lets a gradient reach an optimisable latent through the whole march.

    Handed a concrete array instead, :meth:`Model.flow` runs the march eagerly and returns the array;
    this node is never built. Both routes share :func:`march_velocity` and the evaluator's
    ``_apply_model``, so ``freeze`` / ``lora`` / ``dtype`` apply identically either way.

    Args:
        model: the velocity network ``v``.
        x0: the initial state (a symbolic expression).
        cond: extra conditioning inputs passed to ``v`` after ``(x, t)``.
        ts: the time points of the march.
        save: ``True`` returns the state at every time in ``ts``; ``False`` only the final state.
        noise: a ``jno.noise`` spec, which turns the march into an SDE; ``None`` for an ODE.
        key: PRNG key for the noise.
    """

    def __init__(self, model, x0, cond, ts, save=False, noise=None, key=None):
        self.model = model
        self.x0 = x0
        self.cond = list(cond)
        self.ts = ts
        self.save = bool(save)
        # A `jno.noise` spec turns the march into an SDE. It is NOT exposed through `args`: it names
        # a distribution rather than a sub-expression, has no children (shape arguments are refused),
        # and evaluating it as an array would draw once for the whole march -- the one thing the
        # per-step redraw exists to prevent.
        self.noise = noise
        self.key = key
        self.op_id = _next_op_id()

    @property
    def args(self):
        """The traced children of the march, ``[x0, *cond]``, for the generic tree walkers."""
        return [self.x0, *self.cond]

    def __repr__(self):
        cond = "".join(f", {c}" for c in self.cond)
        sde = f", sde={self.noise.distribution}" if self.noise is not None else ""
        return f"flow({self.model}, {self.x0}{cond}, steps={int(jnp.asarray(self.ts).shape[0]) - 1}{sde})"


class TunableModule(Placeholder):
    """A module CLASS plus an architecture search space, instantiated lazily by the tuner.

    Behaves like :class:`Model`, but the module is built from the hyperparameters the tuner picks.

    Args:
        module_cls: the module class to instantiate.
        space: the :class:`ArchSpace` describing its tunable constructor arguments.
    """

    def __init__(self, module_cls: Type, space: "ArchSpace"):
        self.module_cls = module_cls
        self.space = space
        self.layer_id = _next_op_id()
        self._current_instance: Optional[Model] = None

    def __call__(self, *args):
        """Call with variables - creates ModelCall."""
        # If we have a current instance (during solve), use it
        if self._current_instance is not None:
            return self._current_instance(*args)
        # Otherwise create a placeholder call
        return TunableModuleCall(self, list(args))

    def instantiate(self, arch: "Arch", *, key=None):
        """Create module instance with given architecture.

        For equinox modules, pass ``key`` for random initialization.
        Falls back to ``module_cls(arch=arch)`` if the constructor
        does not accept a ``key`` keyword.
        """
        if key is not None:
            try:
                return self.module_cls(arch=arch, key=key)
            except TypeError:
                return self.module_cls(arch=arch)
        return self.module_cls(arch=arch)


class TunableModuleCall(Placeholder):
    """A call of a :class:`TunableModule`, resolved to a concrete model at solve time.

    Args:
        model: the tunable module.
        args: the call's arguments.
    """

    def __init__(self, model: TunableModule, args: list):
        self.model = model
        self.args = args
        self.op_id = _next_op_id()

    def __repr__(self):
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.model}({args_str})"

    def dont_show(self):
        """If called will NOT display the network architecture."""
        self.model.module_cls._show = False
        return self


class OperationDef(Placeholder):
    """An operation definition: a traced expression reusable as a function of its input Variables.

    Calling it with Variables returns an :class:`OperationCall` that is evaluated during solve
    iterations.

    Args:
        expr: the expression that defines the operation.
        input_vars: the Variables that form its input signature; ``None`` collects them from ``expr``.
    """

    def __init__(self, expr: Placeholder, input_vars: List[Variable] | None = None):
        self.expr = expr
        self.input_vars = input_vars or []
        self.name: str | None = None
        self.op_id = _next_op_id()

        # Collect all variables from the expression to determine input signature
        self._collected_vars = self._collect_variables(expr)

        # Check if this operation has trainable layers
        self.has_trainable = self._has_trainable_layers(expr)

    def _collect_variables(self, expr) -> List[Variable]:
        """Collect all Variable and TensorTag placeholders from expression."""
        vars_found = []
        seen_ids = set()

        def visit(node):
            if isinstance(node, (Variable, TensorTag)):
                if id(node) not in seen_ids:
                    seen_ids.add(id(node))
                    vars_found.append(node)
            elif isinstance(node, (ModelCall, Flow, Noise)):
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
            elif isinstance(node, OperationCall):
                for arg in node.args:
                    visit(arg)
            elif isinstance(node, GroupedAssembly):
                if node.volume_value_expr is not None:
                    visit(node.volume_value_expr)
                if node.volume_grad_expr is not None:
                    visit(node.volume_grad_expr)
                for bnd_expr in node.boundary_value_exprs.values():
                    visit(bnd_expr)
            elif isinstance(node, Assembly):
                visit(node.expr)

        visit(expr)
        return vars_found

    def _has_trainable_layers(self, expr) -> bool:
        """Check if expression contains Model nodes."""

        def visit(node):
            if isinstance(node, Model):
                return True
            elif isinstance(node, (ModelCall, Flow)):
                return True  # ModelCall contains a trainable Model
            elif isinstance(node, BinaryOp):
                return visit(node.left) or visit(node.right)
            elif isinstance(node, FunctionCall):
                return any(visit(arg) for arg in node.args if isinstance(arg, Placeholder))
            elif isinstance(node, OperationCall):
                return node.operation.has_trainable
            elif isinstance(node, Assembly):
                return visit(node.expr)
            elif isinstance(node, GroupedAssembly):
                val_has = visit(node.volume_value_expr) if node.volume_value_expr is not None else False
                grad_has = visit(node.volume_grad_expr) if node.volume_grad_expr is not None else False
                bnd_has = any(visit(expr) for expr in node.boundary_value_exprs.values())
                return val_has or grad_has or bnd_has
            return False

        return visit(expr)

    def __call__(self, *args) -> "OperationCall":
        """Call operation with specific variables.

        If no arguments passed, uses original variables (no substitution).
        If fewer arguments passed than variables, fills remaining from original variables.
        Example: For Op with vars (x, t, a), calling Op(x0, t0) gives (x0, t0, a).
        """
        n_vars = len(self._collected_vars)
        if len(args) > n_vars:
            var_names = [str(v) for v in self._collected_vars]
            raise ValueError(
                f"Op[{self.op_id}] has {n_vars} variable(s) {var_names}, "
                f"but {len(args)} argument(s) were passed: {[str(a) for a in args]}"
            )
        # Fill in missing args from original variables
        if len(args) < n_vars:
            args = args + tuple(self._collected_vars[len(args) :])
        return OperationCall(self, args)

    def __repr__(self):
        return f"Op[{self.op_id}]"


class OperationCall(Placeholder):
    """A call of an :class:`OperationDef` on specific inputs, e.g. ``u(x, y)``.

    Args:
        operation: the operation being called.
        args: the inputs, Variables or other operation calls, one per input Variable.
    """

    def __init__(self, operation: OperationDef, args: tuple):
        self.operation = operation
        self.args = args  # Variables or other OperationCalls
        self.op_id = _next_op_id()

    def __repr__(self):
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.operation}({args_str})"


class Hessian(Placeholder):
    """Second-order differential operator; built by :meth:`Placeholder.d2`, ``.dd`` and ``.laplacian``.

    When ``trace=False`` (default), computes the full Hessian matrix ``H[i,j] = d²u / (dxᵢ dxⱼ)``.
    When ``trace=True``, computes the Laplacian (trace of the Hessian), ``∇²u = Σᵢ d²u/dxᵢ²``.

    Args:
        target: the expression to differentiate.
        variables: the Variables to differentiate with respect to (one or a list).
        scheme: how the derivative is computed:

            * ``"automatic_differentiation"`` (default) — the global Hessian mode set via :func:`jno.setup`.
            * ``"automatic_differentiation:fwd-over-rev"``, ``":fwd-over-fwd"``, ``":rev-over-rev"``,
              ``":rev-over-fwd"`` — the nesting of ``jacfwd`` / ``jacrev``.
            * ``"finite_difference"`` (optional sub-schemes ``":cotangent"`` (2-D), ``":lsq"``).
        trace: ``True`` sums the diagonal (Laplacian) instead of returning the full matrix.
    """

    def __init__(
        self,
        target: "Placeholder",
        variables: Optional[List[Variable]] = None,
        scheme: str = "automatic_differentiation",
        trace: bool = False,
    ):
        self.target = target
        self.variables = list(variables) if isinstance(variables, (list, tuple)) else [variables]
        self.scheme = scheme
        self.trace = trace  # True → Laplacian (sum of diagonal)
        weak_vars = [v for v in self.variables if isinstance(v, Placeholder)]
        _propagate_weak(self, target, *weak_vars)

    def __repr__(self):
        var_names = ", ".join(str(v) for v in self.variables)
        kind = "∇²" if self.trace else "Hessian"
        return f"{kind}({self.target}, [{var_names}])"


class Jacobian(Placeholder):
    """First-order differential operator; built by :meth:`Placeholder.d` and ``.diff``.

    Computes ``J[i] = du/dxᵢ`` for each variable ``xᵢ``. When only one variable is supplied this is a
    partial derivative, and the result is squeezed to a scalar per point.

    Args:
        target: the expression to differentiate.
        variables: the Variables to differentiate with respect to (one or a list).
        scheme: how the derivative is computed:

            * ``"automatic_differentiation"`` (default) — the global AD mode set via :func:`jno.setup`.
            * ``"automatic_differentiation:forward"`` / ``":reverse"`` — ``jax.jacfwd`` / ``jax.jacrev``.
            * ``"finite_difference"`` (optional sub-schemes ``":lsq"``, ``":uniform"``,
              ``":inverse_distance"``).
    """

    def __init__(
        self,
        target: "Placeholder",
        variables: List[Union[Variable, None]],
        scheme: str = "automatic_differentiation",
    ):
        self.target = target
        self.variables = list(variables) if isinstance(variables, (list, tuple)) else [variables]
        self.scheme = scheme
        weak_vars = [v for v in self.variables if isinstance(v, Placeholder)]
        _propagate_weak(self, target, *weak_vars)

    def __repr__(self):
        var_names = ", ".join(str(v) for v in self.variables)
        return f"Jacobian({self.target}, [{var_names}])"


class NormalDerivative(Placeholder):
    """The normal derivative ``∂(target)/∂n`` of a field bound to a boundary region.

    A lightweight marker (like the RT normal-flux BC): it carries **no** explicit normal — the physical
    outward normal is recomputed per boundary edge at assembly. ``target`` is the region-bound field (e.g.
    ``u(xr, yr)``), so the enclosing constraint's region/trial detection walks through it unchanged. Used for
    the essential **rotation** BC ``u.dn(region) - h`` (pin ``∂u/∂n``) on the C¹/Morley plate elements, and
    for the Phase-2 natural moment/shear boundary terms via the test function's ``phi.dn(region)``.
    """

    def __init__(self, target: "Placeholder"):
        self.target = target
        _propagate_weak(self, target)

    def __repr__(self):
        return f"NormalDerivative({self.target})"


def _is_per_point_field(expr) -> bool:
    """Whether ``expr`` certainly has one entry per collocation point along its first axis.

    True for a network or a coordinate and for what pointwise operations build from them (arithmetic, a
    component ``[..., i]``, a derivative); anything else met on the way (a reduction, an integral, a
    user function, a FE symbol) makes the answer "not certain", and :meth:`Placeholder.__getitem__` then
    indexes as asked. Used by :func:`refuse_point_index`.
    """
    seen, stack, found = set(), [expr], False
    while stack:
        n = stack.pop()
        if id(n) in seen or not isinstance(n, Placeholder):
            continue
        seen.add(id(n))
        if isinstance(n, Variable):
            if getattr(n, "axis", "spatial") != "spatial":
                return False
            found = True
        elif isinstance(n, ModelCall):  # per point through its inputs; a parameter (no inputs) is not
            stack.extend(a for a in n.args if isinstance(a, Placeholder))
        elif isinstance(n, BinaryOp):
            stack.extend((n.left, n.right))
        elif isinstance(n, (Jacobian, Hessian)):
            stack.append(n.target)
        elif isinstance(n, FunctionCall) and getattr(n, "getitem_key", (None,))[:1] == (Ellipsis,):
            stack.extend(a for a in n.args if isinstance(a, Placeholder))
        elif not isinstance(n, (Literal, Constant)):
            return False
    return found


def _component_keeps_axis(expr) -> bool:
    """Whether the component ``expr[..., i]`` keeps its axis, i.e. is ``(N, 1)`` rather than ``(N,)``.

    A per-point field -- a network, a grid unknown (``domain.unknown()``), data, or any expression built from
    them -- is ``(N, k)``, and every per-point scalar in a trace is ``(N, 1)``. A bare ``(N,)`` component
    broadcasts against an ``(N, 1)`` coordinate or source to ``(N, N)``, and the residual's ``.mse`` is then a
    plausible number of the wrong problem. So such a component keeps its axis, on every path (FDM, PINN, and a
    network trial inside ``jno.fem``), and the same term means the same thing on each.

    FE symbols (trial and test functions), frozen FE solutions (``FrozenField``) and FE fields stored per cell
    or per quadrature point are the exception: the weak-form assemblers lower them and read the bare
    component."""
    from ..utils.solver.solver_helper import iter_children

    seen, stack = set(), [expr]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        if isinstance(n, (TrialFunction, TestFunction, FrozenField)):
            return False
        fem_field = getattr(getattr(n, "model", None), "_fem_field", None)
        if fem_field is not None and fem_field != "node":
            return False
        stack.extend(iter_children(n) or ())
    return True


def _check_symmetric_shape(value_shape, symmetric) -> bool:
    """``symmetric=True`` is meaningful for a square matrix field only; anything else is refused."""
    symmetric = bool(symmetric)
    if symmetric and not (len(value_shape) == 2 and int(value_shape[0]) == int(value_shape[1])):
        raise ValueError(
            f"symmetric=True needs a square matrix field, value_shape=(n, n); got value_shape={tuple(value_shape)}."
        )
    return symmetric


class _FieldComponentIndex:
    """``field[i]`` is the i-th COMPONENT — the mixin that makes one spelling mean one thing.

    :class:`Placeholder` indexes an array the ordinary way, i.e. the **leading** axis. That is right
    for a plain tensor and wrong for a FEM field, whose leading axis at assembly is the quadrature
    points (and, for a test function, the DOFs after it) — the component axis is **last**. The typed
    views have always known this: ``VectorView[i]`` is :meth:`~views.VectorView.component`, built as
    ``expr[..., i]``. So ``u.vector[0]`` and ``u(region)[0]`` selected a component while a bare
    ``u[0]`` sliced quadrature points and blew up in the assembler with a raw broadcast error naming
    no jNO concept.

    Inserting the ellipsis here makes the raw spelling agree with the view. ``getitem_key`` then reads
    ``(Ellipsis, i)`` exactly as the view's already did, so the consumers that recover a component
    from it — the per-component Dirichlet spec and the component-gradient branch of the assembler —
    are unaffected.
    """

    @property
    def T(self):
        """A matrix field's transpose swaps its two VALUE axes. The array ``.T`` would reverse every axis,
        and at assembly the leading ones are quadrature points (and test DOFs)."""
        if len(tuple(getattr(self, "value_shape", ()) or ())) == 2:
            return FunctionCall(lambda x: jnp.swapaxes(x, -1, -2), [self], "transpose")
        return Placeholder.T.fget(self)

    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        if any(k is Ellipsis for k in keys):
            return Placeholder.__getitem__(self, key)  # explicit `u[..., i]`: already unambiguous
        if not tuple(getattr(self, "value_shape", ()) or ()):
            raise TypeError(
                f"{type(self).__name__}[{key!r}]: this field is scalar (value_shape == ()), so it has no "
                "components to index. For a derivative write `u.d(x)` (or `u.x` on a bound view); to index "
                "a plain array, index the array rather than the field."
            )
        return Placeholder.__getitem__(self, (Ellipsis,) + keys)


class DiffSlot(Placeholder):
    """A leaf standing in for a value injected at evaluation time — the hole :class:`Diff` differentiates
    through. Carries no children and no coordinates, so it composes as a plain value in any formula. Not
    user-facing: it exists only inside the rewritten copy of a :class:`Diff` target.

    Args:
        key: the name under which the evaluator injects the value.
        value_shape: the per-point shape of the injected value; ``()`` for a scalar.
    """

    def __init__(self, key: str, value_shape=()):
        self.key = str(key)
        self.value_shape = tuple(value_shape)

    def __repr__(self):
        return f"DiffSlot({self.key})"


class Diff(Placeholder):
    """``∂(target)/∂(wrt)`` — a scalar trace expression differentiated w.r.t. another **expression**.

    The constitutive counterpart of :class:`Jacobian`, which differentiates w.r.t. a spatial coordinate.
    It is what lets a hyperelastic material be written as its stored energy: given ``psi(F)``, the 1st
    Piola-Kirchhoff stress is ``P = diff(psi, F)`` rather than a hand-derived ``S = 2 dpsi/dC`` followed
    by ``P = F S``. See :func:`jno.np.diff`.

    ``wrt`` is matched **by identity** inside ``target`` — bind it to a variable and reuse that variable.
    A freshly rebuilt expression is a different node, would match nothing, and would differentiate to a
    silent zero, so the constructor rejects it here rather than at assembly.
    """

    _slot_counter = 0

    def __init__(self, target: "Placeholder", wrt: "Placeholder"):
        target = target._expr if hasattr(target, "_expr") else target
        wrt = wrt._expr if hasattr(wrt, "_expr") else wrt
        if not isinstance(wrt, Placeholder):
            raise TypeError(f"jno.np.diff: `wrt` must be a trace expression, got {type(wrt).__name__}.")
        if contains_integral(target):
            raise ValueError(
                "jno.np.diff: the differentiated expression contains an Integral. `diff` is POINTWISE — it "
                "differentiates a value at each quadrature point — so a reduced (integrated) target would "
                "silently give the derivative of the sum. Differentiate the integrand, then integrate."
            )
        Diff._slot_counter += 1
        self._slot = DiffSlot(f"__diff_{Diff._slot_counter}__", getattr(wrt, "value_shape", ()))
        rewritten = substitute(target, {wrt: self._slot})
        if rewritten is target:
            raise ValueError(
                "jno.np.diff: `wrt` does not occur in the expression being differentiated, so the "
                "derivative would be identically zero. `wrt` is matched by IDENTITY: bind it once "
                "(`F = I + grad(u, X)`) and pass that same object, rather than rebuilding it inline."
            )
        if contains_cellwise(rewritten):
            # `Diff` evaluates as `grad(sum(target))`, which IS the per-point derivative only because the
            # quadrature axis is a batch axis. A `cellwise` left in the differentiated expression couples
            # the points, so the sum's gradient would be the CELL-summed derivative, silently. Note the
            # check is on the REWRITTEN target: a `cellwise` living entirely inside `wrt` (F-bar's
            # `Fbar = (cellwise(det F)/det F)**(1/3) F`) is replaced by the value slot and is fine.
            raise ValueError(
                "jno.np.diff: the differentiated expression contains a `jno.np.cellwise` projection. "
                "`diff` is POINTWISE — it relies on the quadrature axis being a batch axis — and a "
                "per-cell mean couples the points, so the result would be the cell-summed derivative "
                "rather than the per-point one. Project the DERIVATIVE instead: `cellwise(diff(psi, F))`, "
                "or move the projection inside `wrt` (`Fbar = (cellwise(det(F))/det(F))**(1/3) * F`, then "
                "`diff(psi, Fbar)`), which is the F-bar form and is supported."
            )
        del rewritten  # built only to validate; the evaluator rebuilds it from the CURRENT children,
        # because `substitute` may later rewrite this node's own target/wrt and a cached copy would go stale.
        self.target = target  # kept so trial/field/region detection walks the ORIGINAL expression
        self.wrt = wrt
        self.value_shape = tuple(getattr(wrt, "value_shape", ()))
        _propagate_weak(self, target, wrt)

    def rewritten(self):
        """``target`` with ``wrt`` replaced by this node's value slot — rebuilt on demand."""
        return substitute(self.target, {self.wrt: self._slot})

    def __repr__(self):
        return f"Diff({self.target}, wrt={self.wrt})"


class RootSlot(Placeholder):
    """The unknown of a :class:`Root`: a leaf whose value the evaluator injects while it solves. Indexing it
    picks a COMPONENT (``g[0]``, ``g[i, j]``), never a quadrature point. Not user-facing on its own."""

    def __init__(self, key: str, value_shape=()):
        self.key = str(key)
        self.value_shape = tuple(value_shape)

    def __getitem__(self, key):
        k = key if isinstance(key, tuple) else (key,)
        if len(k) > len(self.value_shape) or not all(isinstance(i, int) for i in k):
            raise IndexError(
                f"jno.np.root: the unknown has per-point shape {self.value_shape}; index it by component with "
                f"integers (`g[0]`, `g[0, 1]`), got {key!r}."
            )
        fc = FunctionCall(lambda a, _k=k, _r=len(self.value_shape): _component(a, _k, _r), [self], name="getitem")
        fc.getitem_key = (Ellipsis,) + k
        return fc

    def __repr__(self):
        return f"RootSlot({self.key})"


def _component(a, k, rank):
    """Component ``k`` of a per-point value ``a`` of shape ``(n_quad, *value_shape)`` (rank = len(value_shape)),
    as a per-point scalar ``(n_quad, 1)`` -- the convention of every other component in a trace (see
    ``_component_keeps_axis``), and what keeps a residual stacked component-first, ``(n, n_quad, 1)``, apart
    from one stacked point-first, ``(n_quad, n)``, even when ``n`` equals the number of points."""
    lead = a.ndim - rank
    return a[(slice(None),) * lead + tuple(k)][..., None]


class Root(Placeholder):
    """``x`` with ``residual(x) = 0``, solved independently at every quadrature point. See :func:`jno.np.root`.

    ``target`` is the residual written in the unknown :class:`RootSlot` ``slot``; it is a walked child, so the
    trial, history reads, parameters and coordinates inside it are found by every pass (nonlinearity, history
    depth, parameter packing). ``x0`` (a number, an array of the unknown's shape, or an expression) is the
    starting guess."""

    _slot_counter = 0

    def __init__(self, fn, x0=0.0, *, tol=1e-12, maxiter=50):
        x0b = x0._expr if hasattr(x0, "_expr") else x0
        if isinstance(x0b, Placeholder):
            vs = tuple(getattr(x0b, "value_shape", ()) or ())  # an expression start: its declared shape
        else:
            vs = tuple(np.shape(x0b))  # a number or an array: the unknown's per-point shape
        Root._slot_counter += 1
        self._slot = RootSlot(f"__root_{Root._slot_counter}__", vs)
        residual = fn(self._slot)
        residual = residual._expr if hasattr(residual, "_expr") else residual
        if not isinstance(residual, Placeholder) or not any(n is self._slot for n in _walk_nodes(residual)):
            raise ValueError(
                "jno.np.root: the residual does not depend on its unknown (the argument the function is called "
                "with), so there is nothing to solve for. Write the residual in that argument: "
                "`root(lambda g: g**3 + g - a, x0=0.0)`."
            )
        if contains_integral(residual):
            raise ValueError(
                "jno.np.root: the residual contains an Integral. `root` is POINTWISE -- one equation per "
                "quadrature point -- so a reduced residual would couple every point. Solve a global equation "
                "as a field of the form instead."
            )
        if contains_cellwise(residual):
            raise ValueError(
                "jno.np.root: the residual contains a `jno.np.cellwise` projection, which couples the points of "
                "a cell; `root` solves each point on its own. Project the result instead: `cellwise(root(...))`."
            )
        self.target = residual
        self.x0 = x0b
        self.tol = float(tol)
        self.maxiter = int(maxiter)
        if self.maxiter < 1 or not (self.tol > 0):
            raise ValueError(f"jno.np.root: maxiter must be >= 1 and tol > 0; got maxiter={maxiter}, tol={tol}.")
        self.value_shape = vs
        _propagate_weak(self, residual)

    @property
    def slot(self):
        return self._slot

    def __getitem__(self, key):
        k = key if isinstance(key, tuple) else (key,)
        if self.value_shape and all(isinstance(i, int) for i in k) and len(k) <= len(self.value_shape):
            fc = FunctionCall(lambda a, _k=k, _r=len(self.value_shape): _component(a, _k, _r), [self], name="getitem")
            fc.getitem_key = (Ellipsis,) + k
            return fc
        return super().__getitem__(key)

    def __repr__(self):
        return f"Root({self.target})"


def _walk_nodes(node):
    """Every trace node below ``node`` (``node`` included), through the walked children."""
    seen, stack = set(), [node]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        yield n
        for _kind, _attr, val in _iter_placeholder_children(n):
            if isinstance(val, Placeholder):
                stack.append(val)
            elif isinstance(val, (list, tuple)):
                stack.extend(v for v in val if isinstance(v, Placeholder))


class Cellwise(Placeholder):
    """``expr`` projected onto the piecewise constants — its quadrature-weighted mean over one cell,
    broadcast back to that cell's quadrature points.

    This is the L2 projection onto P0 restricted to an element, ``(∫_K expr dx) / (∫_K dx)``, and it is
    what the locking-free strain measures are written with: B-bar replaces the volumetric strain by its
    cell mean, F-bar does the same to ``det F``. See :func:`jno.np.cellwise`.

    It is **weighted**, not a plain mean over quadrature points. The two agree only when the rule's
    weights are equal — false for higher-degree simplex rules, and false on curved or tensor-product
    cells where the measure varies within the cell.

    The reduction is over the quadrature axis of a *single* cell: the element kernel is a function of one
    cell index, so it cannot average across cells.

    Args:
        target: the expression to average; must not itself contain an integral.

    Raises:
        TypeError: if ``target`` is not a trace expression.
        ValueError: if ``target`` contains an integral.
    """

    def __init__(self, target: "Placeholder"):
        target = target._expr if hasattr(target, "_expr") else target
        if not isinstance(target, Placeholder):
            raise TypeError(f"jno.np.cellwise: expected a trace expression, got {type(target).__name__}.")
        if contains_integral(target):
            raise ValueError(
                "jno.np.cellwise: the projected expression contains an Integral. `cellwise` is a "
                "PER-CELL projection of a pointwise quantity — an already-reduced target has no "
                "quadrature axis left to average over. Project the integrand, then integrate."
            )
        self.target = target
        self.value_shape = tuple(getattr(target, "value_shape", ()))
        _propagate_weak(self, target)

    def __repr__(self):
        return f"Cellwise({self.target})"


class InsideValue(Placeholder):
    """``target`` read from inside the domain at a boundary face: in the cell (or control volume) next to the face,
    not at the face itself. Created by ``q.bind(x=xb, y=yb).inside``.

    A ``jno.fvm`` boundary condition ``qb - G(qb.inside)`` gives the face its outer state as a function of the inside
    one, the state on the other side of its Riemann problem: an open outflow (``G`` the identity), an outlet held at a
    back pressure, an inflow from a plenum at the inside pressure, a valve that closes into a mirror (a wall). In a
    cell it is the cell's own value. Only finite volumes have an inside of a face; ``jno.fdm`` and ``jno.fem`` refuse
    it.

    Args:
        target: the expression to read inside (a bound unknown, or any expression of the unknowns).
    """

    def __init__(self, target: "Placeholder"):
        target = target._expr if hasattr(target, "_expr") else target
        if not isinstance(target, Placeholder):
            raise TypeError(f".inside: expected a trace expression, got {type(target).__name__}.")
        self.target = target
        self.value_shape = tuple(getattr(target, "value_shape", ()))
        _propagate_weak(self, target)

    def __repr__(self):
        return f"InsideValue({self.target})"


def contains_cellwise(expr) -> bool:
    """True if ``expr`` contains a :class:`Cellwise` per-cell projection anywhere."""
    seen: set = set()

    def walk(node) -> bool:
        if not isinstance(node, Placeholder) or id(node) in seen:
            return False
        seen.add(id(node))
        if isinstance(node, Cellwise):
            return True
        for _kind, _attr, val in _iter_placeholder_children(node):
            if isinstance(val, Placeholder):
                if walk(val):
                    return True
            else:
                if any(walk(c) for c in val if isinstance(c, Placeholder)):
                    return True
        return False

    return walk(expr)


def contains_integral(expr) -> bool:
    """True if ``expr`` contains an :class:`Integral` / :class:`IntegralTime` / :class:`Norm` reduction anywhere
    (a value over the whole region, not per point)."""
    seen: set = set()

    def walk(node) -> bool:
        if not isinstance(node, Placeholder) or id(node) in seen:
            return False
        seen.add(id(node))
        if isinstance(node, (Integral, IntegralTime, Norm)):
            return True
        for _kind, _attr, val in _iter_placeholder_children(node):
            if isinstance(val, Placeholder):
                if walk(val):
                    return True
            else:
                if any(walk(c) for c in val if isinstance(c, Placeholder)):
                    return True
        return False

    return walk(expr)


class Integral(Placeholder):
    """Mesh-based integral reduction of an expression over its domain region.

    Created by :meth:`Placeholder.integrate`. The region (boundary vs volume) is auto-detected at
    evaluation time from the Variable tags inside ``target`` via ``domain._boundary_registry``.

    When ``integration_var`` is set (the outer/collocation Variable), the evaluator uses ``jax.vmap``
    to return an ``(N, 1)`` array instead of a scalar, enabling non-separable Fredholm kernels.

    Args:
        target: the integrand.
        integration_var: the outer Variable for a kernel integral (one value per outer point);
            ``None`` integrates to a scalar.
        quadrature: ``"nodal"`` (mesh-node weights, the default) or an integer quadrature degree.
    """

    def __init__(self, target: "Placeholder", integration_var: "Variable | None" = None, quadrature: "str | int" = "nodal"):
        self.target = target
        self.integration_var = integration_var
        self.quadrature = quadrature
        _propagate_weak(self, target)

    def __repr__(self):
        if self.integration_var is not None:
            return f"Integral({self.target}, outer={self.integration_var})"
        return f"Integral({self.target})"


class Norm(Placeholder):
    """A function-space norm of ``target`` over its domain region (a scalar). Created by :meth:`Placeholder.norm`.

    ``squared=True`` is the squared norm; ``norm ** 2`` produces it, so the gradient has no square root. The
    backend is chosen at evaluation from the domain (see :mod:`jno.residual_norms`) and recorded in
    ``backend`` (``"points"``, ``"region"``, ``"grid"`` or ``"mesh"``).

    Args:
        target: the field whose norm is taken.
        space: the space name (``"l2"``, ``"L2"``, ``"L1"``, ``"Linf"``, ``"H1"``, ``"H-1"``, ``"H^s"``).
        bc: ``"dirichlet"`` or ``"neumann"``, the test space of a negative order.
        scale: the ``scale`` in ``(scale - Laplace)^s``; 0 gives the seminorm.
        method: force a backend (``"grid"``, ``"mesh"``, ``"points"``), or ``None`` to pick it from the domain.
        solver: the ``jno.solve`` linear solver of the mesh ``H^-1`` solve.
        precond: its ``jno.precond`` preconditioner.
        squared: the squared norm (what ``norm ** 2`` gives).
    """

    def __init__(self, target, space, *, bc="dirichlet", scale=1.0, method=None, solver=None, precond=None, squared=False):
        from ..residual_norms import check_options, parse_space

        self.kind, self.s = parse_space(space)
        check_options(self.kind, self.s, bc, scale, method)
        self.target = target
        self.space, self.bc, self.scale, self.method = space, bc, float(scale), method
        self.solver, self.precond = solver, precond
        self.squared = squared
        self.backend = None
        _propagate_weak(self, target)

    def __pow__(self, other):
        if not self.squared and isinstance(other, (int, float)) and other == 2:
            return Norm(
                self.target,
                self.space,
                bc=self.bc,
                scale=self.scale,
                method=self.method,
                solver=self.solver,
                precond=self.precond,
                squared=True,
            )
        return super().__pow__(other)

    def __repr__(self):
        return f"Norm({self.target}, {self.space!r}{', squared' if self.squared else ''})"


class IntegralTime(Placeholder):
    """Trapezoidal time integral of an expression over the current time window.

    Created by :meth:`Placeholder.integrate` when passed a temporal Variable. At evaluation time the
    handler reads ``context["__time_window__"]`` (shape ``(W, 1)``), evaluates ``target`` at each of
    the W times with the current spatial context, applies trapezoidal weights and sums.

    Chain with a spatial :class:`Integral` for space-time integrals::

        u.integrate().integrate(t)   # ∫∫ u dΩ dt

    Args:
        target: the integrand.
        time_var: the temporal Variable integrated over.
    """

    def __init__(self, target: "Placeholder", time_var: "Variable"):
        self.target = target
        self.time_var = time_var
        _propagate_weak(self, target)

    def __repr__(self):
        return f"IntegralTime({self.target})"


class TemporalDerivative(Placeholder):
    """First-order time derivative via cross-step finite differences.

    Created by :class:`FieldView` when a temporally-tagged Variable is bound via
    ``.field.bind(t=t_var)``. Higher-order temporal derivatives are expressed by chaining
    (``.tt`` → ``TemporalDerivative(TemporalDerivative(u, t), t)``).

    At evaluation time the handler reads:

    * ``ctx["__temporal_fd_cache__"][id(target)]`` — the pre-computed window ``u_window`` of shape
      ``(W, ...)`` injected by the compiler before the per-step vmap;
    * ``ctx["__step_index__"]`` — the current step index within the window;
    * ``ctx["__time_window__"]`` — the ``(W, 1)`` array of time values.

    Applies a clamped central difference at interior steps and one-sided differences at window edges.
    Requires ``min_consecutive >= 2`` in :meth:`Crux.solve` (>= 3 recommended for proper central
    differences).

    Args:
        target: the expression to differentiate in time.
        time_var: the temporal Variable.
    """

    def __init__(self, target: "Placeholder", time_var: "Variable"):
        self.target = target
        self.time_var = time_var
        _propagate_weak(self, target)

    def __repr__(self):
        return f"TemporalDerivative({self.target})"


class NetworkGradient(Placeholder):
    """Per-point Jacobian of an expression w.r.t. a model's trainable parameters.

    Created by ``expr.grad(model)``. Evaluated by :class:`TraceEvaluator` using ``jax.jacrev`` over
    ``eqx.partition``-ed parameters.

    **Post-training analysis** (via ``crux.eval``)::

        J = crux.eval([u.grad(net)])   # (B, N, P) — access J[0] for (N, P)

    **Training loss** (second-order AD, expensive)::

        loss = (u.grad(net) ** 2).mean()   # differentiates through jacrev

    **Training loss, stop-gradient variant** (first-order, cheaper)::

        loss = (jax.lax.stop_gradient(u.grad(net)) ** 2).mean()

    Output shape inside ``crux.eval``: ``(B, N, P)`` for scalar-output expressions; ``(B, N, D, P)``
    for D-dimensional output. N = spatial points, P = number of selected trainable parameters.

    Args:
        target: the expression to differentiate.
        model_node: the model whose parameters are differentiated.
        selector: ``None`` for all trainable array leaves (flattened), or an ``eqx.tree_at``-style
            selector (set via ``model.mask(...)``) choosing a subset.
    """

    def __init__(self, target: Placeholder, model_node: "Model", selector=None):
        self.target = target
        self.model_node = model_node
        self.selector = selector  # None → all params; callable → eqx.tree_at selector

    def __repr__(self):
        sel = f", selector={self.selector!r}" if self.selector is not None else ""
        return f"NetworkGradient({self.target!r}, model={self.model_node!r}{sel})"


class Noise(Placeholder):
    """Stochastic noise term regenerated every training step.

    Created by :mod:`jno.noise`. Produces an array of shape ``(N, ndim)`` where ``N`` is inferred at
    evaluation time from the number of active spatial points and ``ndim`` (default 1) controls the
    trailing dimension.

    The realisation is derived from the solver's step PRNG key via ``jax.random.fold_in``, so it is
    fully reproducible when the global seed is fixed (via :func:`jno.setup` or ``.jno.toml``).

    With ``like=`` the draw instead takes the shape of another traced expression, resolved at
    evaluation time rather than written down — so it follows ``batchsize``, ``points=`` and time
    windows automatically, where a shape spelled out in the script would silently go stale.

    Args:
        distribution: ``"gaussian"``, ``"uniform"`` or ``"laplace"``.
        like: shape reference (a traced expression); mutually exclusive with ``ndim``.
        shape_explicit: whether the caller asked for a shape (``ndim`` defaults to 1, so ``params``
            alone cannot tell); ``flow(noise=...)`` refuses an explicit shape.
        **params: distribution parameters: ``std`` (gaussian/laplace), ``low`` and ``high``
            (uniform), and ``ndim``.
    """

    def __init__(self, distribution: str, like=None, shape_explicit: bool = False, **params):
        self.distribution = distribution
        self.params = params
        self.like = like
        # Whether the caller actually asked for a shape. `ndim` defaults to 1, so params alone
        # cannot tell that apart from silence -- and `flow(noise=...)` must refuse an explicit
        # shape (its own comes from the state) without refusing every plain distribution.
        self.shape_explicit = bool(shape_explicit)
        self._noise_id = _next_op_id()

    @property
    def args(self):
        """The shape reference, for the tree walkers — it may carry Variables whose tags must be
        collected even when the reference appears nowhere else in the term list."""
        return [self.like] if self.like is not None else []

    def __repr__(self):
        params_str = ", ".join(f"{k}={v}" for k, v in self.params.items())
        if self.like is not None:
            params_str += f", like={self.like}"
        return f"Noise({self.distribution}, {params_str})"


def check_runtime_values(names, values):
    """Refuse a ``fem.solve(name=value, ...)`` call that names an unknown parameter, leaves one out, or gives
    a FIELD parameter (one value per cell, node or dof) a value of the wrong size.

    Every solve that accepts the values (steady linear and nonlinear, transient, load-path march) checks
    them here, so the same call fails the same way whichever path the form takes. ``names`` is the
    operator's ``runtime_parameter_exprs`` mapping (or just the names, which skips the size check). The
    size check matters because the element kernels GATHER from a field value and JAX clamps an
    out-of-range gather: a vector of the wrong length used to solve without a word."""
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise TypeError(f"fem.solve(): unknown runtime parameter(s) {unknown!r}. This problem exposes {sorted(names)!r}.")
    missing = sorted(set(names) - set(values))
    if missing:
        raise ValueError(
            f"fem.solve(): this problem is parametric in {sorted(names)!r} and no value was given "
            f"for {missing!r}. Give every parameter a value to solve here and now, or give none and "
            "let `crux` resolve them (the solve is then a trace node, not an array)."
        )
    for name, expr in names.items() if isinstance(names, dict) else ():
        model = getattr(expr, "model", None)
        kind = getattr(model, "_fem_field", None)
        if not kind or name not in values:
            continue
        want = tuple(model.module.value.shape)
        got = tuple(jnp.shape(values[name]))
        if math.prod(got) != math.prod(want):
            per = {"cell": "cell", "node": "mesh node"}.get(kind, "dof of its space")
            raise ValueError(
                f"fem.solve(): the field parameter {name!r} takes one value per {per}, shape {want} "
                f"({math.prod(want)} values); it was given shape {got}. Pass a value of shape {want}."
            )


class FemSolutionCall(FunctionCall):
    """The node a parametric ``fem.solve()`` returns: the nodal solution, and callable at POINTS.

    ``u(px, py, pz)`` -- coordinate arrays (numbers, arrays or ``jno.np.parameter``s) -- is a node whose
    value is the solution at those points, through the shape functions of the elements holding them
    (``fem_points.PointShape``). It composes like any expression (``u(pa...) - u(pb...)``), ``.eval()``s
    to an array, and differentiates through the solve and in the points. Any other call keeps
    ``FunctionCall``'s meaning.

    Args:
        fn: the solve function (as for :class:`FunctionCall`).
        args: its arguments (the runtime parameters).
        name: display name.
        point_space: the element space used to evaluate the solution at points.
        **kw: further :class:`FunctionCall` options (``reduces_axis``, ``kwargs``).
    """

    def __init__(self, fn, args, name=None, point_space=None, **kw):
        super().__init__(fn, args, name=name, **kw)
        self._point_space = point_space

    def __call__(self, *coords, **named):
        if not coords or named or not all(_is_point_coord(c) for c in coords):
            if len(coords) == 1 and not named:
                return super().__call__(coords[0])
            raise TypeError(
                "jno.fem: call the solution with point coordinate ARRAYS, one per axis -- u(px, py, pz) -- "
                "made of numbers, arrays or jno.np.parameter(...)s."
            )
        if self._point_space is None:
            raise NotImplementedError("jno.fem: this solve cannot be read at points (no point space was built for it).")
        shape_fn, cdofs0 = self._point_space()
        nodes = [c if isinstance(c, Placeholder) else Literal(c) for c in coords]

        def _at(u, *cs):
            cs = [jnp.reshape(jnp.asarray(c), (-1,)) for c in cs]
            n = max(int(c.shape[0]) for c in cs)
            pos = jnp.stack([jnp.broadcast_to(c, (n,)) for c in cs], axis=1)
            cell, N = shape_fn(pos)
            return jnp.sum(N * jnp.reshape(u, (-1,))[cdofs0[cell]], axis=1)

        return FunctionCall(_at, [self, *nodes], name="fem_point_value")


class FemLinearSystem:
    """Container for a steady linear FEM system ``A(args) x = b(args)``; ``fem.operator`` for a linear form.

    Args:
        A: the assembled matrix (BCOO), or a placeholder when ``operator_fn`` is set.
        b: the assembled right-hand side, or a placeholder when ``rhs_fn`` is set.
        operator_fn: ``args -> A(args)`` for a form whose matrix depends on runtime parameters.
        rhs_fn: ``args -> b(args)`` for a right-hand side that depends on runtime parameters.
        runtime_parameter_exprs: the runtime parameters the form declares, by name.
        operator_basis: affine decomposition of the matrix, ``A = A0 + sum_k p_k A_k``, by parameter name.
        rhs_basis: the same for the right-hand side.
        metadata: free-form diagnostics recorded during lowering.
    """

    def __init__(
        self,
        A,
        b,
        *,
        operator_fn=None,
        rhs_fn=None,
        runtime_parameter_exprs=None,
        operator_basis=None,
        rhs_basis=None,
        metadata=None,
    ):
        self.A = A
        self.b = b
        self.operator_fn = operator_fn
        self.rhs_fn = rhs_fn
        self.runtime_parameter_exprs = runtime_parameter_exprs or {}
        self.operator_basis = operator_basis or {}
        self.rhs_basis = rhs_basis or {}
        self.metadata = metadata or {}

    @property
    def is_parametric(self) -> bool:
        """Whether the matrix or the right-hand side depends on runtime parameters."""
        return self.operator_fn is not None or self.rhs_fn is not None

    def evaluate(self, args=None):
        """The system at given parameter values.

        Args:
            args: runtime parameter values by name; ignored for a non-parametric system.

        Returns:
            tuple: ``(A, b)``, the sparse matrix and the right-hand side.
        """
        A = self.A if self.operator_fn is None else self.operator_fn(args)
        b = self.b if self.rhs_fn is None else self.rhs_fn(args)
        return A, b

    def solve(self, solve_fn=None, *, periodic=None, values=None):
        """Differentiable forward solve ``u = solve_fn(A(θ), b(θ))`` as a trace node.

        Returns a :class:`FunctionCall` field. When it is evaluated (e.g. inside
        ``crux.solve``), any runtime parameters ``θ`` are resolved to their current
        values, :meth:`evaluate` forms ``A(θ), b(θ)``, and ``solve_fn`` solves them.
        Gradients flow back to the parameters through ``solve_fn`` — so an inverse
        problem is just ``crux([(fem.solve() - u_obs).mse])`` where ``fem = jno.fem([...])``
        (the domain is inferred from the solve node; see ``docs/inverse-problems.md``).

        ``solve_fn`` is **your** solver: any ``(A, b) -> u`` callable. jNO writes no
        solver code and imposes no library — the default is the differentiable sparse-direct
        ``jno.utils.solver.linear.sparse_lu_solve`` (JAX ``spsolve``, no dependency), which takes
        the assembler's BCOO operator **without densifying** (``O(nnz)``, large-``N`` friendly) and
        is reverse-mode differentiable in both ``A``'s entries and ``b``. Pass your own
        ``(A, b) -> u`` to choose another solver/library — it receives the **BCOO** operator, so a
        dense solver must densify (``jnp.linalg.solve(A.todense(), b)``). Use a differentiable solver
        so ``∂u/∂θ`` exists.

        Note: the FEM solve is global (one ``A``, ``b``, ``u``); enable x64
        (``jax_enable_x64``) and set the parameter dtype to match — the
        assembly is float64. (``spsolve``'s cuSolver-GPU path can be flaky; pass your own
        ``solve_fn`` if you hit it on GPU.)

        ``periodic`` (a periodic-reduction dict) reduces the system *per call*, after ``A(θ), b(θ)`` are
        re-formed: ``u = P · solve_fn(PᵀA(θ)P, Pᵀb(θ))``, and re-imposes the prescribed rows the
        congruence destroys (:func:`impose_reduced_dirichlet`). The reduction must run here (not statically on
        ``self.A``) because ``operator_fn``/``rhs_fn`` re-evaluate the operator on every ``θ`` -- a static
        reduction would be silently re-overwritten. The reduction stays sparse (BCOO triplet-remap), so
        ``∂u/∂θ`` still flows through ``solve_fn`` on the reduced operator.
        """
        if solve_fn is None:
            from ..utils.solver.linear import sparse_lu_solve

            solve_fn = sparse_lu_solve  # sparse-direct on the BCOO operator; never densifies

        names = list(self.runtime_parameter_exprs)
        params = [self.runtime_parameter_exprs[n] for n in names]

        def _solve(*values):
            A, b = self.evaluate(dict(zip(names, values)))
            b = jnp.asarray(b).reshape(-1)
            if periodic is not None:
                from ..utils.solver.fem_utils import (
                    impose_reduced_dirichlet,
                    prolong_periodic,
                    reduce_matrix_periodic,
                    reduce_vector_periodic,
                )

                A = reduce_matrix_periodic(periodic, A)  # PᵀA(θ)P (stays BCOO when A is BCOO)
                b = reduce_vector_periodic(periodic, b)  # Pᵀb(θ)
                A = A if hasattr(A, "todense") else jnp.asarray(A)
                # `Pᵀ` sums an eliminated DOF's equation into the rows it ties to, destroying the unit
                # row of a prescribed DOF that is a tie target. Re-imposed per θ, because the operator
                # is re-formed per θ -- doing it once on `self.A` would be overwritten by the next call.
                A, b = impose_reduced_dirichlet(periodic, A, b)
                return prolong_periodic(periodic, solve_fn(A, b))
            # keep a BCOO ``A`` sparse for the sparse solver (only coerce a plain dense operator)
            A = A if hasattr(A, "todense") else jnp.asarray(A)
            return solve_fn(A, b)

        if values is None:
            node = FemSolutionCall(_solve, params, name="fem_solve", point_space=getattr(self, "_point_space", None))
            node._per_evaluation = True  # depends on the parameters only: evaluated once per evaluation
            if periodic is None:  # a shared factorisation needs the operator as assembled (trace_evaluator)
                node._solve_fls, node._solve_recombine, node._solve_fn = self, None, solve_fn
            return node
        # ``fem.solve(k=2.0)``: the caller named the parameters, so solve at them now and return the array,
        # as the nonlinear operator does. (The values used to be dropped here, and the node then solved at
        # the parameters' STORED values -- a silently wrong answer.)
        check_runtime_values(self.runtime_parameter_exprs, values)
        return _solve(*(jnp.asarray(values[n]) for n in names))

    def __iter__(self):
        if self.is_parametric:
            raise TypeError(
                "This FEM system depends on runtime parameters. Call system.evaluate(args={...}) before unpacking."
            )
        yield self.A
        yield self.b

    def __add__(self, other):
        if not isinstance(other, FemLinearSystem):
            return NotImplemented
        if self.is_parametric or other.is_parametric:
            raise TypeError(
                "Addition of parameter-aware FemLinearSystem blocks is not "
                "implemented. Combine the weak forms before assembly."
            )
        return FemLinearSystem(self.A + other.A, self.b + other.b)

    def todense(self, args=None):
        """The system at given parameter values, with the matrix as a dense array.

        Args:
            args: runtime parameter values by name; ignored for a non-parametric system.

        Returns:
            tuple: ``(A, b)`` with ``A`` dense. For inspection and small systems only.
        """
        A, b = self.evaluate(args=args)
        A_dense = A.todense() if hasattr(A, "todense") else A
        return A_dense, b

    def __sub__(self, other):
        if not isinstance(other, FemLinearSystem):
            return NotImplemented
        if self.is_parametric or other.is_parametric:
            raise TypeError(
                "Subtraction of parameter-aware FemLinearSystem blocks is not "
                "implemented. Combine the weak forms before assembly."
            )
        return FemLinearSystem(self.A - other.A, self.b - other.b)

    def __repr__(self):
        shape = getattr(self.A, "shape", None)
        return f"FemLinearSystem(shape={shape}, b_shape={getattr(self.b, 'shape', None)}, parametric={self.is_parametric})"


#: Compiled solve programs kept per operator (`FemResidualOperator.solve`); least recently used dropped first.
_EAGER_SOLVE_CACHE_MAX = 8


def _takes_jacobian(solve_fn) -> bool:
    """Whether a composed solver is handed the tangent: an assembled-tangent Newton needs the matrix
    (``wants_jacobian``), the matrix-free one only its diagonal-only pass (``wants_jacobian_diag``)."""
    return bool(getattr(solve_fn, "wants_jacobian", False) or getattr(solve_fn, "wants_jacobian_diag", False))


class FemResidualOperator:
    """Container for a steady nonlinear FEM residual ``R(u, args) = 0``; ``fem.operator`` for a nonlinear form.

    Args:
        residual_fn: ``(u, args) -> R(u, args)``.
        jacobian_fn: ``(u, args) -> dR/du`` as a sparse matrix; ``None`` when unavailable.
        size: number of DOFs.
        runtime_parameter_exprs: the runtime parameters the form declares, by name.
        residual_basis: affine decomposition of the residual in the parameters, by name.
        metadata: free-form diagnostics recorded during lowering.
    """

    def __init__(
        self,
        residual_fn,
        jacobian_fn=None,
        size=None,
        *,
        runtime_parameter_exprs=None,
        residual_basis=None,
        metadata=None,
    ):
        self.residual = residual_fn
        self.jacobian = jacobian_fn
        # ``(u, args) -> diag J(u)`` without the matrix, when the assembler provides it (see `_jacobian_handle`)
        self.jacobian_diag = None
        # ``(u, args) -> SemData`` and ``() -> SemData`` at a concrete reference state: the spectral-element
        # preconditioners' data of the tangent (``jno.fem(matrix_free=True)``, sem_precond.py); ``None`` elsewhere
        self.jacobian_sem = None
        self.jacobian_sem_ref = None
        self.size = size
        self.runtime_parameter_exprs = runtime_parameter_exprs or {}
        self.residual_basis = residual_basis or {}
        self.metadata = metadata or {}
        # Step-history buffer layout {history_key: {name, depth, value_shape, shape}} for a load-step
        # solve (``v.i(k)`` in the form); empty unless the assembler found HistoryRef nodes. The driver
        # reads it to allocate the zeroed per-QP buffers and thread them on ``args["__history__"]``.
        self.history_specs: dict = {}

    @property
    def is_parametric(self) -> bool:
        """Whether the residual depends on runtime parameters."""
        return bool(self.runtime_parameter_exprs)

    def __call__(self, u, args=None):
        return self.residual(u, args)

    def linearize(self, u, args=None):
        """The Newton system at a state: the Jacobian and the negated residual.

        Args:
            u: the DOF vector to linearise at.
            args: runtime parameter values by name.

        Returns:
            tuple: ``(J(u), -R(u))``, so a Newton step solves ``J du = -R``.

        Raises:
            ValueError: if no Jacobian function is available.
        """
        if self.jacobian is None:
            raise ValueError("No jacobian function available.")

        return (
            self.jacobian(u, args),
            -self.residual(u, args),
        )

    def _jacobian_handle(self, args):
        """``u -> J(u)`` at these ``args``, carrying ``.diag`` (``u -> diag J(u)``) when the assembler has a
        diagonal-only pass: the matrix-free Newton preconditions with it (``newton_krylov(jacobian_diag=)``)."""

        def jac(u):
            return self.jacobian(u, args)

        if self.jacobian_diag is not None:
            jac.diag = lambda u: self.jacobian_diag(u, args)
        # ``jno.fem(matrix_free=True)``: a default Newton reads this and runs on JVPs and ``diag``, never ``jac(u)``
        jac.matrix_free = bool(getattr(self, "matrix_free", False))
        if getattr(self, "jacobian_sem", None) is not None:
            jac.sem = lambda u: self.jacobian_sem(u, args)
        return jac

    def solve(self, solve_fn=None, *, u0=None, values=None):
        """Differentiable nonlinear forward solve of ``R(u, θ) = 0`` as a trace node.

        ``values`` supplies the runtime parameters ``θ`` directly -- ``fem.solve(cap=3.5)`` -- and the
        solve is then performed **eagerly** and returns the array, instead of returning a node for
        ``crux`` to evaluate later. That is the difference between marching a parameter and rebuilding
        the problem for each value of it: the operator is assembled once and the number is an argument.
        Everything else is unchanged, including the assembled tangent handed to a sparse-direct Newton,
        so a reduced (slip/periodic) system keeps its ``PᵀJP``.

        Returns a :class:`FunctionCall` field. When evaluated (e.g. inside
        ``crux.solve``), runtime parameters ``θ`` are resolved to their current
        values, ``residual_fn(u) = R(u, θ)`` is built, and ``solve_fn`` solves it.
        Gradients reach the parameters when ``solve_fn`` is implicit-diff aware, so
        an inverse problem is ``crux([(fem.solve() - u_obs).mse], domain=...)`` where
        ``fem = jno.fem([...])``.

        ``solve_fn`` is **your** solver: any ``(residual_fn, u0) -> u`` callable. The
        default is Newton on this operator's ASSEMBLED tangent (:attr:`jacobian`) with a
        Jacobi-BiCGStab inner solve, or a matrix-free Newton-Krylov (``J @ v`` a JVP of the
        residual) when there is no assembled tangent -- no external solver dependency either
        way; implicit differentiation via ``jax.lax.custom_root`` keeps ``∂u/∂θ`` exact without
        unrolling Newton. Pass your own to choose another solver/library (e.g. your own Newton).

        ``u0`` is the initial guess (default: zeros of the operator size; enable
        x64 — the residual is float64).
        """
        default_start = u0 is None
        if u0 is None:
            if self.size is None:
                raise ValueError("FemResidualOperator.solve: pass u0= (operator size is unknown).")
            u0 = jnp.zeros((int(self.size),), dtype=jnp.result_type(float))

        if solve_fn is None:

            def solve_fn(residual_fn, y0, *, jacobian=None):
                # Default: Newton on the ASSEMBLED tangent (this operator's ``jacobian``) when there is
                # one, else matrix-free Newton-Krylov. Implicit-diff via custom_root either way.
                from ..utils.solver.newton_krylov import newton_default

                return newton_default(residual_fn, y0, jacobian=jacobian)

            solve_fn.wants_jacobian = True

            # The default solver is one fixed function, so it gets one fixed identity -- built fresh
            # per call, it would otherwise defeat the compiled-solve cache below on every call.
            solve_fn.cache_key = ("default_jfnk",)

        names = list(self.runtime_parameter_exprs)
        params = [self.runtime_parameter_exprs[n] for n in names]

        # A solver that flags ``wants_args`` also receives the runtime parameter values: the reduced-space
        # wrapper needs them when a slip surface moves with runtime coordinates (its P is rebuilt per solve).
        _xa = (lambda a: {"args": a}) if getattr(solve_fn, "wants_args", False) else (lambda a: {})  # noqa: E731

        def _drive(driver, u_start, args):
            # A sparse-direct Newton (``jno.solve.newton(direct=True)``) flags ``wants_jacobian`` and
            # factorizes the ASSEMBLED tangent each step; hand it ``self.jacobian`` (the per-element
            # assembled BCOO, with Dirichlet rows already set). Every other driver stays matrix-free.
            def call(res, x0, jac):
                if _takes_jacobian(driver) and jac is not None:
                    return driver(res, x0, jacobian=jac, **_xa(args))
                return driver(res, x0, **_xa(args))

            # From the default start (zeros) on a problem with non-zero prescribed values, first take the
            # linearised step that carries the boundary increment into the interior (`dirichlet_lift_start`);
            # otherwise Newton would begin at the projected start, which a large prescribed displacement
            # can turn inside out. Decided statically -- a caller's own `x0` is left alone -- and called
            # plainly, so a driver that works on the host runs it as it runs any solve. Only an initial
            # guess: no gradient flows through it.
            lift = getattr(self, "lift_start", None) if default_start else None
            if lift is not None:
                res_l, jac_l, _gap = lift(u_start, args)
                u_start = jax.lax.stop_gradient(call(res_l, u_start, jac_l))
            jac = self._jacobian_handle(args) if self.jacobian is not None else None
            from ..utils.solver.solver_api import tangent_args

            with tangent_args(args):
                return call(lambda u: self.residual(u, args), u_start, jac)

        def _solve(*values):
            return _drive(solve_fn, u0, dict(zip(names, values)))

        if values is None:
            node = FunctionCall(_solve, params, name="fem_solve")
            node._per_evaluation = True  # depends on the parameters only: evaluated once per evaluation
            return node
        # Eager: the caller named the parameters, so there is nothing left for `crux` to resolve.
        check_runtime_values(self.runtime_parameter_exprs, values)
        # JITTED and cached, with the values and the initial guess as TRACED arguments. Without the
        # jit, every call re-stages the solver -- `lax.while_loop` / `custom_root` / `linearize` trace
        # their bodies on each Python call -- so an 8-value sweep cost 48 tracings and the whole point,
        # not rebuilding the problem to change a number, was half lost: MEASURED 6.20 s rebuilding per
        # value, 4.58 s eager here, 0.85 s jitted (6 tracings, and a sparse-direct Newton keeps working
        # under it). jit keys on shape and dtype rather than value, so one executable serves the sweep.
        vals_t = tuple(jnp.asarray(values[n]) for n in names)
        u0_t = jnp.asarray(u0)
        # By the solver's VALUE identity where it has one: `fem.solve` builds a fresh composed solver
        # per call, so `id()` alone never matched and every call re-compiled.
        _sk = getattr(solve_fn, "cache_key", None) or id(solve_fn)
        from ..utils import beacon as _beacon
        from ..utils.solver.newton_krylov import _FORCING
        from ..utils.solver.sharding import element_token

        # ... and by the element sharding the residual is traced under: a program compiled across N devices
        # must not answer a later `shard=False` call (nor the reverse); and by whether Newton steps are
        # inexact (`_FORCING`, read when the driver is traced), for the same reason.
        key = (
            _sk, u0_t.shape, u0_t.dtype, tuple((v.shape, v.dtype) for v in vals_t), element_token(), bool(_FORCING[0]), _beacon.settings()
        )  # fmt: skip
        # A built preconditioner's arrays are ARGUMENTS of the program, not constants baked into it: a spec
        # rebuilt between solves (same shapes) reuses the program with its new arrays (`precond_state`).
        from ..utils.solver.solver_api import bound_state, precond_state

        states = precond_state(getattr(solve_fn, "precond", None))[1]
        cache = self.__dict__.setdefault("_eager_solve_cache", {})
        fn = cache.get(key)
        if fn is None:
            first = solve_fn  # the program holds THIS solver's spec objects; a later call binds its own arrays

            def _run(u0_arg, pstates, *value_args):
                with bound_state(precond_state(getattr(first, "precond", None))[0], pstates):
                    return _drive(first, u0_arg, dict(zip(names, value_args)))

            if names:
                fn = cache[key] = jax.jit(_run)
            else:
                # Nothing parametric: this is the plain `fem.solve()` of a nonlinear problem, which used to
                # run eagerly and so kept the drivers' convergence check (it raises on a solve that left on
                # its step cap). Compiled, the check travels out of the program as outputs and is made here.
                from ..utils.solver.newton_krylov import compiled_with_verdicts

                fn = cache[key] = compiled_with_verdicts(_run)
            # Bounded: each entry holds an executable. A configuration not used for a while is dropped
            # (and recompiled if it comes back) rather than kept until the device runs out of memory.
            while len(cache) > _EAGER_SOLVE_CACHE_MAX:
                cache.pop(next(iter(cache)))
        else:
            cache[key] = cache.pop(key)  # most recently used last
        if names:
            return fn(u0_t, states, *vals_t)
        from ..utils.solver.newton_krylov import judge_verdicts

        u, verdicts = fn(u0_t, states)
        if not isinstance(u, jax.core.Tracer):  # a caller tracing the solve (grad/vmap) gets the cap only
            judge_verdicts(verdicts)
        return u

    def __repr__(self):
        return (
            "FemResidualOperator("
            f"size={self.size}, "
            f"has_jacobian={self.jacobian is not None}, "
            f"parametric={self.is_parametric}"
            ")"
        )


class ModelWeights(Placeholder):
    """Evaluates to a :class:`Model`'s *current* equinox module (the live weight pytree).

    A neural **coefficient** in an assembled FEM system (``jno.nn.wrap(net)`` called inside a weak
    form, e.g. ``net(x, y) * u.dx * v.dx``) must reach the assembly kernel as its *weights*, not as
    a call result: the kernel re-evaluates the network at the quadrature points itself, so the
    solver needs the module pytree in its runtime ``args``. ``FemLinearSystem.solve`` (and the
    nonlinear/transient counterparts) put a ``ModelWeights`` node in the ``fem_solve``
    FunctionCall's params where a scalar parameter would put its zero-arg ``ModelCall``; the trace
    evaluator resolves it to ``params[layer_id]`` — the trainable module crux recombines each step
    — so gradients flow from the solve back into the network's weights.

    Args:
        model: the model whose current weights the node evaluates to.
    """

    def __init__(self, model: Model):
        self.model = model
        # ``target`` lets generic model-discovery walks (e.g. core's active-model scan, which
        # falls back to ``.target``) reach the underlying Model without a dedicated branch.
        self.target = model
        self.op_id = _next_op_id()

    def __repr__(self):
        return f"ModelWeights({self.model})"


class StateField(Placeholder):
    """Internal marker for the primary weak-form unknown.

    This wraps the original NN-valued expression so the same weak graph can be
    lowered either to VPINN (bind back to expr) or FEM (replace by TrialFunction).

    Args:
        expr: the network-valued expression that stands for the unknown.
        state_id: index of the unknown when there are several.
        name: symbol name used in printing.
        value_shape: shape of the unknown's value at one point.
    """

    def __init__(
        self,
        expr: Placeholder,
        *,
        state_id: int = 0,
        name: str = "u",
        value_shape: tuple = (),
    ):
        self.expr = expr
        self.state_id = int(state_id)
        self.name = name
        self.value_shape = tuple(value_shape)

    def __repr__(self):
        return f"StateField(name={self.name!r}, id={self.state_id}, shape={self.value_shape})"


class GaugePin:
    """Marker that gauge-fixes a field's constant null space (created by ``trial.pin()``).

    An incompressible pressure -- or any pure-Neumann scalar -- is determined only up to an
    additive constant, so its discrete operator has a one-dimensional (constant) null space and
    the saddle system is singular. ``p.pin(value)`` removes it by fixing a single, *arbitrary*
    degree of freedom to ``value``: this is **gauge-fixing**, not a boundary condition. ``jno.fem``
    lowers each pin to a single-node Dirichlet ``p(node) - value`` at a deterministic vertex -- the
    same essential path the explicit ``p(xpn, ypn) - value`` form takes -- so assembly is unchanged.
    The vertex is the one nearest the mesh min-corner; with periodic ties ``u(A) - u(B)`` in the
    problem, the one nearest the min-corner that lies on **no** tied face (the min-corner of a
    periodic box is exactly the node the ties eliminate). The location is intentionally not
    user-specified; any single DOF removes the null space.

    ``mean=True`` picks a *different gauge*: the field is normalised after the solve so that
    ``int p dx == 0``. The node pin still runs (it is what makes the system non-singular); only the
    constant it leaves behind is replaced. This matters because a point pin forces one vertex's
    discrete value to a continuous value it has no reason to equal, and the resulting constant does
    not shrink with the mesh -- in 3-D that is enough to stop the pressure converging at all, while
    the field itself is correct up to that constant (Bochev & Lehoucq, *SIAM Review* 47(1), 2005).
    """

    __slots__ = ("field", "value", "mean")

    def __init__(self, field, value=0.0, mean=False):
        self.field = field
        self.value = value
        self.mean = bool(mean)

    def __repr__(self):
        extra = ", mean=True" if self.mean else ""
        return f"GaugePin(field={getattr(self.field, 'name', '?')!r}, value={self.value!r}{extra})"


def _is_point_coord(c) -> bool:
    """A coordinate that names a POINT rather than a region: a number, an array, a runtime parameter
    (``jno.np.parameter``), or arithmetic of those. A region ``Variable`` -- or anything built on one,
    like ``x + 1`` -- is not: calling a field with it binds the field to that region, as it always has."""
    if isinstance(c, Variable):
        return False
    if isinstance(c, (int, float, np.ndarray, np.number)) or isinstance(c, jax.Array):
        return True
    if isinstance(c, (Literal, Constant)):
        return True
    if isinstance(c, ModelCall):
        return len(c.args) == 0 and bool(getattr(c.model, "_is_parameter", False))
    if isinstance(c, BinaryOp):
        return _is_point_coord(c.left) and _is_point_coord(c.right)
    return False


class PointEval(Placeholder):
    """A field evaluated at POINTS: ``v(px, py, pz)`` with point coordinates (numbers, arrays or
    ``jno.np.parameter``s, one array per axis). On a test function inside ``jno.fem([...])`` it is a
    point load, ``sum_i c_i v(p_i)``; on a solution node it is the solution's value there. Both go
    through the shape functions of the element that contains each point (``fem_points.PointShape``).

    Args:
        field: the field (test function or solution) evaluated.
        coords: one coordinate array per axis (numbers, arrays or ``jno.np.parameter`` nodes).
    """

    def __init__(self, field, coords):
        self.of = field  # the field evaluated (`field` is taken: a Placeholder property)
        self.coords = tuple(coords)

    def __repr__(self):
        return f"{self.of!r}@points"


def _point_call(field, coords, named):
    """``PointEval`` when every spatial coordinate names a point; None for today's region binding."""
    if named or not coords or not all(_is_point_coord(c) for c in coords):
        return None
    return PointEval(field, coords)


class TrialFunction(_FieldComponentIndex, Placeholder):
    """Generic variational unknown symbol: the trial function of ``jno.fem``.

    Usually created by ``d.unknown(...)`` (or ``d.fem_symbols(...)``). Its meaning depends on the
    assembly target: the FE trial function of a linear system, the FE unknown of a nonlinear
    residual, or (in a VPINN) the network that replaces it.

    Args:
        name: symbol name used in printing, ``jno.info`` and error messages (default ``"u"``).
        value_shape: shape of the field value at one point: ``()`` scalar, ``(2,)`` / ``(3,)`` vector,
            ``(2, 2)`` second-order tensor, and so on.
        order: polynomial degree of the element space (``1`` linear, ``2`` quadratic, ...).
        space: the element family: ``"Lagrange"`` (default), ``"P0"`` (one value per cell),
            ``"N1E"`` / ``"N2E"`` (Nédélec, H(curl)), ``"RT"`` (Raviart–Thomas, H(div)),
            ``"Hermite"``, ``"Argyris"``, ``"Morley"`` (C¹ plates).
        symmetric: for a square matrix ``value_shape``, store only the upper triangle
            (``n(n+1)/2`` values per node); the symbol still behaves as the full matrix.
        constant: ``True`` makes ONE value (scalar, vector or matrix) over the whole domain,
            solved for with the fields; it has no element, so ``order``/``space`` do not apply.
    """

    def __init__(self, name="u", value_shape=(), order=1, space="Lagrange", symmetric=False, constant=False):
        self.name = name
        self.value_shape = tuple(value_shape)
        # A symmetric square matrix field stores its upper triangle only (n(n+1)/2 values per node) and
        # behaves as the full n x n matrix in every expression; see ``fem_utils._symmetric_basis``.
        self.symmetric = _check_symmetric_shape(self.value_shape, symmetric)
        # A constant unknown is ONE value (vector, matrix) over the whole domain, solved with the fields.
        # Private on purpose: the trace's constant-folding helpers read public `constant`/`value` attributes.
        self._is_constant = bool(constant)
        self.order = int(order)  # element polynomial degree for this field (P1=1, P2=2)
        self.space = str(space)  # element family: "Lagrange" (nodal) | "RT" | "N1curl" | "Argyris"
        self.op_id = _next_op_id()
        # Identifies the field this symbol belongs to; a (trial, test) pair from one
        # fem_symbols() call shares a key so the coupled kernel can pair u<->v.
        self.field_key = self.op_id

    @property
    def num_components(self) -> int:
        """Values stored per node: ``n(n+1)/2`` for a symmetric ``n x n`` field, else the product of the shape."""
        if len(self.value_shape) == 0:
            return 1
        if self.__dict__.get("symmetric", False):
            n = int(self.value_shape[0])
            return n * (n + 1) // 2
        n = 1
        for s in self.value_shape:
            n *= int(s)
        return n

    def _field_view(self):
        n = len(self.value_shape)
        if n == 0:
            return self.scalar
        if n == 1:
            return self.vector
        return self.matrix

    def partials(self, **named_vars):
        """Bind named coordinate Variables for attribute-style derivatives.

        ``u.bind(x=xi, y=yi).x`` -> ``du/dx`` (a ``Jacobian`` node identical to
        ``u.d(xi)``); ``.xx`` / ``.xy`` give higher partials. Mirrors the PINN
        field idiom ``net(x).scalar.bind(x=x)``.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=xi, y=yi`` (``t=ti`` for time). The names
                become the attribute and ``.d`` spellings.

        Returns:
            The bound field view.
        """
        return self._field_view().partials(**named_vars)

    bind = partials

    def gap(self, secondary: str, main, *, domain):
        """Signed **contact gap** between two tagged boundary faces, as a symbol usable in a weak form.

        ``g = g0 - n . (u_secondary - u_main . Phi)`` at the secondary face's quadrature points: ``g0`` is the
        initial along-normal separation, the second term how the two bodies have since moved relative
        to each other. Positive is open, negative is penetrating -- the sign the augmented-Lagrangian
        pressure ``max(0, lam + c*(-g))`` expects::

            g = u.gap("sheet", "die", domain=d)
            n = d.variable("sheet", normals=True, split=True)
            p = jno.np.maximum(0.0, lam.i(-1) + c * (-g))      # AL pressure -- a formula
            fem = jno.fem([..., p * jno.np.inner(n, phi.bind(...), n_contract=1), lam.evolves(p)])

        The traction is an ordinary weak boundary term, so nothing is passed to ``fem.solve()``. The
        gap is **non-local** -- it reads DOFs on the main body's cells, not the secondary face's parent
        cell -- so assembly emits a second Jacobian block whose columns are those main DOFs, which is
        what keeps the tangent consistent.

        Write the traction **once**, on the secondary face. The equal-and-opposite traction on the main
        body is the same integrand tested against the main's projected trace, and the pairing supplies
        it -- so Newton's third law holds without restating it, and two bonded bodies converge to the
        single-body answer as ``c`` stiffens. ``n`` is the secondary's *outward* normal, which points at the
        main; ``g > 0`` is open, ``g < 0`` penetrating, and the traction sign is ``+p * inner(n, phi)``
        (with ``dg/du_s = -n``, that is the one that makes the tangent contribution positive-definite).

        Like ``domain.cell_size`` this is a placeholder symbol: the real per-quadrature-point value is
        packed during assembly and overrides the context entry everywhere it is used.

        ``main`` may also be a **list of candidate surfaces**, and each secondary quadrature point then
        pairs with the nearest facet across all of them -- which is what a body that may strike any of
        several others needs. Listing the secondary itself is **self-contact** (``u.gap("strip",
        ["strip"])``): a facet is then barred from pairing with itself or its immediate neighbours, so a
        folding surface can close on itself without every facet trivially contacting its own ring. A
        list requires ``fem.solve(contact=...)`` and is refused without it -- a frozen pairing can only
        ever be built against one configuration, and silently choosing a candidate is the failure this
        whole mechanism exists to remove.

        **Scope:** by default small sliding -- the pairing is frozen at build time, so a configuration
        that slides far must be rebuilt; ``fem.solve(contact=jno.solve.contact())`` is what lifts that,
        re-running the search from ``x + u`` until it settles. Differentiable in the DOF values but
        **not** in the mesh coordinates, since the projection weights are host-computed; and
        non-differentiable at contact onset -- ``max(0, .)`` gives a subgradient, which is what a
        semismooth Newton wants but an optimizer differentiating through contact will see as a kink.
        """
        # ``domain`` is required and keyword-only ON PURPOSE. A fem symbol carries no domain, and
        # ``Placeholder`` synthesises attribute access into trace nodes -- so a ``getattr(self,
        # "_domain", None)`` fallback silently returns a *node* rather than None and builds a Variable
        # bound to nonsense. Better to make the caller say which domain than to guess wrongly.
        dom = domain
        if not hasattr(dom, "context") or not hasattr(dom, "_boundary_regions"):
            raise TypeError(f"u.gap: `domain=` must be a jno domain, got {type(dom).__name__}.")
        self._register_contact_pair(secondary, main, dom, who="u.gap")
        key = f"gap_{secondary}"
        if key not in dom.context:  # placeholder so the Variable constructs; assembly packs the real g
            import numpy as _np

            dom.context[key] = _np.zeros((1, 1))
        return Variable(tag=key, dim=[0, 1], domain=dom, axis="spatial")

    def _register_contact_pair(self, secondary, main, dom, *, who):
        """Validate an interface and record the ``(secondary, main)`` pairing assembly reads.

        Shared by :meth:`gap` and :meth:`slide` so both resolve to the SAME entry: the normal gap and
        the tangential slide are two reads of one relative displacement through one mortar projection.
        A second entry would also be ambiguous downstream -- the tangent's block geometry looks the pair
        up by secondary region and takes the first match."""
        breg = getattr(dom, "_boundary_regions", {}) or {}
        # `main` may name ONE surface or a list of candidates; a list containing the secondary itself is
        # how self-contact is asked for (a folding strip, a tooth closing on its neighbour). Each
        # secondary quadrature point then pairs with the nearest facet ACROSS the candidates.
        listed = isinstance(main, (list, tuple))
        mains = tuple(main) if listed else (main,)
        if not mains:
            raise ValueError(f"{who}: `main` is an empty list -- name at least one candidate surface.")
        if len(set(mains)) != len(mains):
            raise ValueError(f"{who}: main={main!r} repeats a surface; each candidate must appear once.")
        for tag in (secondary, *mains):
            if not isinstance(tag, str):
                raise TypeError(f"{who}: surface names must be strings, got {type(tag).__name__} in {main!r}.")
            if tag not in breg:
                raise ValueError(
                    f"{who}: {tag!r} is not a boundary region on this domain. Known: {sorted(breg)}. "
                    "Tag each side of the interface first -- a non-conforming shape.regions names them "
                    "'a|b.a' / 'a|b.b' automatically."
                )
        if secondary in mains and not listed:
            raise ValueError(
                f"{who}: the secondary and main faces must be different regions. For SELF-contact -- one "
                f"surface searching against itself -- pass it as a list, {who}({secondary!r}, "
                f"[{secondary!r}]), which also says you accept the adjacency exclusion and the "
                "re-pairing loop it requires."
            )
        _dim = int(getattr(dom, "dimension", 0) or 0)
        if self.value_shape != (_dim,):
            raise ValueError(
                f"{who}: a contact interface needs a vector field with one component per dimension, but "
                f"this field has value_shape={self.value_shape} on a {_dim}-D domain. Contact is a vector "
                f"concept -- build the field with fem_symbols(value_shape=({_dim},))."
            )
        key = f"gap_{secondary}"
        pairs = dom.__dict__.setdefault("_contact_pairs", {})
        prev = pairs.get(key)
        if prev is not None and prev[:2] != (secondary, main):
            raise ValueError(
                f"{who}: {secondary!r} is already the secondary face of a contact pair against "
                f"{prev[1]!r}; a face carries at most one. Use a distinct secondary tag for the second pair."
            )
        # Stored as given for a single surface (so `pairs[key][:2] == (secondary, main)` still reads
        # naturally) and as a tuple for a list; assembly normalises either to a tuple of candidates.
        pairs[key] = (secondary, mains if listed else main, self.field_key)
        return _dim

    def slide(self, secondary: str, main, *, domain):
        """Tangential **relative displacement** across a contact interface — the sibling of :meth:`gap`.

        ``s = D - (n . D) n``  with  ``D = u_secondary - u_main . Phi``, at the same quadrature points,
        through the same mortar projection ``Phi`` as the gap. Where ``gap`` returns the scalar normal
        component, ``slide`` returns the **vector** that is left in the tangent plane, in global
        coordinates (not an ``(t1, t2)`` local frame — a consistent tangent basis is discontinuous on a
        curved surface, and the global form composes with ``n`` and ``inner`` like the rest of the
        vocabulary).

        Both come from one packed relative displacement, so they cannot disagree about the geometry.

        This is what lets **Coulomb friction be a formula** — the plasticity return map, read on a
        surface, with the accumulated slip as an ordinary surface state::

            n  = d.variable(sec, normals=True)
            g  = u.gap(sec, main, domain=d)
            st = u.slide(sec, main, domain=d)
            sl, _ = d.fem_symbols(value_shape=(3,))            # the slip STATE
            p    = mx(0.0, -c_n * g)                           # normal pressure
            t_tr = c_t * (st - sl.i(-1))                       # elastic trial traction
            dgam = mx(norm(t_tr) - mu_f * p, 0.0) / c_t        # the return map
            fem = jno.fem([...,
                           p * inner(n, phi, 1) + inner(t_tr * (1 - dgam*c_t/norm(t_tr)), phi, 1),
                           sl.evolves(sl.i(-1) + dgam * t_tr / norm(t_tr))])

        Like :meth:`gap` (and ``domain.cell_size``) this is a placeholder symbol whose real
        per-quadrature-point value is packed during assembly; an unpacked one raises rather than reading
        as zero. Same scope as the gap, and the same ``main`` forms: one surface, or a list of candidates
        (which requires ``fem.solve(contact=...)``). By default **small sliding** — the pairing and the
        projection are frozen at build time; ``fem.solve(contact=jno.solve.contact())`` re-runs the
        search from ``x + u`` and is what a configuration that slides far needs.

        Args:
            secondary: the tag of the secondary (slave) boundary face, where the quadrature points live and
                where the traction is written.
            main: the tag of the main (master) face, or a list of candidate tags (each point pairs with the
                nearest facet; listing ``secondary`` itself is self-contact). A list requires
                ``fem.solve(contact=...)``.
            domain: the domain holding both faces.

        Returns:
            The tangential relative displacement, a vector symbol in global coordinates.
        """
        dom = domain
        if not hasattr(dom, "context") or not hasattr(dom, "_boundary_regions"):
            raise TypeError(f"u.slide: `domain=` must be a jno domain, got {type(dom).__name__}.")
        _dim = self._register_contact_pair(secondary, main, dom, who="u.slide")
        key = f"slide_{secondary}"
        if key not in dom.context:  # placeholder so the Variable constructs; assembly packs the real s
            import numpy as _np

            dom.context[key] = _np.zeros((1, _dim))
        return Variable(tag=key, dim=[0, _dim], domain=dom, axis="spatial")

    def test(self) -> "TestFunction":
        """This field's **test function**: same space, value shape, order, symmetry and field.

        ``v = u.test()`` is derived from the unknown, so the pair cannot be mismatched. Repeated calls
        return the same symbol (the one ``fem_symbols`` paired it with, if it came from there)."""
        t = self.__dict__.get("_test")
        if t is None:
            t = TestFunction(
                name=f"v_{self.name}",
                value_shape=self.value_shape,
                order=self.order,
                space=self.space,
                symmetric=self.__dict__.get("symmetric", False),
                constant=self.__dict__.get("_is_constant", False),
            )
            t.field_key = self.field_key
            if "_domain" in self.__dict__:
                t._domain = self._domain
            if self.__dict__.get("_complex_field_member", False):
                t._complex_field_member = True
            self._test = t
        return t

    def initialize(self, value) -> "TrialFunction":
        """The field's starting value: a number, a nodal array (one value per DOF, node-major for a vector
        field), or a formula of the coordinates (``jno.np`` functions, a parameter, a network)::

            T.initialize(1500.0); A.initialize(a0); I.initialize(300.0)
            u.initialize(jno.np.sin(jno.np.pi * x))

        * **Steady problem:** the solve's starting point -- Newton's first iterate, an iterative linear solver's
          warm start. Read when ``fem.solve()`` is called, so it may change between solves of one ``fem``
          (a continuation: ``u.initialize(sol)`` before each). Fields not initialized start at zero.
        * **Time-dependent domain:** the initial state, exactly the term ``u(initial) - value`` (which still
          works; giving both for one field raises). ``jno.fem`` reads it when it is built, so set it first;
          a change after the build raises at ``fem.solve()``. A velocity initial condition of a second-order
          problem stays the term ``u.t(initial) - v0``.

        Read by ``jno.fem`` and ``jno.fdm`` alike. Returns the field, so it chains:
        ``T = d.unknown.scalar("T").initialize(300.0)``."""
        import os as _os

        if isinstance(value, (str, bytes, _os.PathLike)) or (callable(value) and not isinstance(value, Placeholder)):
            raise TypeError(
                f"{self.name}.initialize: a field starts at a number, a nodal array or a formula of the coordinates; "
                f"got {type(value).__name__} (checkpoints and weight initializers are for networks)."
            )
        self.__dict__["_initial"] = value
        self.__dict__["_initial_version"] = self.__dict__.get("_initial_version", 0) + 1
        return self

    def across(self, main: str, *, domain):
        """The trace of this field on the tagged boundary face ``main``, as a symbol usable in a weak
        term integrated on ANOTHER face -- the non-local ingredient of a two-face (thin-layer) condition.

        At every quadrature point of the face the term lives on, the value is this field evaluated at
        the point of ``main`` facing it (its projection onto ``main``), with ``main``'s own adjacent
        cell and basis. So a coupling between the two faces of a thin conductor removed from the mesh
        is written as ordinary terms, once per face -- the exact layered-conductor two-port (Dowell, Proc.
        IEE 113(8), 1966) in admittance form, ``Y = (1/Zc) [[coth γt, -csch γt], [-csch γt, coth γt]]``,
        ``Zc = γ/σ``. Per face ``c11 = jωσ coth(γt)/γ`` and ``c12 = -jωσ csch(γt)/γ``; both stay finite as
        ``ω -> 0`` (``±1/(μt)``), and their sum, the conductance, is a difference of large numbers there --
        relative accuracy ``~ ε (δ/t)²``, i.e. 1e-9 at 1 Hz for a 35 µm copper foil::

            ua = u.across("cu_bot", domain=d)            # on the top face, read the bottom face
            n = d.variable("cu_top", normals=True)
            c11 = 1j*w*sigma*coth(g*t)/g;  c12 = -1j*w*sigma/(g*sinh(g*t))
            fem = jno.fem([..., c11*inner(u.vector.cross(n), v.vector.cross(n))
                                + c12*inner(jno.np.cross(ua, n), v.vector.cross(n)), ...])  # + same on cu_bot

        Like :meth:`gap` it is a placeholder symbol: the per-point value is packed during assembly (it is
        LINEAR in the main face's DOFs, so the operator gains the main-cell columns exactly), and the
        pairing is frozen at build time from the static mesh -- differentiable in the DOF values, not
        in the mesh coordinates. Assembled on the non-nodal path, for every family it carries (N1E /
        N2E / RT of any degree, Lagrange, DG, P0), in 2-D and 3-D.

        **Matched faces.** The two faces should carry matching meshes (e.g. an extruded foil), so each
        point's partner lies exactly on ``main``. On non-matching faces the partner is the closest point
        of ``main``, and a strongly coupling coefficient -- the ``±1/(μt)`` of a thin conductor's
        two-port at low frequency -- then acts like a penalty on that mismatch: correct only to the
        resolution of the coarser face.
        """
        dom = domain
        if not hasattr(dom, "context") or not hasattr(dom, "_boundary_regions"):
            raise TypeError(f"u.across: `domain=` must be a jno domain, got {type(dom).__name__}.")
        breg = getattr(dom, "_boundary_regions", {}) or {}
        if main not in breg:
            raise ValueError(f"u.across: {main!r} is not a boundary region on this domain. Known: {sorted(breg)}.")
        import numpy as _np

        n = int(_np.prod(self.value_shape)) if self.value_shape else 1
        key = f"across_{self.field_key}_{main}"
        dom.__dict__.setdefault("_across_pairs", {})[key] = (self.field_key, main)
        if key not in dom.context:  # placeholder so the Variable constructs; assembly packs the value
            dom.context[key] = _np.zeros((1, n))
        return Variable(tag=key, dim=[0, n], domain=dom, axis="spatial")

    def pin(self, value=0.0, mean=False):
        """Gauge-fix this field's constant null space by pinning one arbitrary DOF to ``value``.

        For an incompressible pressure or a pure-Neumann scalar, whose solution is defined only
        up to an additive constant. Drop the result straight into the ``jno.fem`` constraint
        list -- no ``domain.point_region`` / coordinate plumbing needed::

            fem = jno.fem([momentum, -q * div(u), p.pin(), *wall_bcs])

        ``jno.fem`` pins a deterministic vertex, so the gauge is reproducible: the one nearest the
        mesh min-corner, or -- when the problem has periodic ties ``u(A) - u(B)`` -- the one nearest
        the min-corner that lies on no tied face, so the tie reduction never eliminates it or sums
        another row into it. Pinning works the same under full or partial periodicity, steady or
        transient, single-field or coupled. The location is intentionally not user-specified -- any
        single DOF removes the null space.

        ``mean=True`` swaps the gauge for the **zero-mean** one, ``int p dx == 0``::

            fem = jno.fem([momentum, -q * div(u), p.pin(mean=True), *wall_bcs])

        Reach for it whenever the *level* of the field is read, not just its gradient -- a point
        pin leaves a constant that does not shrink under refinement, which is enough to stop a 3-D
        pressure converging. It is exact, not an approximation: with the velocity fully Dirichlet
        the constant is a genuine null vector, so shifting it changes no other field. An outflow
        (natural) boundary fixes the level on its own and wants no pin at all. See :class:`GaugePin`.
        """
        if mean and value != 0.0:
            raise ValueError(
                f"jno.fem: pin(value={value!r}, mean=True) asks for two different gauges at once -- a "
                "node fixed to a value AND a zero integral. Pick one: pin(value) sets the level at one "
                "vertex, pin(mean=True) sets the integral over the domain."
            )
        if self.num_components != 1:
            raise ValueError(
                "jno.fem: pin() gauge-fixes a *scalar* field's constant null space, but "
                f"{self.name!r} has value_shape {self.value_shape}. Pin a scalar field "
                "(e.g. the pressure); a fully Dirichlet vector field has no null space to fix."
            )
        return GaugePin(self, value, mean)

    def __call__(self, *coords, **named):
        """Evaluate this field symbol on the region carried by ``coords``.

        Positional coordinates bind to ``x`` / ``y`` / ``z`` in order; extra
        keyword bindings (e.g. ``t=...``) pass through. ``u(x, y)`` is sugar for
        ``u.bind(x=x, y=y)`` so the same gesture works as in a PINN (``net(x)``).

        A **temporal** variable passed positionally is dropped, not bound: the region
        already carries the time (``"initial"`` is the t=0 slice; a boundary region spans
        every step), and there is no spatial axis for it to occupy. This is what makes
        ``u(*dom.variable(tag))`` safe — ``dom.variable`` hands back ``(x, y, t)``, and
        without the filter the ``t`` would silently bind to ``z``.
        """
        spatial = [c for c in coords if getattr(c, "axis", "spatial") != "temporal"]
        pe = _point_call(self, spatial, named)
        if pe is not None:  # u(px, py, pz) with point coordinates: the field at those points
            return pe
        binding = {axis: c for axis, c in zip(("x", "y", "z"), spatial)}
        binding.update(named)
        if not binding:
            raise TypeError(f"{type(self).__name__} must be called with coordinate variables, e.g. u(x, y).")
        return self.partials(**binding)

    def dn(self, *coords, **named):
        """Normal derivative ``∂u/∂n`` on the boundary region carried by ``coords``.

        For a 4th-order (plate/biharmonic) field on a C¹ (Argyris) or Morley element, this is the second
        essential boundary trace beside the deflection ``u(region)``: the **rotation**. Use it to write the
        classical plate BCs — clamped ``u(reg)-g, u.dn(reg)-0``; simply-supported ``u(reg)-g`` alone; guided
        ``u.dn(reg)-h`` alone; free (write neither). The physical outward normal is recomputed per boundary
        edge at assembly, so no explicit normal is needed.

        Args:
            *coords: the boundary Variables of the region, as in ``u(xb, yb)``.
            **named: the same coordinates by name (``x=xb, y=yb``).

        Returns:
            NormalDerivative: the trace, to be written as an essential condition ``u.dn(xb, yb) - h``.
        """
        return NormalDerivative(self(*coords, **named))

    def __repr__(self):
        return f"TrialFunction({self.name}, value_shape={self.value_shape})"


class FrozenField(Placeholder):
    """A field whose DOFs are *pinned* to a known nodal vector ``values`` (e.g. a
    precomputed FE solution), produced by ``u.bind(...).freeze(values)``.

    ``values`` holds one entry per DOF of the source's space: per node (times the value_shape) for
    Lagrange, per cell for P0, and for N1E / N2E / RT one per DOF (edge circulations, face fluxes: the basis
    carries the vector). On a non-nodal form a frozen field of ANY of these spaces is a coefficient,
    evaluated with its space's own basis and Piola map (value and gradient), whether or not the space is
    among the solved unknowns.

    It carries the source field's identity (``field_key`` / ``value_shape`` / ``order``
    / ``space``) so the kernel finds the right basis, and interpolates ``values`` at the
    quadrature points -- its value and its gradient ``.x`` / ``.y`` are therefore concrete
    KNOWN data. Because it is **not** a ``TrialFunction``, it is invisible to the
    unknown-detection that routes nonlinear solves: a term like
    ``softplus(net(xi, yi, ui.freeze(u0).x, ui.freeze(u0).y)) * (grad u . grad v)``
    stays LINEAR in the true unknown ``u`` while conditioning the coefficient on the
    known field ``u0`` (a predictor-corrector). No gradient flows into ``values``.

    Beyond assembly, a frozen field carries its mesh ``_domain`` and the ``_coord_tag`` it was bound to,
    so it (and its ``.x`` / ``.y`` gradient) can be **read out standalone via ``.eval()``** — the
    boundary-functional readout the evaluator handles in ``_eval_frozen_field`` (value → nodal values
    mapped to the sample points) and ``_eval_jacobian`` (gradient → FD-over-mesh). This turns a
    functional of a solved field, e.g. the normal-flux ``∇T·n``, into an evaluable traced expression.

    Args:
        source: the field (trial symbol) whose space and identity the frozen field takes.
        values: the known DOF values, one per DOF of the source's space.
        domain: the mesh domain, needed to read the field out standalone with ``.eval()``.
        coord_tag: the point set the field was bound to.
    """

    def __init__(self, source, values, domain=None, coord_tag=None):
        self.name = f"frozen[{getattr(source, 'name', 'u')}]"
        self.value_shape = tuple(getattr(source, "value_shape", ()))
        self.order = int(getattr(source, "order", 1))
        self.space = str(getattr(source, "space", "Lagrange"))
        self.op_id = _next_op_id()
        self.field_key = source.field_key  # share the source field's shape data
        # VALUES FROM THE TRACE: `u.bind(...).freeze(fem.solve())` -- the solution of a form, known to any
        # expression read after the solve (and differentiable through it). A solve of a form with several
        # fields is sliced to this field's block. Read today by `expr.integrate(domain)`.
        _node = (
            values._expr
            if (not isinstance(values, Placeholder) and isinstance(getattr(values, "_expr", None), Placeholder))
            else values
        )
        self.values_node, self.values_block = None, None
        if isinstance(_node, Placeholder):
            self.values_node = _node
            _fem = getattr(_node, "_fem_ref", None)
            _offs = None if _fem is None else getattr(_fem, "offsets", None)
            if _offs is not None and len(_offs) > 2:
                _i = _fem.block_index(source)
                self.values_block = (int(_offs[_i]), int(_offs[_i + 1]))
            self._values = None
            self.frozen_id = _next_op_id()
            self._domain = domain
            self._coord_tag = coord_tag
            return
        _v = jnp.asarray(values)
        # scalar field: a flat global nodal vector (n_nodes,); VECTOR field: (n_nodes, vec) so the assembler
        # gathers each cell's per-node vec-vectors (the kernel interpolates either). value_shape is set above.
        # An H(curl)/H(div) field (N1E, N2E, RT) carries ONE value per DOF (edge circulations, face fluxes):
        # its vector value comes from the basis, not from per-node components, so it stays flat.
        _per_dof = self.space.upper() in ("N1E", "N2E", "RT") or self.num_components == 1
        self._values = _v.reshape(-1) if _per_dof else _v.reshape(-1, self.num_components)
        self.frozen_id = _next_op_id()  # kernel gather-table key
        # Standalone ``.eval()`` support (distinct from the kernel gather-table used during assembly):
        # the mesh domain + the coordinate region this field was bound to, so the evaluator can map the
        # nodal ``values`` — and their FD-over-mesh gradient (``.x`` / ``.y``) — onto the sample points.
        self._domain = domain
        self._coord_tag = coord_tag

    @property
    def num_components(self) -> int:
        """Number of scalar components per point (the product of ``value_shape``)."""
        n = 1
        for s in self.value_shape:
            n *= int(s)
        return n

    @property
    def values(self):
        """The known DOF values. A field frozen to a SOLVE has none until evaluation: it is read by
        ``expr.integrate(domain)`` and, as a runtime input (one-way coupling), by a non-nodal form; the nodal
        Lagrange assembler and a standalone ``.eval()`` cannot take it yet."""
        if self.values_node is not None:
            raise NotImplementedError(
                f"{self.name}: a field frozen to a solve (`freeze(fem.solve())`) has its values only inside the "
                "trace. It is read by `expr.integrate(domain)` and by non-nodal forms (N1E / N2E / RT / DG / P_k "
                "unknowns); the nodal Lagrange assembler and a standalone `.eval()` need a concrete solution "
                "array -- freeze that there."
            )
        return self._values

    @values.setter
    def values(self, v):
        self._values = v

    def _field_view(self):
        n = len(self.value_shape)
        if n == 0:
            return self.scalar
        if n == 1:
            return self.vector
        return self.matrix

    def partials(self, **named_vars):
        """Bind named coordinate Variables, so ``.x`` / ``.d(x)`` give the frozen field's gradient.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y``.

        Returns:
            The bound field view.
        """
        return self._field_view().partials(**named_vars)

    bind = partials

    def __repr__(self):
        if self.values_node is not None:
            return f"FrozenField(source_key={self.field_key}, values=<solve>)"
        return f"FrozenField(source_key={self.field_key}, ndof={self._values.shape[0]})"


class LoadPathField(FrozenField):
    """A frozen field whose nodal values vary **per load step** of a ``domain(tau=...)`` march — produced
    by ``u.bind(...).freeze_path(frames)`` with ``frames`` of shape ``(n_load_steps, n_nodes)``.

    At load step ``k`` it presents ``frames[k]`` at the quadrature points, exactly like a
    :class:`FrozenField` presents a fixed field — it **is** a ``FrozenField`` (so it reuses the same
    node→quadrature interpolation and stays invisible to unknown-detection), but its per-step nodal slice
    is delivered by the load-step driver through ``args["__loadpath__"]`` rather than baked at compile
    time. This is what lets a **precomputed field history** — one nodal field per load step, from a prior
    solve or prescribed data — drive a load path (a one-way coupling: the field history *is* the load).
    Requires a ``tau=`` march (fails loud on a plain domain, where no driver would supply the per-step
    slice). Scalar Lagrange fields only.

    Args:
        source: the field (trial symbol) whose space the history lives in.
        frames: the nodal values per load step, shape ``(n_load_steps, n_nodes)`` (or
            ``(n_load_steps, n_nodes, n_components)`` for a vector field).
        domain: the mesh domain.
        coord_tag: the point set the field was bound to.
    """

    def __init__(self, source, frames, domain=None, coord_tag=None):
        frames = jnp.asarray(frames)
        _nc = 1
        for s in tuple(getattr(source, "value_shape", ())):
            _nc *= int(s)
        # scalar field: (n_load_steps, n_nodes); VECTOR field: (n_load_steps, n_nodes, vec).
        if not (frames.ndim == 2 or (frames.ndim == 3 and _nc > 1 and int(frames.shape[-1]) == _nc)):
            raise ValueError(
                f"freeze_path expects `frames` of shape (n_load_steps, n_nodes) for a scalar field or "
                f"(n_load_steps, n_nodes, vec) for a vector field; got {tuple(frames.shape)}. "
                "Stack one nodal field per load step of the tau= grid."
            )
        # values[0] seeds the FrozenField shape data / identity; the driver overrides it per step.
        super().__init__(source, frames[0], domain=domain, coord_tag=coord_tag)
        self.path_frames = frames  # (n_load_steps, n_nodes[, vec]) — the driver scans this leading axis
        self.n_steps = int(frames.shape[0])
        self.name = f"loadpath[{getattr(source, 'name', 'u')}]"

    def __repr__(self):
        return f"LoadPathField(source_key={self.field_key}, steps={self.n_steps}, nnode={self.values.shape[0]})"


class PrevStateField(FrozenField):
    """The PREVIOUS transient-step nodal values of a field, delivered each backward-Euler step through
    the load-path channel (``args["__loadpath__"]``) by the transient stepper — which already carries the
    prior solution.

    Assembler-synthesized (never user-constructed) when a transient mass term's coefficient depends on the
    unknown, i.e. a **state-dependent mass** ``c(u)·u_t·v``. Such a term is reformulated to
    ``c(u)·(u − u_prev)·v`` with ``u_prev`` this field; the ordinary ``_make_residual`` / ``_make_jacobian``
    then assemble the exact backward-Euler mass action ``M(u)(u−u_prev)`` and its exact ``∂/∂u`` (both the
    ``M`` block and the ``∫c′(u)(u−u_prev)·v`` coefficient-coupling block) — the ``1/dt`` factor is applied
    by the stepper. Because it is a :class:`FrozenField` it stays invisible to unknown-detection, so the
    reformulated term's nonlinearity in the true unknown ``u`` is detected correctly. Scalar or vector
    Lagrange fields (it carries the source field's own key/basis, so a vector velocity ``ρ(φ)·u_vec_t``
    resolves the field's own P1/P2 vector basis — the load-path gather delivers its ``(n_nodes, vec)`` slice).
    """

    def __init__(self, source):
        import jax.numpy as _jnp

        # values are a placeholder: the real per-step nodal slice is delivered on args["__loadpath__"]
        # (this field is registered in the assembler's load-path connectivity, not the compile-time gather).
        # It must still be RESHAPABLE by the parent, which lays a vector field out as (-1, n_components):
        # a flat ``zeros(1)`` cannot become (-1, 2), so a vector nonlinear mass died at construction.
        _nc = 1
        for _s in tuple(getattr(source, "value_shape", ()) or ()):
            _nc *= int(_s)
        super().__init__(source, _jnp.zeros(max(1, _nc)))
        self.name = f"prev[{getattr(source, 'name', 'u')}]"

    def __repr__(self):
        return f"PrevStateField(source_key={self.field_key})"


class MeshVelocityField(FrozenField):
    """The MESH velocity ``w`` -- what ``coord.d(t)`` means inside a weak form on a moving mesh.

    Synthesized by ``jno.fem`` (never user-constructed): each ``xi.d(ti)`` in a test-carrying term becomes
    component ``xi.dim[0]`` of this one vector field. It lives on the mesh vertices -- the assembler borrows
    a P1 Lagrange field's vertex basis for it -- and its per-step values ``(X_{n+1} - X_n)/dt`` arrive on
    ``args["__loadpath__"]`` from the moving-mesh driver, as :class:`PrevStateField`'s do. Being a
    :class:`FrozenField` it reads out its value and its gradient in the kernel and stays invisible to
    unknown-detection; being no Variable, retagging and region detection never touch it.
    """

    def __init__(self, dim):
        import types

        import jax.numpy as _jnp

        dim = int(dim)
        src = types.SimpleNamespace(name="w", value_shape=(dim,), order=1, space="Lagrange", field_key=_next_op_id())
        super().__init__(src, _jnp.zeros((1, dim)))
        self.name = "mesh_velocity"

    def __repr__(self):
        return f"MeshVelocityField(dim={self.value_shape[0]})"


class DerivedField(FrozenField):
    """A nodal field **computed from the current state** by a pure-JAX rule -- the value side of nonlocal
    coupling, as opposed to a nonlocal residual term's (``d.irradiation``). Built by :func:`jno.derived`.

    Where a nonlocal residual term adds ``R(u) += c(u)``, a derived field carries a
    nonlocal *nodal value* ``d = f(u)`` that can be used **anywhere a field can** -- as a coefficient, a
    source, a material property. That is what a beam's optical depth ``tau(u)`` needs: ``exp(-tau)``
    multiplies a source, it is not a load.

    The values are produced inside the residual from ``stop_gradient(u)`` and delivered on the load-path
    channel (``args["__loadpath__"]``), exactly as a :class:`PrevStateField`'s are. Two consequences, and
    they are the whole design:

    * the element Jacobian only ever sees the field as **data**, so the linearization is the *lagged*
      (Picard) one automatically -- no outer driver, the nonlinear solver itself is the fixed-point loop;
    * ``R(u) = 0`` does not depend on gradient markers, so the **converged root is exact** -- lagging
      changes the path, not the answer (the argument :func:`jno.lag` already makes).

    Carries its own ``fn``, the field keys of its ``inputs`` (whose nodal slices ``fn`` receives), the key of
    the field it lives ``on`` (whose space and connectivity it borrows -- a real field of the problem, so
    unlike :class:`LoadPathField` it borrows no foreign P1 basis and any nodal Lagrange order works), its
    ``every`` cadence and any ``params``.

    Args:
        fn: the pure-JAX rule ``f(*input_values, **params) -> nodal values``.
        input_keys: the field keys of the inputs whose nodal slices ``fn`` receives.
        on: the field whose space and connectivity the derived field lives on.
        every: recompute cadence, in nonlinear iterations or steps.
        params: extra keyword arguments for ``fn``.
    """

    def __init__(self, fn, *, input_keys, on, every, params=None):
        import jax.numpy as _jnp

        src = getattr(on, "_expr", on)
        _nc = 1
        for _s in tuple(getattr(src, "value_shape", ()) or ()):
            _nc *= int(_s)
        # a placeholder, reshapeable by the parent: the real nodal values arrive on args["__loadpath__"]
        super().__init__(src, _jnp.zeros(max(1, _nc)))
        self.fn = fn
        self.input_keys = list(input_keys)
        self.on_field_key = src.field_key
        self.every = str(every)
        self.params = list(params or [])
        self.name = f"derived[{getattr(src, 'name', 'u')}]"

    def __repr__(self):
        return f"DerivedField(on={self.on_field_key!r}, every={self.every!r}, inputs={len(self.input_keys)})"


def load_path_fields_in(expr):
    """The distinct :class:`LoadPathField` nodes in ``expr`` (by identity, first-seen order)."""
    return [f for f in frozen_fields_in(expr) if isinstance(f, LoadPathField)]


def derived_fields_in(expr):
    """The distinct :class:`DerivedField` nodes in ``expr`` (by identity, first-seen order)."""
    return [f for f in frozen_fields_in(expr) if isinstance(f, DerivedField)]


# ---------------------------------------------------------------------------
# Trace substitution — rebuild an expression with some nodes swapped out
# ---------------------------------------------------------------------------
def _iter_placeholder_children(node):
    """Yield ``(kind, attr, value)`` for each Placeholder-bearing child of a trace node — the scalar
    child attributes (``target``/``left``/``right``/``expr``/``operation``) and the list attributes
    (``args``/``variables``/``options``). The single traversal shape used by all trace walks here."""
    for attr in ("target", "wrt", "left", "right", "expr", "operation"):
        child = getattr(node, attr, None)
        if isinstance(child, Placeholder):
            yield "scalar", attr, child
    for attr in ("args", "variables", "options"):
        seq = getattr(node, attr, None)
        if isinstance(seq, (list, tuple)):
            yield "list", attr, seq


def substitute(expr, mapping):
    """Return ``expr`` with each node in ``mapping`` replaced by its value, rebuilding all ancestors.

    ``mapping`` maps existing trace nodes (matched **by identity**) to their replacements. Nodes on the
    path to a replacement are shallow-cloned with a fresh ``op_id`` (so eval caches never confuse a clone
    with its original); a node with no replaced descendant is returned unchanged (shared, not copied).
    General over the trace node structure. Example — swap the live state into a *static* velocity
    expression each step of a moving-boundary solve::

        v_now = substitute(v, {frozen_u: refreeze(frozen_u, state)})
    """
    import copy as _copy

    id_map = {id(k): v for k, v in mapping.items()}
    memo: dict = {}

    def visit(node):
        if not isinstance(node, Placeholder):
            return node
        if id(node) in id_map:
            return id_map[id(node)]
        if id(node) in memo:
            return memo[id(node)]
        changed = False
        new_scalar: dict = {}
        new_list: dict = {}
        for kind, attr, val in _iter_placeholder_children(node):
            if kind == "scalar":
                nc = visit(val)
                new_scalar[attr] = nc
                changed = changed or nc is not val
            else:
                nl = [visit(c) if isinstance(c, Placeholder) else c for c in val]
                new_list[attr] = type(val)(nl)
                changed = changed or any(a is not b for a, b in zip(nl, val))
        if not changed:
            memo[id(node)] = node
            return node
        clone = _copy.copy(node)
        for attr, nc in new_scalar.items():
            setattr(clone, attr, nc)
        for attr, nl in new_list.items():
            setattr(clone, attr, nl)
        if hasattr(clone, "op_id"):
            clone.op_id = _next_op_id()
        memo[id(node)] = clone
        return clone

    return visit(expr)


def frozen_fields_in(expr):
    """The distinct :class:`FrozenField` nodes appearing in ``expr`` (by identity), in first-seen order."""
    out, seen = [], set()

    def visit(node):
        if not isinstance(node, Placeholder) or id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, FrozenField):
            out.append(node)
        for kind, _attr, val in _iter_placeholder_children(node):
            for c in val if kind == "list" else (val,):
                visit(c)

    visit(expr)
    return out


def refreeze(frozen, values):
    """A copy of :class:`FrozenField` ``frozen`` pinned to new ``values``, with a **fresh gather-table
    key** so the eval bakes the new values. (Mutating ``.values`` in place does not take effect — the
    key is cached.) Used to swap the live state into a static readout each step."""
    import copy as _copy

    clone = _copy.copy(frozen)
    # The same layout the constructor gives: flat for a scalar field, (n_nodes, vec) for a vector one.
    # Flattening every field turned a vector field into (2n,), and the next assembly then failed on an
    # unrelated reshape of a cell's gathered values.
    _v = jnp.asarray(values)
    _nc = getattr(frozen, "num_components", 1)
    clone.values = _v.reshape(-1) if _nc == 1 else _v.reshape(-1, _nc)
    clone.frozen_id = _next_op_id()  # new gather-table key ⇒ the compiler bakes THESE values
    clone.op_id = _next_op_id()
    return clone


TAU_PREV_TAG = "__tau_prev__"
"""Tag of the temporal variable ``tau.i(-1)`` lowers to: the march delivers the previous step's ``tau`` on
``args["__tau_prev__"]`` and the native assembler packs it into this slot (``fem_native._runtime_vals``).
Deliberately not ``__time...``: the collocation evaluator treats every tag starting with ``__time`` as the
global time."""


def display_name(node, default="state"):
    """A readable name for a trace node in an error message. ``Placeholder.name`` is a METHOD (it names a
    node in a graph), so ``getattr(node, "name")`` on a coordinate or an expression returns a bound method,
    whose repr used to appear in messages; a symbol from ``fem_symbols`` carries a plain string."""
    n = getattr(node, "name", None)
    if isinstance(n, str):
        return n
    if isinstance(node, Variable) and getattr(node, "axis", None) == "temporal":
        return "tau"
    return default


def _previous_time(var, offset):
    """``tau.i(-1)``: the pseudo-time coordinate one march step back, a temporal :class:`Variable` of its own
    (tag :data:`TAU_PREV_TAG`), so every pass that already handles ``tau`` -- the temporal-tag scan, the
    kernel's volume-variable slots, the nonlinearity classifier -- handles it unchanged. One node per
    coordinate (``tau.i(-1) is tau.i(-1)``)."""
    if int(offset) != -1:
        raise ValueError(
            f"tau.i({offset}): on the pseudo-time coordinate only `tau.i(-1)` (the previous step's tau) is "
            "offered, so the step size is `tau - tau.i(-1)`. Two steps back is not kept; write a multistep "
            "formula from the step sizes you need as states with `.evolves`."
        )
    node = var.__dict__.get("_previous_time_node")
    if node is None:
        node = object.__new__(Variable)
        node.__dict__.update({k: v for k, v in var.__dict__.items() if k != "_previous_time_node"})
        node.tag = TAU_PREV_TAG
        node.__dict__["_is_previous_time"] = True
        var.__dict__["_previous_time_node"] = node
    return node


class HistoryRef(Placeholder):
    """A traced variable indexed in STEP time — ``v.i(k)`` for ``k <= 0`` (0 = current step, -1 = the
    previous step, …), produced by :meth:`Placeholder.i`.

    Like a :class:`FrozenField` it is a KNOWN field within a load step — the driver hands in the buffered
    value — so it stays invisible to the nonlinear unknown-detection: a residual that reads ``ep.i(-1)`` is
    still linear in the live unknown ``u``, exactly like a frozen field. Unlike a frozen field its value is
    UPDATED each step, and it lives at the quadrature points (not interpolated from nodes). It carries the
    base variable's identity + shape so the assembler resolves it to the right per-quadrature-point history
    buffer slot; a build keeps ``max|offset|`` past states per base variable (inferred, see
    :func:`history_variables`)."""

    def __init__(self, base, offset):
        base = base._expr if hasattr(base, "_expr") else base  # unwrap a typed view
        off = int(offset)
        if off > 0:
            raise ValueError(
                f".i(k) is a PAST-state index: k must be <= 0 (0 = current step, -1 = previous); got {offset}."
            )
        self.target = base  # every trace walk reaches the base through _iter_placeholder_children
        self.offset = off
        self.name = f"{display_name(base, 'field')}.i({off})"
        self.value_shape = tuple(getattr(base, "value_shape", ()))
        self.order = int(getattr(base, "order", 1))
        self.space = str(getattr(base, "space", "Lagrange"))
        self.field_key = getattr(base, "field_key", None)
        self.op_id = _next_op_id()

    @property
    def base(self):
        """The state field this history read refers to (the ``u`` of ``u.i(-1)``)."""
        return self.target

    @property
    def history_key(self):
        """Buffer identity — shared across offsets of the same base variable, so ``v.i(-1)`` and
        ``v.i(-2)`` index one buffer."""
        return id(self.target)

    def __repr__(self):
        return f"HistoryRef({self.name})"


class StateUpdate(Placeholder):
    """A per-quadrature-point **state update** — ``state.evolves(formula)``, produced by
    :meth:`Placeholder.evolves`. It declares how an internal-state field advances one load step: at the
    current step ``state`` *becomes* ``formula`` (which typically reads the previous state via
    ``state.i(-1)`` and the solved unknown). It is NOT a weak-form residual (no test function) and NOT an
    equation — the FEM front-end routes it to the *evolution* bucket, and the load-step march evaluates
    ``formula`` at the quadrature points after each equilibrium solve to overwrite the history buffer that
    ``state.i(-1)`` reads. Its :attr:`history_key` matches the base variable's :class:`HistoryRef` key, so
    the write lands in the exact buffer the read consumes. Both children (``target`` = the state field,
    ``expr`` = the update formula) are walked, so any ``.i(k)`` *inside* the formula still contributes to
    the inferred keep-depth (see :func:`history_variables`).

    Args:
        base: the state field being advanced.
        formula: the expression the state becomes at the current step.
        region: restrict the update to one region (a tag, a ``shape.regions()`` sub-region or a
            geometry part); ``None`` updates every cell. Outside the region the state is frozen.
    """

    def __init__(self, base, formula, region=None):
        base = base._expr if hasattr(base, "_expr") else base  # unwrap a typed view
        self.target = base  # the state field advanced (reached via _iter_placeholder_children)
        self.expr = formula  # the RHS update expression (also a walked child)
        # Where the update applies; None = every cell. Consumed by the assembler, which masks the
        # readout so cells outside keep the value they already had (see Placeholder.evolves).
        self.region = region
        self.name = f"{getattr(base, 'name', 'state')}.evolves(...)"
        self.value_shape = tuple(getattr(base, "value_shape", ()))
        self.order = int(getattr(base, "order", 1))
        self.space = str(getattr(base, "space", "Lagrange"))
        self.field_key = getattr(base, "field_key", None)
        self.op_id = _next_op_id()

    @property
    def base(self):
        """The state field being advanced."""
        return self.target

    @property
    def formula(self):
        """The expression the state becomes at the current step."""
        return self.expr

    @property
    def history_key(self):
        """Buffer identity — the same ``id(base)`` a :class:`HistoryRef` on this field uses, so the update
        writes the slot the read consumes."""
        return id(self.target)

    def __repr__(self):
        return f"StateUpdate({getattr(self.target, 'name', 'state')})"


class BoundConstraint(Placeholder):
    """A **box constraint** on an unknown — ``u.bounds(lo, hi)``, produced by :meth:`Placeholder.bounds`.

    Not a residual (it carries no test function) and not an equation: it states the feasible set the
    solution must lie in. The FEM front-end pulls it out into its own bucket before the weak-form /
    Dirichlet classification — like :class:`StateUpdate` — and the solve enforces it through the KKT
    conditions of the resulting variational inequality.

    ``lo``/``hi`` are kept raw (a number, a coordinate expression, or a :class:`HistoryRef`); resolving
    them to DOF-space vectors needs the assembled field layout, so it happens at solve time. Either may
    be ``None`` for a one-sided bound. Only ``target`` is walked as a child: ``lo``/``hi`` live in
    DOF space, and walking them would let a ``self.i(-1)`` bound allocate a per-quadrature-point history
    buffer it never reads.

    Args:
        base: the unknown being bounded.
        lo: lower bound (number, coordinate expression or history read), or ``None``.
        hi: upper bound, or ``None``. At least one of ``lo``/``hi`` is required.

    Raises:
        ValueError: if both bounds are ``None``.
    """

    def __init__(self, base, lo=None, hi=None):
        base = base._expr if hasattr(base, "_expr") else base  # unwrap a typed view
        if lo is None and hi is None:
            raise ValueError(
                "jno.fem: `.bounds(lo, hi)` needs at least one side — pass a number or expression for "
                "`lo`, `hi`, or both. `bounds(None, None)` constrains nothing."
            )
        if getattr(base, "field_key", None) is None:
            raise TypeError(
                "jno.fem: `.bounds(...)` applies to a field from `domain.fem_symbols()` (the unknown "
                f"being solved for), not to {type(base).__name__}. A bound on a general expression is a "
                "nonlinear complementarity problem, not a box constraint."
            )

        def _reads_live_unknown(node, seen=None):
            """Does ``node`` reach a trial/test field other than through a ``.i(k)`` history read?"""
            if not isinstance(node, Placeholder):
                return False
            seen = seen if seen is not None else set()
            if id(node) in seen:
                return False
            seen.add(id(node))
            if isinstance(node, HistoryRef):
                return False  # a past value is data, not the live unknown
            if isinstance(node, (TrialFunction, TestFunction)):
                return True
            for _kind, _attr, child in _iter_placeholder_children(node):
                kids = [child] if isinstance(child, Placeholder) else list(child)
                if any(_reads_live_unknown(k, seen) for k in kids):
                    return True
            return False

        for side, val in (("lo", lo), ("hi", hi)):
            if _reads_live_unknown(val):
                raise ValueError(
                    f"jno.fem: the `{side}` of `.bounds(...)` may not depend on the live unknown — that is a "
                    "general complementarity problem, not a box. Use a number, a coordinate expression, or "
                    "`self.i(-1)` (the previous load step)."
                )
        if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and float(lo) > float(hi):
            raise ValueError(f"jno.fem: `.bounds(lo, hi)` has an empty box — lo={float(lo)} is above hi={float(hi)}.")
        self.target = base
        self.lo = lo
        self.hi = hi
        self.name = f"{getattr(base, 'name', 'u')}.bounds({lo}, {hi})"
        self.value_shape = tuple(getattr(base, "value_shape", ()))
        self.order = int(getattr(base, "order", 1))
        self.space = str(getattr(base, "space", "Lagrange"))
        self.field_key = getattr(base, "field_key", None)
        self.op_id = _next_op_id()

    def __repr__(self):
        return f"BoundConstraint({getattr(self.target, 'name', 'u')}, lo={self.lo}, hi={self.hi})"


def bound_constraints(terms):
    """The top-level :class:`BoundConstraint` nodes in ``terms``, as ``{field_key: BoundConstraint}``.

    One box per field (a later declaration wins). The FEM front-end uses this to pull ``u.bounds(...)``
    out of the weak-form / Dirichlet classification and into its own bucket."""
    if isinstance(terms, Placeholder):
        terms = [terms]
    out: dict = {}
    for t in terms:
        node = t._expr if hasattr(t, "_expr") else t
        if isinstance(node, BoundConstraint):
            out[node.field_key] = node
    return out


def history_variables(terms):
    """Scan trace ``terms`` (a term or list of terms) for :class:`HistoryRef` nodes and return
    ``{history_key: (base, depth)}`` — ``depth`` is how many PAST states of that base variable the load-step
    driver must buffer, i.e. the magnitude of the most-negative ``.i(k)`` the form uses. A form that only
    reads ``.i(0)`` needs no buffer (depth 0, omitted). Same trace walk as :func:`frozen_fields_in`."""
    if isinstance(terms, Placeholder):
        terms = [terms]
    found: dict = {}
    seen: set = set()

    def visit(node):
        if not isinstance(node, Placeholder) or id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, HistoryRef) and node.offset < 0:
            key = node.history_key
            base, prev = found.get(key, (node.base, 0))
            found[key] = (base, max(prev, -node.offset))
        for kind, _attr, val in _iter_placeholder_children(node):
            for c in val if kind == "list" else (val,):
                visit(c)

    for t in terms:
        visit(t)
    return found


def mesh_velocity(term):
    """The ``(coordinate, time_variable, jacobian)`` a **geometry term** differentiates, or ``None``.

    A geometry term states how a *mesh coordinate* moves, written like any other equation in the
    ``jno.fem([...])`` list — a residual that is implicitly zero::

        xb, yb, tb = domain.variable("boundary", split=True)
        yb.d(tb) - v_n * ny                 # dy/dt = v_n·n_y  — the boundary follows a front
        xi.d(ti) - 0.3 * (yi - 0.5)         # the interior drifts; a moving-mesh PDE

    It is recognised structurally, by containing ``d(spatial coordinate)/d(temporal variable)``, so nothing
    new has to be spelled: :meth:`Variable.d` and the term list already exist. Nothing here is specific to a
    boundary — ``domain.variable`` resolves an interior region, a boundary, or a ``where=`` predicate the
    same way (see :meth:`Variable._region_vertex_ids`), and the tagging is **per-axis**, so a term on ``xb``
    alone moves only the x column and holds y exactly.

    Returns ``None`` for an ordinary term. A term carrying a :class:`TestFunction` is never a geometry term
    (that is a weak form whose *integrand* happens to mention a coordinate derivative), which keeps this from
    stealing constraints from the weak-form classifier.

    Refused by name rather than integrated as something else: a term that also carries the unknown
    (``u(xb, yb) - yb.d(tb)`` -- taken as mesh motion, its Dirichlet condition vanished), the time
    derivative of a symbol derived FROM the mesh (``nx.d(tb)``, ``cell_size.d(ti)``), and a second time
    derivative (``xi.d(ti).d(ti)`` -- the walk found the inner derivative and dropped the outer one).
    """
    node = term._expr if hasattr(term, "_expr") else term
    if not isinstance(node, Placeholder):
        return None
    seen: set = set()
    found = []
    trial = []
    second = []

    def temporal(jac):
        return [v for v in jac.variables if getattr(v, "axis", None) == "temporal"]

    def visit(n):
        if not isinstance(n, Placeholder) or id(n) in seen:
            return
        seen.add(id(n))
        if isinstance(n, TestFunction):
            found.append(None)  # a weak form -- poison the whole term, it is not a geometry equation
            return
        if isinstance(n, TrialFunction):
            trial.append(n)
        if isinstance(n, Jacobian) and temporal(n):
            inner = n.target
            if len(temporal(n)) > 1 or (
                isinstance(inner, Jacobian) and temporal(inner) and getattr(inner.target, "axis", None) == "spatial"
            ):
                second.append(n)
        if isinstance(n, Jacobian) and getattr(n.target, "axis", None) == "spatial":
            for v in temporal(n):
                found.append((n.target, v, n))
        for kind, _attr, val in _iter_placeholder_children(n):
            for c in val if kind == "list" else (val,):
                visit(c)

    visit(node)
    if not found or any(f is None for f in found):
        return None
    if second:
        raise ValueError(
            "jno.fem: a geometry term takes the second time derivative of a coordinate. The mesh driver "
            "integrates a FIRST-order law x' = v only; a second-order motion needs its velocity as a solved "
            "field that the first-order law reads."
        )
    for coord, _t, _jac in found:
        tg = getattr(coord, "tag", None)
        if isinstance(tg, str) and (tg in ("cell_size", "cell_metric") or tg.startswith(("n_", "gap_", "slide_"))):
            raise ValueError(
                f"jno.fem: a geometry term differentiates {tg!r} in time, but that is not a mesh coordinate "
                "-- it is derived FROM the mesh (an outward normal, the element size, a contact gap) and "
                "follows the coordinates by itself. Move the coordinates: `yb.d(tb) - v`."
            )
    if trial:
        raise ValueError(
            "jno.fem: this term both differentiates a mesh coordinate in time and carries the unknown "
            f"{getattr(trial[0], 'name', 'u')!r}, so it is neither a geometry law nor a field equation the "
            "assembler can read. State the mesh motion as its own term (`yb.d(tb) - v`); a field equation "
            "reading the mesh velocity is not supported yet."
        )
    if len(found) > 1:
        names = ", ".join(str(getattr(f[0], "tag", f[0])) for f in found)
        raise ValueError(
            f"jno.fem: a geometry term may move ONE coordinate, but this one differentiates {len(found)} "
            f"({names}) with respect to time. Write one term per coordinate -- `xb.d(tb) - vx` and "
            f"`yb.d(tb) - vy` -- so each axis states its own velocity."
        )
    return found[0]


def state_updates(terms):
    """The top-level :class:`StateUpdate` nodes in ``terms`` (a term or list of terms), as
    ``{history_key: StateUpdate}`` — one update per internal-state field (a later declaration wins). The
    FEM front-end uses this to pull ``state.evolves(...)`` terms out of the weak-form/Dirichlet
    classification and into the evolution bucket; the formulas are still walked by
    :func:`history_variables` so their ``.i(k)`` reads allocate buffers."""
    if isinstance(terms, Placeholder):
        terms = [terms]
    out: dict = {}
    for t in terms:
        node = t._expr if hasattr(t, "_expr") else t
        if isinstance(node, StateUpdate):
            out[node.history_key] = node
    return out


class TestFunction(_FieldComponentIndex, Placeholder):
    """Generic variational test function: the ``v`` of a weak form, usually from ``u.test()``.

    It is resolved against the active bucket (volume or boundary region) during assembly.

    Args:
        name: symbol name used in printing, ``jno.info`` and error messages (default ``"phi"``).
        value_shape: shape of the field value at one point: ``()`` scalar, ``(2,)`` / ``(3,)`` vector,
            ``(2, 2)`` second-order tensor, and so on.
        order: polynomial degree of the element space (``1`` linear, ``2`` quadratic, ...).
        space: the element family: ``"Lagrange"`` (default), ``"P0"`` (one value per cell),
            ``"N1E"`` / ``"N2E"`` (Nédélec, H(curl)), ``"RT"`` (Raviart–Thomas, H(div)),
            ``"Hermite"``, ``"Argyris"``, ``"Morley"`` (C¹ plates).
        symmetric: for a square matrix ``value_shape``, store only the upper triangle
            (``n(n+1)/2`` values per node); the symbol still behaves as the full matrix.
        constant: ``True`` makes ONE value (scalar, vector or matrix) over the whole domain,
            solved for with the fields; it has no element, so ``order``/``space`` do not apply.
    """

    def __init__(self, name="phi", value_shape=(), order=1, space="Lagrange", symmetric=False, constant=False):
        self.name = name
        self.value_shape = tuple(value_shape)
        # A symmetric square matrix field stores its upper triangle only (n(n+1)/2 values per node) and
        # behaves as the full n x n matrix in every expression; see ``fem_utils._symmetric_basis``.
        self.symmetric = _check_symmetric_shape(self.value_shape, symmetric)
        # A constant unknown is ONE value (vector, matrix) over the whole domain, solved with the fields.
        # Private on purpose: the trace's constant-folding helpers read public `constant`/`value` attributes.
        self._is_constant = bool(constant)
        self.order = int(order)  # element polynomial degree for this field (P1=1, P2=2)
        self.space = str(space)  # element family: "Lagrange" (nodal) | "RT" | "N1curl" | "Argyris"
        self.op_id = _next_op_id()
        # Shared with the paired trial (set by variational_symbols) to identify the field.
        self.field_key = self.op_id

    @property
    def num_components(self) -> int:
        """Values stored per node: ``n(n+1)/2`` for a symmetric ``n x n`` field, else the product of the shape."""
        if len(self.value_shape) == 0:
            return 1
        if self.__dict__.get("symmetric", False):
            n = int(self.value_shape[0])
            return n * (n + 1) // 2
        n = 1
        for s in self.value_shape:
            n *= int(s)
        return n

    def _field_view(self):
        n = len(self.value_shape)
        if n == 0:
            return self.scalar
        if n == 1:
            return self.vector
        return self.matrix

    def partials(self, **named_vars):
        """Bind named coordinate Variables for attribute-style derivatives.

        ``phi.bind(x=xi, y=yi).x`` -> ``dphi/dx`` (a ``Jacobian`` node identical
        to ``phi.d(xi)``); ``.xx`` / ``.xy`` give higher partials.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=xi, y=yi`` (``t=ti`` for time). The names
                become the attribute and ``.d`` spellings.

        Returns:
            The bound field view.
        """
        return self._field_view().partials(**named_vars)

    bind = partials

    def pin(self, value=0.0):
        """Refuse ``pin()`` on a test function: only the unknown has a null space to fix.

        Args:
            value: unused; the signature mirrors :meth:`TrialFunction.pin`.

        Raises:
            ValueError: always. Call ``pin()`` on the trial symbol (``p.pin()``).
        """
        raise ValueError(
            "jno.fem: pin() gauge-fixes the unknown's constant null space -- call it on the "
            "trial symbol (e.g. p.pin()), not the test function."
        )

    def __call__(self, *coords, **named):
        """Evaluate this test-function symbol on the region carried by ``coords``.

        Positional coordinates bind to ``x`` / ``y`` / ``z`` in order; extra
        keyword bindings pass through. ``phi(x, y)`` is sugar for
        ``phi.bind(x=x, y=y)``.

        As for the trial function, a **temporal** variable passed positionally is dropped
        rather than bound to a spatial axis — the region carries the time.
        """
        spatial = [c for c in coords if getattr(c, "axis", "spatial") != "temporal"]
        pe = _point_call(self, spatial, named)
        if pe is not None:  # phi(px, py, pz) with point coordinates: a point load in a weak form
            return pe
        binding = {axis: c for axis, c in zip(("x", "y", "z"), spatial)}
        binding.update(named)
        if not binding:
            raise TypeError(f"{type(self).__name__} must be called with coordinate variables, e.g. phi(x, y).")
        return self.partials(**binding)

    def dn(self, *coords, **named):
        """Normal derivative ``∂φ/∂n`` of the test function on the boundary region carried by ``coords``.

        Used for the natural plate **moment** term ``M_n * phi.dn(region)`` — a prescribed edge bending moment,
        assembled as the boundary load ``∮_region M_n ∂φ/∂n ds`` on the Argyris/Morley plate elements (the
        moment does work through the plate rotation; see :func:`jno.utils.solver.fem_nonnodal._plate_moment_load`).
        The conjugate **shear** term (the effective Kirchhoff shear ``V_n``, with corner forces) is not yet
        wired. The *essential* rotation BC instead uses the *trial* form ``u.dn(region) - h``.

        Args:
            *coords: the boundary Variables of the region, as in ``phi(xb, yb)``.
            **named: the same coordinates by name (``x=xb, y=yb``).

        Returns:
            NormalDerivative: the boundary trace.
        """
        return NormalDerivative(self(*coords, **named))

    def __repr__(self):
        return f"TestFunction({self.name}, value_shape={self.value_shape})"


class Assembly(Placeholder):
    """Internal assembly node for one already-bucketed variational contribution.

    Args:
        expr: the weak-form contribution.
        domain_or_nodes: the domain (or node set) it is assembled on.
        support: ``"volume"`` or ``"boundary"``.
        region_id: the region, e.g. ``"cells"``, ``"right"``, ``"wall_3"``.
    """

    def __init__(self, expr: Placeholder, domain_or_nodes, support: str, region_id: str):
        self.expr = expr
        self.support = support  # "volume" | "boundary"
        self.region_id = region_id  # e.g. "cells", "right", "wall_3", ...
        if hasattr(domain_or_nodes, "context"):
            self.num_total_nodes = int(domain_or_nodes.context["num_total_nodes"])
        else:
            self.num_total_nodes = int(domain_or_nodes)
        self.op_id = _next_op_id()

    def __repr__(self):
        return f"Assemble({self.expr}, support={self.support}, region={self.region_id}, nodes={self.num_total_nodes})"


class GroupedAssembly(Placeholder):
    """Internal node for grouped variational assembly.

    The weak form split into channels by how the test function enters:

    * ``volume_value_expr`` — volume terms multiplied by ``phi``;
    * ``volume_grad_expr`` — volume terms multiplied by ``grad(phi)``;
    * ``boundary_value_exprs`` — boundary terms multiplied by ``phi``, by region.

    Args:
        volume_value_expr: the ``phi`` channel, or ``None``.
        volume_grad_expr: the ``grad(phi)`` channel, or ``None``.
        boundary_value_exprs: ``{region: expression}`` for the boundary channel.
        domain_or_nodes: the domain (or node set) the contribution is assembled on.
    """

    def __init__(self, volume_value_expr, volume_grad_expr, boundary_value_exprs, domain_or_nodes):
        self.volume_value_expr = volume_value_expr  # Placeholder | None
        self.volume_grad_expr = volume_grad_expr  # Placeholder | None
        self.boundary_value_exprs = boundary_value_exprs or {}  # dict[str, Placeholder]
        if hasattr(domain_or_nodes, "context"):
            self.num_total_nodes = int(domain_or_nodes.context["num_total_nodes"])
        else:
            self.num_total_nodes = int(domain_or_nodes)
        self.op_id = _next_op_id()

    def __repr__(self):
        bkeys = list(self.boundary_value_exprs.keys())
        return (
            f"GroupedAssembly(value={'yes' if self.volume_value_expr is not None else 'no'}, "
            f"grad={'yes' if self.volume_grad_expr is not None else 'no'}, "
            f"boundaries={bkeys}, nodes={self.num_total_nodes})"
        )


# =============================================================================
# Tree optimisation — Common Sub-expression Elimination (CSE)
# =============================================================================


def cse(expr: Placeholder) -> Placeholder:
    """Eliminate common sub-expressions in a traced computation tree.

    Walks *expr* bottom-up and replaces structurally identical sub-trees
    with a single shared Python object.  Two nodes are considered
    identical when they have the same type, the same static attributes
    (operator, function identity, op_id, …) **and** the same children
    (by ``id``).

    The pass is safe to run multiple times and never changes semantics.

    What gets deduplicated:

    * ``OperationCall`` — same ``OperationDef`` + same argument
      ``Variable``/``TensorTag`` objects (by identity).
    * ``BinaryOp`` — same operator + same (already-deduped) children.
    * ``FunctionCall`` — same ``fn`` + same (already-deduped) args.
    * ``Jacobian`` / ``Hessian`` — same target + same variables.
    * ``ModelCall`` — same model + same args.

    Returns:
        A (possibly shared) tree with duplicates collapsed.
    """
    # Maps a structural key → canonical node that was already built.
    _canon: dict = {}

    def _key(node):
        """Return a hashable key for *node* assuming children are already canonical."""
        if isinstance(node, Variable):
            return ("Var", id(node))
        if isinstance(node, TensorTag):
            return ("Tag", id(node))
        if isinstance(node, (Constant, Literal)):
            return ("Const", id(node))
        if isinstance(node, BinaryOp):
            return ("Bin", node.op, id(node.left), id(node.right))
        if isinstance(node, FunctionCall):
            arg_ids = tuple(id(a) for a in node.args)
            return ("Fn", id(node.fn), node._name, arg_ids)
        if isinstance(node, Choice):
            opt_ids = tuple(id(a) for a in node.options)
            return ("Choice", node.name, node.selected, opt_ids)
        if isinstance(node, ModelCall):
            arg_ids = tuple(id(a) for a in node.args)
            return ("Call", node.model.layer_id, arg_ids)
        if isinstance(node, OperationCall):
            arg_ids = tuple(id(a) for a in node.args)
            return ("OpCall", node.operation.op_id, arg_ids)
        if isinstance(node, OperationDef):
            return ("OpDef", node.op_id, id(node.expr))
        if isinstance(node, Jacobian):
            var_ids = tuple(id(v) for v in node.variables)
            return ("Jac", id(node.target), var_ids, node.scheme)
        if isinstance(node, Hessian):
            var_ids = tuple(id(v) for v in node.variables)
            return ("Hess", id(node.target), var_ids, node.trace, node.scheme)
        if isinstance(node, Tracker):
            return ("Track", id(node.expr), node.interval)
        if isinstance(node, TrialFunction):
            return ("TrialFn", node.name, id(node))
        if isinstance(node, TestFunction):
            return ("TestFn", node.name, id(node))
        if isinstance(node, Assembly):
            return (
                "Assembly",
                node.support,
                node.region_id,
                node.num_total_nodes,
                id(node.expr),
            )
        if isinstance(node, GroupedAssembly):
            return (
                "GroupedAssembly",
                id(node.volume_value_expr) if node.volume_value_expr is not None else None,
                id(node.volume_grad_expr) if node.volume_grad_expr is not None else None,
                tuple((k, id(v)) for k, v in sorted(node.boundary_value_exprs.items())),
                node.num_total_nodes,
            )
        # Anything NOT listed above is keyed by IDENTITY, so it is merely never shared. Falling off
        # the end into an implicit `None` made every unrecognised type share one key — `Noise`,
        # `Integral`, `TemporalDerivative`, `StateField`, … all collapsed onto whichever the walk
        # reached first, across types as readily as within one. That is a wrong *number*, silently:
        # `gaussian(std=1) - gaussian(std=1000)` and `u.integrate() - v.integrate()` both came out
        # identically zero. Sharing is an optimisation; not sharing an unknown node costs a
        # re-evaluation, merging two costs correctness — so identity is the only safe default.
        return (type(node).__name__, id(node))

    def _visit(node):
        """Post-order walk: canonicalise children first, then self."""
        # Leaves — always canonical
        if isinstance(node, (Variable, TensorTag, Constant, Literal, TrialFunction, TestFunction)):
            return node

        # ── recurse into children and rebuild if anything changed ──
        if isinstance(node, BinaryOp):
            left_node = _visit(node.left)
            r = _visit(node.right)
            if left_node is not node.left or r is not node.right:
                node = BinaryOp(node.op, left_node, r)
        elif isinstance(node, FunctionCall):
            new_args = [_visit(a) if isinstance(a, Placeholder) else a for a in node.args]
            if any(n is not o for n, o in zip(new_args, node.args)):
                rebuilt = FunctionCall(node.fn, new_args, node._name, node.reduces_axis, node.kwargs)
                # keep what the call carries beyond its constructor arguments: ``getitem_key``, a solve's
                # ``_solve_fls`` / ``_fem_ref`` / ``_linear_spec``, ``_per_evaluation``, an integral's spec --
                # dropping them silently turned off the shared factorisation and the per-evaluation memo
                for k, v in vars(node).items():
                    if k not in vars(rebuilt):
                        setattr(rebuilt, k, v)
                node = rebuilt
        elif isinstance(node, Choice):
            new_opts = [_visit(a) if isinstance(a, Placeholder) else a for a in node.options]
            if any(n is not o for n, o in zip(new_opts, node.options)):
                new_node = Choice(new_opts, name=node.name, default=node.selected)
                new_node.op_id = node.op_id
                node = new_node
        elif isinstance(node, ModelCall):
            new_args = [_visit(a) if isinstance(a, Placeholder) else a for a in node.args]
            if any(n is not o for n, o in zip(new_args, node.args)):
                new_node = ModelCall(node.model, new_args)
                new_node.op_id = node.op_id
                node = new_node
        elif isinstance(node, Flow):
            new_x0 = _visit(node.x0) if isinstance(node.x0, Placeholder) else node.x0
            new_cond = [_visit(c) if isinstance(c, Placeholder) else c for c in node.cond]
            if new_x0 is not node.x0 or any(n is not o for n, o in zip(new_cond, node.cond)):
                new_node = Flow(node.model, new_x0, new_cond, node.ts, node.save, noise=node.noise, key=node.key)
                new_node.op_id = node.op_id
                node = new_node
        elif isinstance(node, OperationDef):
            new_expr = _visit(node.expr)
            if new_expr is not node.expr:
                new_node = OperationDef.__new__(OperationDef)
                new_node.expr = new_expr
                new_node.input_vars = node.input_vars
                new_node.op_id = node.op_id
                new_node._collected_vars = node._collected_vars
                new_node.has_trainable = node.has_trainable
                node = new_node
        elif isinstance(node, OperationCall):
            new_op = _visit(node.operation)
            new_args = tuple(_visit(a) if isinstance(a, Placeholder) else a for a in node.args)
            if new_op is not node.operation or any(n is not o for n, o in zip(new_args, node.args)):
                node = OperationCall(new_op, new_args)
        elif isinstance(node, Jacobian):
            new_target = _visit(node.target)
            if new_target is not node.target:
                node = Jacobian(new_target, node.variables, node.scheme)
        elif isinstance(node, Hessian):
            new_target = _visit(node.target)
            if new_target is not node.target:
                node = Hessian(new_target, node.variables, node.scheme, node.trace)
        elif isinstance(node, Tracker):
            new_expr = _visit(node.expr)
            if new_expr is not node.expr:
                node = Tracker(new_expr, node.interval)
        elif isinstance(node, Assembly):
            new_expr = _visit(node.expr)
            if new_expr is not node.expr:
                node = Assembly(
                    new_expr,
                    node.num_total_nodes,
                    support=node.support,
                    region_id=node.region_id,
                )
        elif isinstance(node, GroupedAssembly):
            new_volume_value = _visit(node.volume_value_expr) if node.volume_value_expr is not None else None
            new_volume_grad = _visit(node.volume_grad_expr) if node.volume_grad_expr is not None else None
            new_boundary = {}
            changed = new_volume_value is not node.volume_value_expr or new_volume_grad is not node.volume_grad_expr

            for region_id, bnd_expr in node.boundary_value_exprs.items():
                new_expr = _visit(bnd_expr)
                new_boundary[region_id] = new_expr
                if new_expr is not bnd_expr:
                    changed = True

            if changed:
                node = GroupedAssembly(
                    new_volume_value,
                    new_volume_grad,
                    new_boundary,
                    node.num_total_nodes,
                )
        # ── dedup: if we've seen an identical node, return the earlier one ──
        k = _key(node)
        if k in _canon:
            return _canon[k]
        _canon[k] = node
        return node

    return _visit(expr)


# =============================================================================
# Tree optimisation — Laplacian fusion
# =============================================================================


def _FUSABLE_SCHEME(scheme) -> bool:
    """Whether two per-axis second derivatives under ``scheme`` may fold into one Laplacian node.

    **Automatic differentiation**: yes -- one trace-Hessian evaluates the network once instead of
    once per coordinate.

    **Spectral**: yes, and it is where the fold matters most -- a fused Laplacian is a single
    multiply by ``-(kx^2 + ky^2)`` off ONE forward transform, against a transform pair per axis
    otherwise. It also keeps the documented house spelling (`u.xx + u.yy`) on the fast path rather
    than making `u.laplacian(x, y)` the only efficient way to write it.

    **Finite difference**: no, deliberately. ``:cotangent`` returns the WHOLE Laplacian for any
    requested dimension, so folding two such nodes would double it.

    Mixing families cannot happen regardless: the grouping key in :func:`fuse_laplacian` includes
    the scheme string, so terms with different schemes never land in the same group.
    """
    return str(scheme).startswith(("automatic_differentiation", "spectral"))


def _second_derivative_atom(node):
    """Recognise a sum of squared partials ``Σᵢ ∂²T/∂xᵢ²``, else return ``None``.

    Three spellings reach the compiler as different trees::

        u.xx                 →  Jacobian(Jacobian(T, [v]), [v])   (chained ``.d``)
        u.d2(x)              →  Hessian(T, [v], trace=True)       (``.d2`` / ``.dd``)
        laplacian(u, [x, y]) →  Hessian(T, [x, y], trace=True)

    All three mean the same operator over one or more coordinates.  Returns
    ``(target, variables, hessian_scheme)`` where ``hessian_scheme`` is the
    second-order scheme string the fused node must carry.  Accepting the
    already-fused multi-coordinate form is what lets a three-way sum collapse:
    ``u.xx + u.yy`` fuses first, then merges with ``u.zz``.

    Only **automatic-differentiation** schemes are recognised.  The
    finite-difference sub-schemes are deliberately excluded: ``":cotangent"``
    computes the *whole* Laplacian regardless of which dimensions were asked
    for, so folding two such nodes into one would change the numbers.
    """
    # u.d2(v), or a Laplacian this pass (or the user) already built.
    if isinstance(node, Hessian) and node.trace:
        scheme = node.scheme
        if not _FUSABLE_SCHEME(scheme):
            return None
        return node.target, list(node.variables), scheme

    # u.v.v — the same partial taken twice by chained ``.d``.
    if isinstance(node, Jacobian) and len(node.variables) == 1:
        inner = node.target
        if not (isinstance(inner, Jacobian) and len(inner.variables) == 1):
            return None
        if node.scheme != inner.scheme:
            return None  # mixed AD modes between the two levels — leave alone
        scheme = node.scheme
        if not _FUSABLE_SCHEME(scheme):
            return None
        outer_var, inner_var = node.variables[0], inner.variables[0]
        if _coord_key(outer_var) is None or _coord_key(outer_var) != _coord_key(inner_var):
            return None
        # ``parse_hessian_scheme`` accepts the first-order suffixes ``:forward`` /
        # ``:reverse`` as shorthand for the matching same-mode composition, so the
        # per-call AD mode the user asked for survives the fusion.
        return inner.target, [outer_var], scheme

    return None


def _coord_key(var):
    """``(tag, start_dim)`` identifying the coordinate a Variable differentiates along.

    ``None`` for anything that is not a plain spatial coordinate — a temporal
    Variable (whose derivative takes an entirely different evaluation path) or a
    vector-valued Variable such as a boundary normal.
    """
    if not isinstance(var, Variable):
        return None
    if getattr(var, "axis", "spatial") != "spatial":
        return None
    dim = getattr(var, "dim", None)
    if not isinstance(dim, (list, tuple)) or not dim:
        return None
    if len(dim) == 2 and (dim[1] - dim[0]) != 1:
        return None  # a vector (e.g. a normal), not a single coordinate
    return (getattr(var, "tag", None), dim[0])


def _addends(node):
    """Flatten a ``+`` chain into its terms, left to right."""
    if isinstance(node, BinaryOp) and node.op == "+":
        return _addends(node.left) + _addends(node.right)
    return [node]


def _contains_variational(expr) -> bool:
    """Whether the tree holds FEM/weak-form nodes, which this pass leaves alone."""
    found = False

    def visit(node):
        nonlocal found
        if found or not isinstance(node, Placeholder):
            return
        if isinstance(node, (TrialFunction, TestFunction, Assembly, GroupedAssembly)):
            found = True
            return
        for child in _child_placeholders(node):
            visit(child)

    visit(expr)
    return found


def _child_placeholders(node):
    """The Placeholder children of *node* — used by the structural walks below."""
    if isinstance(node, BinaryOp):
        return [node.left, node.right]
    if isinstance(node, OperationCall):
        # the operation's body too, so the weak-form guard sees inside a reused op
        return [node.operation] + [a for a in node.args if isinstance(a, Placeholder)]
    if isinstance(node, (FunctionCall, ModelCall, TunableModuleCall)):
        return [a for a in node.args if isinstance(a, Placeholder)]
    if isinstance(node, Choice):
        return [o for o in node.options if isinstance(o, Placeholder)]
    if isinstance(node, OperationDef):
        return [node.expr]
    if isinstance(node, (Hessian, Jacobian)):
        return [node.target]
    if isinstance(node, (Integral, IntegralTime, Norm, NetworkGradient, TemporalDerivative)):
        return [node.target]
    if isinstance(node, Tracker):
        return [node.expr]
    if isinstance(node, Assembly):
        return [node.expr]
    if isinstance(node, GroupedAssembly):
        out = [e for e in (node.volume_value_expr, node.volume_grad_expr) if e is not None]
        return out + list(node.boundary_value_exprs.values())
    return []


def refuse_point_index(expr: Placeholder) -> Placeholder:
    """``expr`` unchanged, after refusing an integer index on the point axis of a per-point field.

    A per-point field is ``(points, components)``, so on the collocation path ``u[0]`` -- for
    ``u = net(x, y)``, a coordinate, or what pointwise arithmetic and derivatives build from them -- is
    POINT 0, broadcast against every other point: a plausible residual of the wrong problem, never an
    error. Component ``i`` is ``u[..., i]``.

    Weak-form (``jno.fem``) trees are left alone: their lowering reads ``u[i]`` on a trial as the
    component. That is why this runs where a collocation expression is compiled rather than in
    ``Placeholder.__getitem__``, which cannot tell the two apart.

    Raises:
        IndexError: naming the expression and the ``[..., i]`` spelling.
    """
    if _contains_variational(expr):
        return expr
    seen, stack = set(), [expr]
    while stack:
        node = stack.pop()
        if not isinstance(node, Placeholder) or id(node) in seen:
            continue
        seen.add(id(node))
        key = getattr(node, "getitem_key", None) if isinstance(node, FunctionCall) else None
        if key and isinstance(key[0], int) and not isinstance(key[0], bool) and _is_per_point_field(node.args[0]):
            i = key[0]
            raise IndexError(
                f"{node.args[0]!r}[{i}] picks collocation POINT {i}: the first axis of a per-point field has one "
                f"entry per point. For component {i} (an output of a network, a coordinate of a vector field) "
                f"write [..., {i}]. To read the value at one point, evaluate the field and index the array."
            )
        stack.extend(_child_placeholders(node))
    return expr


def fuse_laplacian(expr: Placeholder) -> Placeholder:
    """Fold ``Σᵢ ∂²u/∂xᵢ²`` into a single Laplacian node, however it was spelled.

    ``u.xx + u.yy`` and ``u.d2(x) + u.d2(y)`` are the same operator as
    ``jno.np.laplacian(u, [x, y])``, but they reach the evaluator as separate
    per-coordinate derivative nodes — each one re-evaluating the network and
    running its own AD pass.  This pass rewrites them to the single
    ``Hessian(..., trace=True)`` node, which computes one Hessian per point and
    sums its diagonal.

    Measured on a 2-D+time PINN (513 collocation points, MLP 4×64): the fused
    form costs 308 MFLOP/step against 390 for ``u.xx + u.yy`` and 470 for
    ``u.d2(x) + u.d2(y)`` — 1.35× and 1.5× less work for identical mathematics.

    Terms are fused only when they share a target (by identity), a scheme, and a
    spatial point set, and only when their coordinates are pairwise distinct —
    ``u.xx + u.xx`` is 2 ∂²u/∂x², not a Laplacian, and stays as written.

    Not fused (each would change the numbers, not just the cost):

    * finite-difference schemes — ``"finite_difference:cotangent"`` returns the
      whole Laplacian for any requested dimension, so folding would halve it;
    * temporal derivatives — ``u.tt`` evaluates through the temporal path, which
      indexes time rather than a column of the point array;
    * FEM / weak-form trees, which the variational route lowers by pattern.

    The pass is structure-preserving: nodes it does not rewrite are returned
    unchanged (by identity), and it never alters the caller's expression objects.

    Args:
        expr: The constraint expression to rewrite.

    Returns:
        An equivalent expression with each fusable sum replaced by one
        Laplacian node; ``expr`` itself when nothing matched.
    """
    if _contains_variational(expr):
        return expr

    def _fuse_sum(node):
        """Rewrite one ``+`` chain; returns the node unchanged if nothing fuses."""
        terms = _addends(node)
        if len(terms) < 2:
            return node

        # Group the second-derivative terms by (target, scheme, point set).
        groups: dict = {}
        for i, term in enumerate(terms):
            atom = _second_derivative_atom(term)
            if atom is None:
                continue
            target, variables, scheme = atom
            coords = [_coord_key(v) for v in variables]
            if any(c is None for c in coords) or len({c[0] for c in coords}) != 1:
                continue  # not plain spatial coordinates, or spread over point sets
            groups.setdefault((id(target), scheme, coords[0][0]), []).append((i, target, variables, coords))

        # Keep only groups that really form a Laplacian: at least two terms, all
        # along pairwise-distinct coordinates.
        fused_at: dict = {}
        drop: set = set()
        for members in groups.values():
            dims = [c[1] for _, _, _, coords in members for c in coords]
            if len(members) < 2 or len(set(dims)) != len(dims):
                continue
            first_i, target, _, _ = members[0]
            scheme = _second_derivative_atom(terms[first_i])[2]
            merged = [v for _, _, variables, _ in members for v in variables]
            fused_at[first_i] = Hessian(target, merged, scheme, trace=True)
            drop.update(i for i, _, _, _ in members[1:])

        if not fused_at:
            return node

        # Rebuild the sum in the original term order, so the addition order (and
        # with it the floating-point result of the untouched terms) is preserved.
        rebuilt = [fused_at.get(i, t) for i, t in enumerate(terms) if i not in drop]
        out = rebuilt[0]
        for term in rebuilt[1:]:
            out = BinaryOp("+", out, term)
        return out

    def _visit(node):
        if not isinstance(node, Placeholder):
            return node

        # Rewrite children first, so a nested sum is fused before its parent
        # flattens it.
        if isinstance(node, BinaryOp):
            left, right = _visit(node.left), _visit(node.right)
            if left is not node.left or right is not node.right:
                node = BinaryOp(node.op, left, right)
            if node.op == "+":
                node = _fuse_sum(node)
            return node
        if isinstance(node, FunctionCall):
            new_args = [_visit(a) if isinstance(a, Placeholder) else a for a in node.args]
            if any(n is not o for n, o in zip(new_args, node.args)):
                return FunctionCall(node.fn, new_args, node._name, node.reduces_axis, node.kwargs)
            return node
        if isinstance(node, OperationDef):
            new_expr = _visit(node.expr)
            if new_expr is not node.expr:
                rebuilt = OperationDef.__new__(OperationDef)
                rebuilt.expr = new_expr
                rebuilt.input_vars = node.input_vars
                rebuilt.op_id = node.op_id
                rebuilt._collected_vars = node._collected_vars
                rebuilt.has_trainable = node.has_trainable
                if hasattr(node, "name"):
                    rebuilt.name = node.name
                return rebuilt
            return node
        if isinstance(node, Tracker):
            new_expr = _visit(node.expr)
            return node if new_expr is node.expr else Tracker(new_expr, node.interval, node.reduce)
        if isinstance(node, Jacobian):
            new_target = _visit(node.target)
            return node if new_target is node.target else Jacobian(new_target, node.variables, node.scheme)
        if isinstance(node, Hessian):
            new_target = _visit(node.target)
            return node if new_target is node.target else Hessian(new_target, node.variables, node.scheme, node.trace)
        if isinstance(node, ModelCall):
            new_args = [_visit(a) if isinstance(a, Placeholder) else a for a in node.args]
            if any(n is not o for n, o in zip(new_args, node.args)):
                rebuilt = ModelCall(node.model, new_args)
                rebuilt.op_id = node.op_id
                return rebuilt
            return node

        # Anything else (Variable, Constant, Integral, Assembly, …) is returned
        # untouched: missing a fusion opportunity is free, rebuilding a node this
        # pass does not understand is not.
        return node

    return _visit(expr)


# =============================================================================
# Evaluation engine
# =============================================================================


def collect_operations(expr: Placeholder) -> List[OperationDef]:
    """Collect all OperationDef instances from an expression."""
    ops = []
    seen = set()

    def visit(node):
        if isinstance(node, OperationDef):
            if node.op_id not in seen:
                seen.add(node.op_id)
                ops.append(node)
            visit(node.expr)
        elif isinstance(node, OperationCall):
            if node.operation.op_id not in seen:
                seen.add(node.operation.op_id)
                ops.append(node.operation)
            visit(node.operation.expr)
            for arg in node.args:
                visit(arg)
        elif isinstance(node, (ModelCall, Flow, Noise)):
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    visit(arg)
        elif isinstance(node, TunableModuleCall):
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
        elif isinstance(node, (Hessian, Jacobian)):
            visit(node.target)
            for v in node.variables:
                visit(v)
        elif isinstance(node, NetworkGradient):
            visit(node.target)
        elif isinstance(node, (Integral, IntegralTime, Norm)):
            visit(node.target)
        elif isinstance(node, TemporalDerivative):
            visit(node.target)
            if isinstance(node.time_var, Placeholder):
                visit(node.time_var)
        elif isinstance(node, Tracker):
            visit(node.expr)
        elif isinstance(node, Constraint):
            visit(node.residual)
        elif isinstance(node, Assembly):
            visit(node.expr)
        elif isinstance(node, GroupedAssembly):
            if node.volume_value_expr is not None:
                visit(node.volume_value_expr)
            if node.volume_grad_expr is not None:
                visit(node.volume_grad_expr)
            for bnd_expr in node.boundary_value_exprs.values():
                visit(bnd_expr)

    visit(expr)
    return ops


def collect_tags(expr: Placeholder) -> set:
    """Collect all unique tags from Variables in the expression tree."""
    tags = set()

    def visit(node):
        if isinstance(node, Variable):
            tags.add(node.tag)
            # a coordinate jno.fem retagged to its quadrature pool also reads the region it was created on
            # outside FEM assembly (trace_evaluator._context_tag), so that region is in use too
            region = getattr(node, "_jno_region_tag", None)
            if region is not None:
                tags.add(region)
        elif isinstance(node, TensorTag):
            tags.add(node.tag)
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
        elif isinstance(node, (ModelCall, Flow, Noise)):
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    visit(arg)
        elif isinstance(node, TunableModuleCall):
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    visit(arg)
        elif isinstance(node, Choice):
            for opt in node.options:
                if isinstance(opt, Placeholder):
                    visit(opt)
        elif isinstance(node, (Hessian, Jacobian)):
            visit(node.target)
            for v in node.variables:
                visit(v)
        elif isinstance(node, NetworkGradient):
            visit(node.target)
        elif isinstance(node, (Integral, IntegralTime, Norm)):
            visit(node.target)
        elif isinstance(node, TemporalDerivative):
            visit(node.target)
            if isinstance(node.time_var, Placeholder):
                visit(node.time_var)
        elif isinstance(node, Tracker):
            visit(node.expr)
        elif isinstance(node, (TrialFunction, TestFunction)):
            pass
        elif isinstance(node, Assembly):
            visit(node.expr)
        elif isinstance(node, GroupedAssembly):
            if node.volume_value_expr is not None:
                visit(node.volume_value_expr)
            if node.volume_grad_expr is not None:
                visit(node.volume_grad_expr)
            for bnd_expr in node.boundary_value_exprs.values():
                visit(bnd_expr)

    visit(expr)
    return tags


def get_primary_tag(expr: Placeholder) -> str:
    """Return the first Variable tag found in the expression tree."""
    tags = collect_tags(expr)
    return next(iter(tags)) if tags else None


def dump_tree(expr, indent: int = 0, seen: set = None) -> str:
    """Return a human-readable indented string of the expression tree.

    Args:
        expr: Any trace node (Placeholder subclass).
        indent: Current indentation level (used by recursion).
        seen: Set of already-visited ``OperationDef.op_id`` values to
            avoid infinite recursion on shared sub-graphs.

    Returns:
        Multi-line string with the full computation tree.

    Example::

        tree_str = dump_tree(pde)
        print(tree_str)
        # or
        with open("tree.txt", "w") as f:
            f.write(tree_str)
    """
    if seen is None:
        seen = set()
    lines: list[str] = []

    def _node_label(node) -> str:
        """One-line label for a node (no children)."""
        if isinstance(node, Variable):
            return f"Variable({node.tag}[{node.dim}])"
        if isinstance(node, TensorTag):
            return f"TensorTag({node.tag})"
        if isinstance(node, Constant):
            val = node.value
            if hasattr(val, "shape") and val.shape == ():
                val = float(val)
            return f"Constant({node.tag}.{node.key}={val})"
        if isinstance(node, Literal):
            return f"Literal({node.value})"
        if isinstance(node, TrialFunction):
            return f"TrialFunction({node.name})"
        if isinstance(node, TestFunction):
            return f"TestFunction({node.name})"
        if isinstance(node, Model):
            return f"Model(id={node.layer_id}, {type(node.module).__name__})"
        if isinstance(node, (int, float)):
            return str(node)
        return type(node).__name__

    def _visit(node, depth):
        p = "  " * depth
        if isinstance(node, Variable):
            lines.append(f"{p}{_node_label(node)}")
        elif isinstance(node, TensorTag):
            lines.append(f"{p}{_node_label(node)}")
        elif isinstance(node, (Constant, Literal)):
            lines.append(f"{p}{_node_label(node)}")
        elif isinstance(node, BinaryOp):
            lines.append(f"{p}BinaryOp({node.op})")
            _visit(node.left, depth + 1)
            _visit(node.right, depth + 1)
        elif isinstance(node, FunctionCall):
            name = node._name or getattr(node.fn, "__name__", "fn")
            lines.append(f"{p}FunctionCall({name})")
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    _visit(arg, depth + 1)
                else:
                    lines.append(f"{p}  {arg}")
        elif isinstance(node, (ModelCall, Flow)):
            lines.append(f"{p}{type(node).__name__}({_node_label(node.model)})")
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    _visit(arg, depth + 1)
                else:
                    lines.append(f"{p}  {arg}")
        elif isinstance(node, TunableModuleCall):
            lines.append(f"{p}TunableModuleCall(id={node.model.layer_id})")
            for arg in node.args:
                if isinstance(arg, Placeholder):
                    _visit(arg, depth + 1)
        elif isinstance(node, Choice):
            lines.append(f"{p}Choice(name={node.name}, selected={node.selected})")
            for i, opt in enumerate(node.options):
                lines.append(f"{p}  option[{i}]")
                _visit(opt, depth + 2)
        elif isinstance(node, OperationDef):
            if node.op_id in seen:
                vars_str = ", ".join(str(v) for v in node._collected_vars)
                lines.append(f"{p}Op[{node.op_id}]({vars_str})  [already shown]")
                return
            seen.add(node.op_id)
            vars_str = ", ".join(str(v) for v in node._collected_vars)
            lines.append(f"{p}OperationDef[{node.op_id}] vars=({vars_str})")
            _visit(node.expr, depth + 1)
        elif isinstance(node, OperationCall):
            args_str = ", ".join(str(a) for a in node.args)
            lines.append(f"{p}OperationCall[{node.operation.op_id}]({args_str})")
            _visit(node.operation, depth + 1)
        elif isinstance(node, Hessian):
            kind = "Laplacian" if node.trace else "Hessian"
            vars_str = ", ".join(str(v) for v in node.variables)
            lines.append(f"{p}{kind}([{vars_str}])")
            _visit(node.target, depth + 1)
        elif isinstance(node, Jacobian):
            vars_str = ", ".join(str(v) for v in node.variables)
            lines.append(f"{p}Jacobian([{vars_str}])")
            _visit(node.target, depth + 1)
        elif isinstance(node, Tracker):
            lines.append(f"{p}Tracker(interval={node.interval})")
            _visit(node.expr, depth + 1)
        elif isinstance(node, (TrialFunction, TestFunction)):
            lines.append(f"{p}{_node_label(node)}")
        elif isinstance(node, Assembly):
            lines.append(f"{p}Assembly(support={node.support}, region={node.region_id})")
            _visit(node.expr, depth + 1)
        elif isinstance(node, GroupedAssembly):
            lines.append(f"{p}GroupedAssembly(nodes={node.num_total_nodes})")
            if node.volume_value_expr is not None:
                lines.append(f"{p}  volume_value:")
                _visit(node.volume_value_expr, depth + 2)
            if node.volume_grad_expr is not None:
                lines.append(f"{p}  volume_grad:")
                _visit(node.volume_grad_expr, depth + 2)
            for region_id, bnd_expr in node.boundary_value_exprs.items():
                lines.append(f"{p}  boundary_value[{region_id}]:")
                _visit(bnd_expr, depth + 2)
        elif isinstance(node, ConstantNamespace):
            lines.append(f"{p}ConstantNamespace({node._full_tag})")
        elif isinstance(node, Placeholder):
            # Fallback for any unknown Placeholder subclass
            lines.append(f"{p}{repr(node)}")
        else:
            lines.append(f"{p}{node}")

    _visit(expr, indent)
    return "\n".join(lines)


# Re-export typed semantic views. Imported at module bottom so that all
# classes referenced inside views.py (FunctionCall, Placeholder) already exist.
from .views import (  # noqa: E402
    _VIEW_TYPES,
    ComplexView,
    FieldView,
    FieldViewWithPartials,
    MatrixView,
    NamedComplexViewWithPartials,
    NamedMatrixView,
    NamedMatrixViewWithPartials,
    NamedScalarViewWithPartials,
    NamedVectorView,
    NamedVectorViewWithPartials,
    NamedVoigtViewWithPartials,
    ScalarView,
    VectorView,
    VoigtView,
)
