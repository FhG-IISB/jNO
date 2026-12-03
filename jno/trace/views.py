"""Semantic views on :class:`Placeholder` — scalar, vector, complex, matrix, voigt.

These thin Python adapters give traced expressions a typed surface so users
can write ``u.vector.div(x, y)`` instead of ``u[..., 0].d(x) + u[..., 1].d(y)``,
or ``sigma.voigt.von_mises()`` instead of the explicit Voigt formula.

A view is **not** a :class:`Placeholder` — it just wraps one and returns new
:class:`Placeholder` nodes (wrapped in the appropriate view) from its methods.
Cross-type arithmetic (``MatrixView @ VectorView`` → ``VectorView``,
``ScalarView * MatrixView`` → ``MatrixView``, ``v.outer(w)`` → ``MatrixView``,
…) is handled inside the dunder methods.

For operations that don't have a dedicated method (``.mse``, ``.mean``,
``.d(x)``, etc.), ``__getattr__`` falls through to the underlying Placeholder.
``.expr`` exposes the raw Placeholder for ``jno.np`` interop.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Optional

import jax
import jax.numpy as jnp
import numpy as np

from ..jnp_ops import _small_det, _small_inv, concat
from . import FunctionCall, Placeholder, _matmul

# ---------------------------------------------------------------------------
# Stable spectral matrix functions (logm / expm / Aⁿ) on symmetric matrices.
# ---------------------------------------------------------------------------
# f(A) = V diag(f(λ)) Vᵀ. Its differential is the Daleckiĭ–Kreĭn / Löwner form
# with divided differences L_ij = (f(λ_i)−f(λ_j))/(λ_i−λ_j), which stay finite at
# λ_i = λ_j (the limit is f'(λ_i)) — exactly where ``jnp.linalg.eigh``'s own
# gradient blows up (a bare 1/(λ_i−λ_j)). A ``custom_jvp`` in this form makes
# matrix log/exp/pow differentiable through *repeated* eigenvalues — equal
# principal stretches in finite-strain plasticity, or any isotropic state —
# batched over a leading quadrature axis.
#
# Reference: N. J. Higham, *Functions of Matrices: Theory and Computation*,
# SIAM (2008), Theorem 3.11 (Daleckiĭ–Kreĭn); the Fréchet derivative of a
# symmetric matrix function is the Hadamard product of the Löwner matrix with
# the eigenbasis-rotated perturbation.
_SPECTRAL_DEGENERATE_TOL = 1e-7


def _spectral_scalar(w, kind: str, n: float):
    if kind == "log":
        return jnp.log(w)
    if kind == "exp":
        return jnp.exp(w)
    return w**n  # pow


def _spectral_dscalar(w, kind: str, n: float):
    if kind == "log":
        return 1.0 / w
    if kind == "exp":
        return jnp.exp(w)
    return n * w ** (n - 1.0)  # pow


@partial(jax.custom_jvp, nondiff_argnums=(1, 2))
def _spectral_matrix_function(a, kind: str, n: float):
    """``f(A) = V diag(f(λ)) Vᵀ`` for a symmetric ``A`` (batched on a leading axis)."""
    w, vecs = jnp.linalg.eigh(a)
    return (vecs * _spectral_scalar(w, kind, n)[..., None, :]) @ jnp.swapaxes(vecs, -2, -1)


@_spectral_matrix_function.defjvp
def _spectral_matrix_function_jvp(kind, n, primals, tangents):
    (a,), (da,) = primals, tangents
    w, vecs = jnp.linalg.eigh(a)
    fw, dfw = _spectral_scalar(w, kind, n), _spectral_dscalar(w, kind, n)
    vt = jnp.swapaxes(vecs, -2, -1)
    out = (vecs * fw[..., None, :]) @ vt
    # Löwner matrix: off-diagonal divided difference; diagonal (and near-degenerate) -> f'(λ)
    dw = w[..., :, None] - w[..., None, :]
    close = jnp.abs(dw) < _SPECTRAL_DEGENERATE_TOL
    loewner = jnp.where(
        close,
        0.5 * (dfw[..., :, None] + dfw[..., None, :]),
        (fw[..., :, None] - fw[..., None, :]) / jnp.where(close, 1.0, dw),
    )
    das = 0.5 * (da + jnp.swapaxes(da, -2, -1))  # symmetric part (A is symmetric)
    dout = vecs @ (loewner * (vt @ das @ vecs)) @ vt
    return out, dout


def _is_periodic_tie_combination(expr_a, expr_b) -> bool:
    """True iff ``expr_a - expr_b`` is a **periodic tie** ``u(A) - u(B)``: both sides reference the
    unknown — a ``TrialFunction`` (``jno.fem``) or the strong-form nodal-field unknown from
    ``domain.unknown()`` (``jno.fdm``) — and neither carries a ``TestFunction`` (a weak term would).
    This isolates the tie from ordinary weak forms so the coord-binding merge only relaxes for a true
    tie; unrelated two-field combinations still raise. Imports are local to avoid a trace↔solver cycle."""
    if expr_a is None or expr_b is None:
        return False
    from ..utils.solver.solver_helper import contains_node_type, iter_children
    from . import ModelCall, TestFunction, TrialFunction

    if contains_node_type(expr_a, TestFunction) or contains_node_type(expr_b, TestFunction):
        return False

    def _has_unknown(expr):
        if contains_node_type(expr, TrialFunction):
            return True
        seen = [expr]  # a jno.fdm nodal-field unknown is a ModelCall with model._fem_field == "node"
        while seen:
            node = seen.pop()
            node = getattr(node, "_expr", node)
            if isinstance(node, ModelCall) and getattr(getattr(node, "model", None), "_fem_field", None) == "node":
                return True
            seen.extend(iter_children(node) or ())
        return False

    return _has_unknown(expr_a) and _has_unknown(expr_b)


def _pair_part(expr, k: int) -> FunctionCall:
    """Part ``k`` (0 real, 1 imaginary) of a complex VECTOR stored ``(..., d, 2)``: drops the pair axis, so the
    part is the ``(..., d)`` vector. Not a component, so it bypasses ``expr[..., k]``, which keeps its axis on a
    per-point field (see ``jno.trace._component_keeps_axis``)."""
    return FunctionCall(lambda x, _k=k: x[..., _k], [expr], name="complex_part")


def _nodal_scheme(expr, scheme=None):
    """The derivative scheme to use when none is given: finite differences if ``expr`` contains a nodal
    field (``domain.unknown()`` / ``jno.np.parameter(<fem symbol>)``), which has no function to
    auto-differentiate, else automatic differentiation. An explicit ``scheme`` is returned unchanged.

    The scalar bound view already defaulted this way, but only for the bare field: ``Ui.div()``,
    ``Ui.grad()``, ``Ui[0].x``, ``(κ*u).x`` and a vector field's partials took automatic differentiation
    and came back as zeros."""
    if scheme is not None:
        return scheme
    from ..utils.solver.solver_helper import iter_children

    seen, stack = set(), [_unwrap(expr)]
    while stack:
        n = stack.pop()
        if id(n) in seen:
            continue
        seen.add(id(n))
        if getattr(getattr(n, "model", None), "_fem_field", None) == "node":
            # a spectral unknown differentiates with its own basis (jno.spectral), any other nodal field by stencils
            return "spectral_basis" if "_spectral_space" in getattr(n.model, "__dict__", {}) else "finite_difference"
        stack.extend(iter_children(n) or ())
    return "automatic_differentiation"


#: the families that differentiate a nodal field's stored values (``u.t`` of such a field is the strong-form time
#: derivative, ``u.xx`` one second-derivative node)
_NODAL_FAMILIES = ("finite_difference", "spectral_basis")


def _view_scheme(view, scheme=None):
    """The derivative scheme for a view: an explicit ``scheme``, else the one its binding carries
    (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else the nodal-field default of :func:`_nodal_scheme`."""
    if scheme is not None:
        return scheme
    bound = getattr(view, "_bind_scheme", None)
    return bound if bound is not None else _nodal_scheme(object.__getattribute__(view, "_expr"))


def _with_scheme(view, scheme):
    """``view`` carrying the binding's derivative scheme (no-op for ``None``)."""
    if scheme is not None:
        object.__setattr__(view, "_bind_scheme", scheme)
    return view


def _derivative_view(view, result):
    """The plain view of kind ``view`` over a derivative ``result``, carrying the binding (``_coord_vars``,
    ``_bind_scheme``) of the bound ``view`` it came from. It stays the plain kind -- a derivative of a derivative
    is spelled with explicit names, not a second attribute -- but a component taken from it
    (``ua.x[0]``) is bound like the one taken from the field itself (``ua[0]``), and reads the same region."""
    out = type(view)._base_view(result)
    object.__setattr__(out, "_coord_vars", dict(object.__getattribute__(view, "_coord_vars")))
    return _with_scheme(out, getattr(view, "_bind_scheme", None))


def _directional(view, components, scheme):
    """``Σ c_i ∂view/∂x_i`` over the spatial coordinates bound to ``view`` (in axis order)."""
    cv = getattr(view, "_coord_vars", None) or {}
    coords = sorted(
        (var for var in cv.values() if getattr(var, "axis", "spatial") != "temporal"),
        key=lambda var: int(getattr(var, "dim", [0])[0]),
    )
    if len(components) != len(coords):
        raise ValueError(
            f".d(({', '.join('c' + str(i) for i in range(len(components)))})): a direction needs one component "
            f"per bound spatial coordinate, and this view has {len(coords)} ({[str(v) for v in coords]}). Bind "
            "the coordinates first, `u.bind(x=xr, y=yr)`, and pass one component each: `ub.d((nx, ny))`."
        )
    out = None
    for c, var in zip(components, coords):
        term = c * view.d(var, scheme=scheme)
        out = term if out is None else out + term
    return out


def _bindings_on_two_meshes(cv, other_cv) -> bool:
    """Do two coordinate bindings name Variables of two different domains (an interface condition between
    problems on their own meshes)?"""
    doms = {id(getattr(v, "_domain", None)) for v in cv.values()}
    other = {id(getattr(v, "_domain", None)) for v in other_cv.values()}
    return None not in {getattr(v, "_domain", None) for v in list(cv.values()) + list(other_cv.values())} and not (
        doms & other
    )


def _coord_sets_of(*operands) -> tuple:
    """Every distinct coordinate binding among ``operands``, kept whole.

    ``_coord_vars`` is one merged binding, so an expression that combines two bindings -- the two sides of a
    periodic tie, or an interface condition between problems on two meshes, ``Tg - Ts`` -- keeps at most one
    (or a tie stamp). The full list survives here for a reader that needs each side's region, such as a
    partitioned coupling that hands each problem its own part."""
    out = []
    flat = []
    for o in operands:  # `jnn.stack([a, b])` hands its operands over as one list
        flat.extend(o if isinstance(o, (list, tuple)) else [o])
    for o in flat:
        if o is None:
            continue
        sets = getattr(o, "_coord_sets", None)
        if sets is None:
            cv = getattr(o, "_coord_vars", None)
            sets = (dict(cv),) if cv else ()
        for cv in sets:
            if not any(len(cv) == len(c) and all(c.get(k) is v for k, v in cv.items()) for c in out):
                out.append(cv)
    return tuple(out)


def _carry_coord_sets(new, *operands):
    """Record on ``new`` (a view with no binding of its own) the coordinate bindings of ``operands``.

    ``u.x * v.x - 1.0 * v.bind(x=xr, y=yr)`` is a plain view whose tree holds the interior coordinates
    but not the boundary ones: they live on the bound operand's view, which the arithmetic discards.
    ``_coord_sets`` keeps them, so the region of a residual is read from every operand it combines."""
    sets = _coord_sets_of(*operands)
    if sets:
        object.__setattr__(new, "_coord_sets", sets)
    return new


def _field_symbol(expr):
    """The trial symbol behind a ``d.unknown()`` field, or ``expr`` itself.

    An unknown is a valued field in a view; what ``freeze`` / ``freeze_path`` pin is the trial symbol behind it,
    the field's own symbol (as ``u.test()`` and ``u.pin()`` reach it)."""
    symbol = getattr(getattr(expr, "model", None), "__dict__", {}).get("_unknown_symbol")
    return expr if symbol is None else symbol


def _tag_of_coord_vars(cv) -> Optional[str]:
    """The single region tag shared by a bound view's coordinate Variables, or ``None``.

    The time coordinate carries no region (its tag is the domain's ``__time__``), so it is left out: the
    full split tuple ``u(*d.variable("A", split=True))`` names region ``A`` as its spatial part does."""
    tags = {getattr(v, "tag", None) for v in (cv or {}).values() if getattr(v, "axis", "spatial") != "temporal"}
    tags = {t for t in tags if isinstance(t, str)}
    return next(iter(tags)) if len(tags) == 1 else None


if TYPE_CHECKING:
    from . import Tracker

    class _DelegatesToPlaceholder:
        """Type-checker-only declaration of the :class:`Placeholder` conveniences
        that every view reaches at runtime through its ``__getattr__`` →
        ``self._expr.<name>``.

        Without this, those fall-through names (``u.scalar.mse``, ``.mean``,
        ``.name(...)``, …) are typed ``Any`` and an IDE shows nothing on hover.
        The class is *empty at runtime* (see the ``else`` branch) — ``__getattr__``
        still does the real delegation; this only informs the type checker. A view
        that defines one of these names itself (e.g. ``ComplexView.real``) overrides
        the stub as usual.
        """

        mse: FunctionCall
        mae: FunctionCall
        mean: FunctionCall
        sum: FunctionCall
        min: FunctionCall
        max: FunctionCall
        std: FunctionCall
        shape: FunctionCall
        T: FunctionCall
        real: FunctionCall
        imag: FunctionCall

        def name(self, label: str) -> Placeholder: ...
        def tracker(self, interval: int = 1, reduce=None) -> Tracker: ...
        def reshape(self, *shape) -> FunctionCall: ...
        def equal(self, other) -> FunctionCall: ...
        def not_equal(self, other) -> FunctionCall: ...

else:

    class _DelegatesToPlaceholder:  # empty at runtime
        pass


_VIEW_TYPES: tuple = ()  # filled at end of module
_NAMED_PARTIALS_CLS_FOR: dict = {}  # filled at end of module: type(view) → Named<View>WithPartials
_MAX_PARTIAL_ORDER = 4


def _unwrap(other):
    """Strip ``._expr`` from any view, pass through everything else."""
    if isinstance(other, _VIEW_TYPES):
        return other._expr
    return other


def _parse_partial_sequence(key: str, coord_vars: dict) -> list | None:
    """Parse ``key`` as a sequence of registered coord names (≤ 4 names).

    Two parsing regimes, chosen by inspecting the registered names:
      * **all single-char names** → concatenated form (``xy``, ``xxx``, ``txyt``).
      * **any multi-char name**  → underscore-separated form (``r_theta``).

    Returns the ordered list of names if parseable as 1..MAX_PARTIAL_ORDER
    names, else ``None`` (so ``__getattr__`` can fall through).
    """
    names = set(coord_vars)
    if not names:
        return None
    if all(len(n) == 1 for n in names):
        seq = list(key)
    else:
        seq = key.split("_")
    if 1 <= len(seq) <= _MAX_PARTIAL_ORDER and all(s in names for s in seq):
        return seq
    return None


class _SchemeProxy:
    """Re-uses the partial-derivative parsing of a ``Named<View>WithPartials``,
    but threads a fixed differentiation ``scheme`` through every ``.d(...)`` call.

    Surfaced via ``view.fd`` (finite-difference namespace): ``u.fd.x`` mirrors
    ``u.x`` but evaluates the partial via the FD scheme instead of AD.
    """

    __slots__ = ("_view", "_scheme")

    def __init__(self, view, scheme: str):
        object.__setattr__(self, "_view", view)
        object.__setattr__(self, "_scheme", scheme)

    def __getattr__(self, key: str):
        if key.startswith("_"):
            raise AttributeError(key)
        view = object.__getattribute__(self, "_view")
        scheme = object.__getattribute__(self, "_scheme")
        cv = object.__getattribute__(view, "_coord_vars")
        seq = _parse_partial_sequence(key, cv)
        if seq is None:
            raise AttributeError(
                f"{key!r} is not a registered partial-name sequence "
                f"(known names: {sorted(cv)}; use .bind(...) to register more)."
            )
        result = view._expr
        for name in seq:
            result = result.d(cv[name], scheme=scheme)
        return _derivative_view(view, result)


def _coords_dispatch(view_self, args: tuple, named_vars: dict, *, positional_factory=None):
    """Shared dispatch for ``.partials``/``.bind`` (kwargs) and ``.coords`` (positional names).

    * ``named_vars`` (kwargs, from ``.partials`` / ``.bind``) → partial-derivative wrapper.
    * ``args`` (positional strings, from ``.coords``) → component / element-access wrapper,
      valid only where ``positional_factory`` is provided (``VectorView`` / ``MatrixView``).
    """
    if named_vars and args:
        raise TypeError("coords() expects either kwargs (name=Variable) or positional names, not both")
    scheme = named_vars.pop("scheme", None) if named_vars else None  # the binding's default derivative scheme
    if scheme is None:
        scheme = getattr(view_self, "_bind_scheme", None)
    if named_vars:
        # Re-bind: ``view_self`` already carries bindings (it is a Named<View>WithPartials, or a
        # FieldViewWithPartials). Stay on its OWN class and merge, new wins -- which is exactly what
        # ``_rewrap``'s conflict message tells the user ``.bind(...)`` is for. Resolving through
        # ``_base_view`` instead would send a FieldViewWithPartials to NamedScalarViewWithPartials and
        # silently swap its FD-only derivatives for AD ones, which are identically zero for an operator
        # network that never takes x/y as inputs -- a wrong answer, not an error.
        existing = getattr(view_self, "_coord_vars", None)
        if existing is not None:
            return _with_scheme(type(view_self)(view_self._expr, {**existing, **named_vars}), scheme)
        cls = _NAMED_PARTIALS_CLS_FOR[type(view_self)]
        return _with_scheme(cls(view_self._expr, named_vars), scheme)
    if args:
        if positional_factory is None:
            raise TypeError(
                f"{type(view_self).__name__}.coords() expects kwargs (name=Variable); "
                "positional string names are only supported on VectorView and MatrixView"
            )
        # Allow both coords(["x", "y"]) and coords("x", "y")
        if len(args) == 1 and isinstance(args[0], (list, tuple)):
            args = tuple(args[0])
        # Backward-compat: if non-string objects are passed (e.g. Variables),
        # fall back to their ``tag`` attribute or ``str(...)`` representation.
        resolved = tuple(n if isinstance(n, str) else getattr(n, "tag", str(n)) for n in args)
        return positional_factory(view_self._expr, resolved)
    raise TypeError("coords() requires at least one argument (kwargs or positional names)")


# ---------------------------------------------------------------------------
# ScalarView
# ---------------------------------------------------------------------------


class ScalarView(_DelegatesToPlaceholder):
    """Semantic view of a scalar Placeholder.

    Exposes named scalar operations (``.abs()``, ``.exp()``, ...) and acts as
    the cross-type "multiplier" — ``scalar * matrix`` returns a ``MatrixView``,
    ``scalar * vector`` returns a ``VectorView``, etc.

    Unknown attributes fall through to the underlying Placeholder so things
    like ``.mse``, ``.mean``, ``.d(x)`` work transparently.

    Args:
        expr: the Placeholder the view wraps.
    """

    def __init__(self, expr: Placeholder) -> None:
        self._expr = expr

    @property
    def expr(self) -> Placeholder:
        """The underlying Placeholder — pass this to ``jno.np`` functions."""
        return self._expr

    # Comparisons give a boolean node for `jnn.where`, as the Placeholder's do (Python looks operator methods up on
    # the class, so `__getattr__` never forwarded them and `p >= p0` on a view raised a TypeError).
    def __gt__(self, other):
        return self._expr > getattr(other, "_expr", other)

    def __lt__(self, other):
        return self._expr < getattr(other, "_expr", other)

    def __ge__(self, other):
        return self._expr >= getattr(other, "_expr", other)

    def __le__(self, other):
        return self._expr <= getattr(other, "_expr", other)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_expr"), name)

    def _rewrap(self, new_expr, other=None) -> "ScalarView":
        """Wrap ``new_expr`` in the same view subclass as ``self``.

        The optional ``other`` argument names the original second operand of
        the arithmetic / differential op, so subclasses with extra state
        (``Named*WithPartials``) can validate that the binding remains
        consistent — e.g. raising on a name collision with a different Variable.
        Base view: keeps no binding of its own, but records the coordinate bindings of ``other`` (see
        :func:`_carry_coord_sets`) so a region named only by that operand is not lost.
        """
        return _carry_coord_sets(ScalarView(new_expr), self, other)

    def __getitem__(self, key) -> "ScalarView":
        """An entry of what the view holds: a bound scalar times a tensor, ``(T * eps(w))[..., 0, 1]``, is a
        scalar view whose expression is the tensor; its entries are indexed as on the tensor itself. The
        entry keeps the view's binding, so ``.x`` / ``.y`` still work. ``A[i, j]`` is ``A[..., i, j]``."""
        if isinstance(key, tuple) and key and key[0] is not Ellipsis and all(isinstance(k, int) for k in key):
            key = (Ellipsis,) + key
        return self._rewrap(self._expr[key])

    def integrate(self, *args, **kwargs) -> "ScalarView":
        """Integrate the underlying field, keeping the view type.

        ``.integrate()`` (collocation / mesh quadrature over the field's points) returns the same kind
        of view. ``.integrate(fem)`` / ``.integrate(d)`` -- an integral over a solve or a domain, one
        number -- is handed through as the node it is: re-wrapped, it would carry the quadrature points'
        coordinate bindings into any form it is multiplied into.

        Args:
            *args: optionally the ``jno.fem`` problem or domain to integrate over (see
                :meth:`Placeholder.integrate`).
            **kwargs: passed to :meth:`Placeholder.integrate` (e.g. ``quadrature=``).

        Returns:
            The integral: a view of the same kind, or the plain node for ``integrate(fem)`` /
            ``integrate(d)``.
        """
        if args:
            return self._expr.integrate(*args, **kwargs)
        return self._rewrap(self._expr.integrate(**kwargs))

    @property
    def stop_gradient(self) -> "ScalarView":
        """Block gradient flow through this view, preserving the ScalarView type."""
        return self._rewrap(self._expr.stop_gradient)

    def d(self, v, scheme: str | None = None) -> "ScalarView":
        """``∂self/∂v`` — same view type.

        ``v`` may be a coordinate Variable (``∂self/∂x``) or a boundary/interface **normal** from
        ``domain.variable(tag, normals=True)``, in which case this is the normal derivative ``∂self/∂n``
        (the assembler resolves the flux ``∇self·n``). So an interface flux / material condition reads
        with the same ``.d`` as a plain derivative::

            n = domain.variable("interface_A_B", normals=True)
            kA * uA.d(n) - kB * uB.d(n)          # flux continuity across the interface

        ``v`` may also be a **vector of components** ``(c_x, c_y[, c_z])``: the directional derivative
        ``Σ c_i ∂self/∂x_i`` along the coordinates bound with ``.bind(x=.., y=..)``. With the components
        of a normal, ``ub.d((nx, ny))`` is ``∂u/∂n``; any other direction works the same way.

        For a vector, matrix or complex view the derivative is taken component-wise and the result is a
        view of the same kind.

        Args:
            v: a coordinate Variable, a normal from ``domain.variable(tag, normals=True)``, or a tuple of
                direction components ``(c_x, c_y[, c_z])``.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The derivative, as a view of the same kind.
        """
        if isinstance(v, (tuple, list)):
            return _directional(self, v, scheme)
        return self._rewrap(self._expr.d(v, scheme=_view_scheme(self, scheme)))

    def grad(self, *args):
        """Spatial gradient ``(∂/∂x, ∂/∂y[, ∂/∂z])`` → VectorView, over the coordinates bound with
        ``.bind(x=.., y=..)`` when none are given (as ``VectorView.grad`` does); finite differences by
        default for a nodal field. ``grad(model)`` is the parameter gradient, unchanged.

        Args:
            *args: the coordinate Variables (``x, y[, z]``); none uses the bound coordinates. A single
                :class:`Model` gives the parameter gradient instead.

        Returns:
            VectorView: the spatial gradient (or the parameter gradient for a model).
        """
        from . import Variable

        if args and not all(isinstance(a, Variable) for a in args):
            return self._expr.grad(*args)
        cv = getattr(self, "_coord_vars", None) or {}
        vars = args or tuple(
            sorted(
                (v for v in cv.values() if getattr(v, "axis", "spatial") != "temporal"),
                key=lambda v: int(getattr(v, "dim", [0])[0]),
            )
        )
        if not vars:
            raise TypeError("grad() needs spatial coordinate Variables: pass them (u.grad(x, y)) or bind them first.")
        comps = [self._expr.d(v, scheme=_view_scheme(self)) for v in vars]
        return VectorView(
            FunctionCall(
                lambda *cs: jnp.concatenate([jnp.reshape(c, c.shape[:1] + (-1,)) for c in cs], axis=-1), comps, "grad"
            )
        )

    def d2(self, v, scheme: str | None = None) -> "ScalarView":
        """``∂²self/∂v²`` — the second derivative in one variable, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the coordinate Variable.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The second derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.d2(v, scheme=_view_scheme(self, scheme)))

    def dd(self, v, w=None, scheme: str | None = None) -> "ScalarView":
        """Mixed second derivative ``∂²self/∂v∂w``, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the first coordinate Variable.
            w: the second; ``None`` means ``v`` again (``∂²/∂v²``).
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The mixed derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.dd(v, w, scheme=_view_scheme(self, scheme)))

    def partials(self, **named_vars):
        """Bind Variables to names for partial-derivative-by-attribute access.

        ``u.scalar.partials(x=x, y=y, t=t).x`` → ``ScalarView`` of ``∂u/∂x``;
        ``u.xy`` → ``∂²u/∂x∂y`` (up to 4th order; see :func:`_parse_partial_sequence`).
        ``u.t`` works the same as any other bound name — registration is
        purely lexical, no spatial-vs-temporal distinction.

        ``bind`` is the same method.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y, t=t``; an optional
                ``scheme=`` sets the derivative scheme every later ``.d`` / attribute derivative uses.

        Returns:
            The bound view (same kind), with attribute derivatives ``.x``, ``.xy``, ... available.
        """
        return _coords_dispatch(self, (), named_vars)

    # ``bind`` is a synonym — programming flavour, same semantics.
    bind = partials

    def freeze(self, values) -> "ScalarView":
        """Pin this field's DOFs to the known nodal array ``values`` (e.g. a precomputed
        coarse solution). The returned view's value and ``.x`` / ``.y`` give that KNOWN
        field's value / gradient at the quadrature points — usable as a neural-coefficient
        input (``net(xi, yi, ui.freeze(u0).x, ui.freeze(u0).y)``) while the weak form stays
        LINEAR in the live unknown. Coordinate bindings from ``.bind(x=, y=)`` are preserved,
        so ``.x`` / ``.y`` keep working.

        The frozen field (and its gradient) is also **readable standalone via ``.eval()``** — a
        functional of a solved field written as pure traced math. With the region's normals
        (``d.variable(tag, normals=True, split=True)`` → ``…, n_x, n_y``) this gives the boundary
        normal-flux, e.g. a Stefan interface speed::

            x, y, t, nx, ny = d.variable("boundary", normals=True, split=True)
            Tf = u.bind(x=x, y=y).freeze(sol)
            v_n = (-(k / L) * (Tf.x * nx + Tf.y * ny)).eval()   # ∇T·n on the boundary, as an array

        The gradient of a frozen (nodal) field is evaluated by the **FD-over-mesh** scheme (there is no
        analytic coordinate-function to auto-differentiate). See :class:`jno.trace.FrozenField`."""
        from . import FrozenField

        cv = getattr(self, "_coord_vars", None)
        # Carry the mesh domain + the (spatial) region tag so a standalone `.eval()` of the frozen field
        # — or of its `.x`/`.y` gradient — can map the nodal values onto that region's sample points.
        domain = coord_tag = None
        for _var in (cv or {}).values():
            if getattr(_var, "axis", "spatial") == "temporal":
                continue  # x/y share the spatial region tag; skip the time coordinate
            if getattr(_var, "_domain", None) is not None:
                domain, coord_tag = _var._domain, getattr(_var, "tag", None)
                break
        frozen = FrozenField(_field_symbol(self._expr), values, domain=domain, coord_tag=coord_tag)
        if cv:
            return _coords_dispatch(ScalarView(frozen), (), dict(cv))
        return ScalarView(frozen)

    def freeze_path(self, frames) -> "ScalarView":
        """Like :meth:`freeze`, but the pinned nodal values vary **per load step** of a
        ``domain(tau=...)`` march: ``frames`` has shape ``(n_load_steps, n_nodes)`` and at step ``k`` the
        field presents ``frames[k]`` at the quadrature points (its ``.x`` / ``.y`` / ``.z`` gradients too).

        This drives a load path with a **precomputed field history** — one nodal field per step, from a
        prior solve or prescribed data — so the field history *is* the load (a one-way coupling)::

            u = d.unknown.vector(3); phi = u.test()
            xi, yi, zi = d.variable("interior", split=True)[:3]
            g = f.bind(x=xi, y=yi, z=zi).freeze_path(field_frames)  # (n_load_steps, n_nodes)
            eigenstrain = beta * g * I3                             # a prescribed per-step eigenstrain
            fem = jno.fem([inner(sigma(u, g), eps(phi), 2), ep.evolves(...), *bcs])
            fem.solve()   # marches the tau= grid; step k sees field_frames[k]

        ``frames``'s leading dimension must equal the number of ``tau=`` load steps. Scalar Lagrange
        fields only. See :class:`jno.trace.LoadPathField`."""
        from . import LoadPathField

        cv = getattr(self, "_coord_vars", None)
        domain = coord_tag = None
        for _var in (cv or {}).values():
            if getattr(_var, "axis", "spatial") == "temporal":
                continue
            if getattr(_var, "_domain", None) is not None:
                domain, coord_tag = _var._domain, getattr(_var, "tag", None)
                break
        field = LoadPathField(_field_symbol(self._expr), frames, domain=domain, coord_tag=coord_tag)
        # Return the node itself (a scalar trace expression): a load-path field is consumed by its VALUE in
        # the weak form (e.g. the thermal strain ``β·θ·I``), and the assembler interpolates it at the quad
        # points via the FrozenField path. (Gradients ``.x/.y`` of a per-step field are not exposed.)
        return field

    # -- scalar operations --
    def abs(self) -> "ScalarView":
        """``|self|``, element-wise, as a :class:`ScalarView`."""
        return ScalarView(FunctionCall(jnp.abs, [self._expr], "abs"))

    def sign(self) -> "ScalarView":
        """The sign of ``self`` (-1, 0 or 1), element-wise, as a :class:`ScalarView`."""
        return ScalarView(FunctionCall(jnp.sign, [self._expr], "sign"))

    def log(self) -> "ScalarView":
        """The natural logarithm ``log(self)``, element-wise, as a :class:`ScalarView`."""
        return ScalarView(FunctionCall(jnp.log, [self._expr], "log"))

    def exp(self) -> "ScalarView":
        """The exponential ``exp(self)``, element-wise, as a :class:`ScalarView`."""
        return ScalarView(FunctionCall(jnp.exp, [self._expr], "exp"))

    def sqrt(self) -> "ScalarView":
        """The square root ``sqrt(self)``, element-wise, as a :class:`ScalarView`."""
        return ScalarView(FunctionCall(jnp.sqrt, [self._expr], "sqrt"))

    def pow(self, n: float) -> "ScalarView":
        """``self ** n``, element-wise, as a :class:`ScalarView`.

        Args:
            n: the exponent.
        """
        return ScalarView(self._expr**n)

    # -- arithmetic with cross-type dispatch (all paths go through _rewrap so
    #    subclasses like NamedScalarViewWithPartials keep their state) --
    def __add__(self, other):
        return self._rewrap(self._expr + _unwrap(other), other=other)

    def __radd__(self, other):
        return self._rewrap(_unwrap(other) + self._expr, other=other)

    def __sub__(self, other):
        return self._rewrap(self._expr - _unwrap(other), other=other)

    def __rsub__(self, other):
        return self._rewrap(_unwrap(other) - self._expr, other=other)

    def __neg__(self):
        return self._rewrap(-self._expr)

    def __pos__(self):
        """``+expr`` is the identity, as it is for a Python number: returns ``self`` unchanged.

        Defined so a term list can write a signed source symmetrically -- ``[-r, -r, +r, +r]`` reads as
        stoichiometry, and without this the ``+r`` legs raise ``TypeError`` while the ``-r`` legs work.
        Returns ``self`` rather than a ``1 * expr`` node, so it costs nothing in the graph."""
        return self

    def __truediv__(self, other):
        return self._rewrap(self._expr / _unwrap(other), other=other)

    def __rtruediv__(self, other):
        return self._rewrap(_unwrap(other) / self._expr, other=other)

    def __mul__(self, other):
        if isinstance(other, VectorView):
            return VectorView(self._expr * other._expr)
        if isinstance(other, MatrixView):
            return MatrixView(self._expr * other._expr)
        if isinstance(other, VoigtView):
            return VoigtView(self._expr * other._expr)
        if isinstance(other, ComplexView):
            return ComplexView(self._expr * other._expr)
        return self._rewrap(self._expr * _unwrap(other), other=other)

    def __rmul__(self, other):
        return self._rewrap(_unwrap(other) * self._expr, other=other)

    def __pow__(self, n):
        return self._rewrap(self._expr ** _unwrap(n))


# ---------------------------------------------------------------------------
# VectorView
# ---------------------------------------------------------------------------


class VectorView(_DelegatesToPlaceholder):
    """Semantic view of a Placeholder as a spatial vector field ``[..., n]``.

    Args:
        expr: the Placeholder the view wraps.
    """

    def __init__(self, expr: Placeholder) -> None:
        self._expr = expr

    # docstring-from: jno.trace.views.ScalarView.expr
    @property
    def expr(self) -> Placeholder:
        """The underlying Placeholder — pass this to ``jno.np`` functions."""
        return self._expr

    @property
    def vector(self) -> "VectorView":
        """Already a vector view: itself. Re-viewing the raw expression would drop a ``.bind(...)``."""
        return self

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_expr"), name)

    def _rewrap(self, new_expr, other=None) -> "VectorView":
        """Wrap ``new_expr`` in the same view subclass as ``self``."""
        return _carry_coord_sets(VectorView(new_expr), self, other)

    @property
    def tt(self) -> "VectorView":
        """The second time derivative, component by component -- the chained ``TemporalDerivative`` the
        scalar view builds for ``ui.tt``, so a vector wave reads ``u.tt - u.xx - u.yy``.

        Without it, ``.tt`` fell through to the placeholder's generic attribute handling, which asked for an
        automatic-differentiation derivative of an expression built from finite-difference partials -- a
        thing the guard refuses, with a message about `u.x.d(x)` that named nothing the caller wrote.
        """
        from ..utils.solver.solver_helper import contains_node_type
        from . import TemporalDerivative, TrialFunction

        if contains_node_type(self._expr, TrialFunction):
            # A jno.fem trial: its own `.tt`, the automatic-differentiation time derivative the weak-form
            # classifier reads as a second-order-in-time term. The chained TemporalDerivative below is the
            # finite-difference form only jno.fdm reads; given to jno.fem, the block was not recognised as
            # second order and its initial velocity `ui0.t - v0` was rejected as a malformed initial condition.
            return getattr(self._expr, "tt")
        cv = object.__getattribute__(self, "_coord_vars") or {}
        temporal = [v for v in cv.values() if getattr(v, "axis", None) == "temporal"]
        if not temporal:
            raise ValueError(
                "jno: `.tt` needs a time coordinate in the binding -- `U.vector.bind(x=x, y=y, t=t)`. This "
                "view is bound to spatial coordinates only."
            )
        return VectorView(TemporalDerivative(TemporalDerivative(self._expr, temporal[0]), temporal[0]))

    def _frozen_domain_tag(self):
        """The mesh domain + spatial region tag from this view's ``.bind(...)`` coords, so a frozen field
        can map its nodal values onto the region (shared by :meth:`freeze` / :meth:`freeze_path`)."""
        cv = getattr(self, "_coord_vars", None)
        for _var in (cv or {}).values():
            if getattr(_var, "axis", "spatial") == "temporal":
                continue  # x/y/z share the spatial region tag; skip the time coordinate
            if getattr(_var, "_domain", None) is not None:
                return cv, _var._domain, getattr(_var, "tag", None)
        return cv, None, None

    def freeze(self, values) -> "VectorView":
        """Pin this VECTOR field's DOFs to the known nodal array ``values`` of shape ``(n_nodes, vec)`` --
        the vector analogue of :meth:`ScalarView.freeze`. The returned view (and its component/gradient
        views) give that KNOWN vector field at the quadrature points, so it conditions a coefficient while
        the weak form stays LINEAR in the live unknown -- e.g. a precomputed vector field (a velocity, a
        prior displacement) driving a coefficient. Coordinate bindings from ``.bind(x=, y=, z=)`` are
        preserved. See :class:`jno.trace.FrozenField`."""
        from . import FrozenField

        cv, domain, coord_tag = self._frozen_domain_tag()
        view = VectorView(FrozenField(_field_symbol(self._expr), values, domain=domain, coord_tag=coord_tag))
        return _coords_dispatch(view, (), dict(cv)) if cv else view

    def freeze_path(self, frames) -> "VectorView":
        """Like :meth:`freeze`, but the pinned VECTOR nodal values vary **per load step** of a
        ``domain(tau=...)`` march: ``frames`` has shape ``(n_load_steps, n_nodes, vec)`` and at step ``k``
        the field presents ``frames[k]`` at the quadrature points -- the vector analogue of
        :meth:`ScalarView.freeze_path` (e.g. a prescribed per-step field driving an eigenstrain / a
        one-way coupling). See :class:`jno.trace.LoadPathField`."""
        from . import LoadPathField

        cv, domain, coord_tag = self._frozen_domain_tag()
        view = VectorView(LoadPathField(_field_symbol(self._expr), frames, domain=domain, coord_tag=coord_tag))
        return _coords_dispatch(view, (), dict(cv)) if cv else view

    @property
    def complex(self) -> "ComplexVectorView":
        """Reinterpret this vector field as a **complex vector** ``[..., d, 2]`` (last axis =
        ``[re, im]``): ``.real`` / ``.imag`` then give the real / imaginary ``d``-vectors. The
        underlying Placeholder must carry that layout. See :class:`ComplexVectorView`."""
        return ComplexVectorView(self._expr)

    # docstring-from: jno.trace.views.ScalarView.integrate
    def integrate(self, *args, **kwargs) -> "VectorView":
        """Integrate the underlying field, keeping the view type.

        ``.integrate()`` (collocation / mesh quadrature over the field's points) returns the same kind
        of view. ``.integrate(fem)`` / ``.integrate(d)`` -- an integral over a solve or a domain, one
        number -- is handed through as the node it is: re-wrapped, it would carry the quadrature points'
        coordinate bindings into any form it is multiplied into.

        Args:
            *args: optionally the ``jno.fem`` problem or domain to integrate over (see
                :meth:`Placeholder.integrate`).
            **kwargs: passed to :meth:`Placeholder.integrate` (e.g. ``quadrature=``).

        Returns:
            The integral: a view of the same kind, or the plain node for ``integrate(fem)`` /
            ``integrate(d)``.
        """
        if args:
            return self._expr.integrate(*args, **kwargs)
        return self._rewrap(self._expr.integrate(**kwargs))

    @property
    def stop_gradient(self) -> "VectorView":
        """Block gradient flow component-wise, preserving the VectorView type."""
        return self._rewrap(self._expr.stop_gradient)

    # docstring-from: jno.trace.views.ScalarView.d
    def d(self, v, scheme: str | None = None) -> "VectorView":
        """``∂self/∂v`` — same view type.

        ``v`` may be a coordinate Variable (``∂self/∂x``) or a boundary/interface **normal** from
        ``domain.variable(tag, normals=True)``, in which case this is the normal derivative ``∂self/∂n``
        (the assembler resolves the flux ``∇self·n``). So an interface flux / material condition reads
        with the same ``.d`` as a plain derivative::

            n = domain.variable("interface_A_B", normals=True)
            kA * uA.d(n) - kB * uB.d(n)          # flux continuity across the interface

        ``v`` may also be a **vector of components** ``(c_x, c_y[, c_z])``: the directional derivative
        ``Σ c_i ∂self/∂x_i`` along the coordinates bound with ``.bind(x=.., y=..)``. With the components
        of a normal, ``ub.d((nx, ny))`` is ``∂u/∂n``; any other direction works the same way.

        For a vector, matrix or complex view the derivative is taken component-wise and the result is a
        view of the same kind.

        Args:
            v: a coordinate Variable, a normal from ``domain.variable(tag, normals=True)``, or a tuple of
                direction components ``(c_x, c_y[, c_z])``.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The derivative, as a view of the same kind.
        """
        if isinstance(v, (tuple, list)):
            return _directional(self, v, scheme)
        return self._rewrap(self._expr.d(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.d2
    def d2(self, v, scheme: str | None = None) -> "VectorView":
        """``∂²self/∂v²`` — the second derivative in one variable, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the coordinate Variable.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The second derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.d2(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.dd
    def dd(self, v, w=None, scheme: str | None = None) -> "VectorView":
        """Mixed second derivative ``∂²self/∂v∂w``, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the first coordinate Variable.
            w: the second; ``None`` means ``v`` again (``∂²/∂v²``).
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The mixed derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.dd(v, w, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.partials
    def partials(self, **named_vars):
        """Bind Variables to names for partial-derivative-by-attribute access.

        ``u.scalar.partials(x=x, y=y, t=t).x`` → ``ScalarView`` of ``∂u/∂x``;
        ``u.xy`` → ``∂²u/∂x∂y`` (up to 4th order; see :func:`_parse_partial_sequence`).
        ``u.t`` works the same as any other bound name — registration is
        purely lexical, no spatial-vs-temporal distinction.

        ``bind`` is the same method.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y, t=t``; an optional
                ``scheme=`` sets the derivative scheme every later ``.d`` / attribute derivative uses.

        Returns:
            The bound view (same kind), with attribute derivatives ``.x``, ``.xy``, ... available.
        """
        return _coords_dispatch(self, (), named_vars, positional_factory=NamedVectorView)

    bind = partials  # synonym

    def coords(self, *args):
        """Name a vector's components for attribute access::

            v.coords("x", "y")        # or v.coords(["x", "y"])

        returns a ``NamedVectorView`` whose components are reachable as ``.x``, ``.y``.
        To bind coordinates for derivatives use ``.bind(**vars)`` / ``.partials(**vars)``.

        Args:
            *args: the component names, as separate strings or one list.

        Returns:
            NamedVectorView: the same vector with named components.
        """
        return _coords_dispatch(self, args, {}, positional_factory=NamedVectorView)

    # -- component access --
    def _c(self, i: int) -> "ScalarView":
        # The node records the integer key `(..., i)`, which the FEM lowering pattern-matches (`u(region)[i]`
        # rollers, component gradients). Its value keeps the component axis, (…, 1), for every per-point field
        # (a network, a grid unknown, data): a bare (N,) broadcast against an (N, 1) coordinate to (N, N).
        # FE symbols keep the bare component the weak-form lowering reads -- see `_component_keeps_axis`.
        comp = ScalarView(self._expr[..., i])
        # Preserve the region binding so a bound view's component
        # (e.g. ``u.bind(x=xr, y=yr)[1]``) still carries ``_coord_vars`` — needed
        # for per-component (roller) Dirichlet and vector boundary terms.
        cv = getattr(self, "_coord_vars", None)
        if cv:
            return _with_scheme(comp.bind(**cv), getattr(self, "_bind_scheme", None))
        return comp

    def component(self, i: int) -> "ScalarView":
        """i-th component → ScalarView."""
        return self._c(i)

    def __getitem__(self, i: int) -> "ScalarView":
        """``v[i]`` and ``v[..., i]`` — i-th component (alias for :meth:`component`)."""
        if isinstance(i, tuple):
            if len(i) == 2 and i[0] is Ellipsis and isinstance(i[1], int):
                i = i[1]  # the explicit spelling of the same component
            else:
                raise TypeError(
                    f"{type(self).__name__}[{i!r}]: a vector view is indexed by one component, `v[i]` or "
                    "`v[..., i]`. Index the underlying expression for anything else."
                )
        return self._c(i)

    # -- differential operators --
    def _ops_coords(self, vars):
        """Coordinate Variables for a differential operator: the explicit ``vars`` if any, else the
        spatial coords bound via ``.bind(x=.., y=..)`` -- so ``u.bind(x=x, y=y).curl()`` (and ``.div()`` /
        ``.grad()``) need no re-passing. Only ``.bind(...)`` views carry ``_coord_vars``."""
        if vars:
            return vars
        cv = getattr(self, "_coord_vars", None)
        if not cv:
            raise TypeError(
                "div()/curl()/grad() need spatial coordinate Variables: pass them explicitly "
                "(e.g. u.curl(x, y)) or bind them first (u.bind(x=x, y=y).curl())."
            )
        return tuple(cv[n] for n in ("x", "y", "z") if n in cv)

    def div(self, *vars) -> "ScalarView":
        """Divergence ∑ ∂u_i/∂x_i → ScalarView.

        With no arguments, differentiates against the coordinates bound by ``.bind(x=.., y=..)``.
        Number of variables must equal the last dimension of the vector.

        Args:
            *vars: the coordinate Variables (``x, y[, z]``); none uses the coordinates bound with
                ``.bind(x=.., y=..)``.

        Returns:
            ScalarView: the divergence.
        """
        vars = self._ops_coords(vars)
        terms = [self._c(i).expr.d(v, scheme=_view_scheme(self)) for i, v in enumerate(vars)]
        total = terms[0]
        for t in terms[1:]:
            total = total + t
        return ScalarView(total)

    def curl(self, *vars):
        """Curl of the vector field.

        With no arguments, differentiates against the coordinates bound by ``.bind(x=.., y=..)``.
        2 variables (2-D) → ``ScalarView`` (∂u_y/∂x − ∂u_x/∂y).
        3 variables (3-D) → ``VectorView`` (the curl vector).

        Args:
            *vars: the coordinate Variables (``x, y[, z]``); none uses the coordinates bound with
                ``.bind(x=.., y=..)``.

        Returns:
            ScalarView | VectorView: the scalar curl in 2-D, the curl vector in 3-D.
        """
        vars = self._ops_coords(vars)
        if len(vars) == 2:
            x, y = vars
            return ScalarView(
                self._c(1).expr.d(x, scheme=_view_scheme(self)) - self._c(0).expr.d(y, scheme=_view_scheme(self))
            )
        if len(vars) == 3:
            x, y, z = vars
            cx = self._c(2).expr.d(y, scheme=_view_scheme(self)) - self._c(1).expr.d(z, scheme=_view_scheme(self))
            cy = self._c(0).expr.d(z, scheme=_view_scheme(self)) - self._c(2).expr.d(x, scheme=_view_scheme(self))
            cz = self._c(1).expr.d(x, scheme=_view_scheme(self)) - self._c(0).expr.d(y, scheme=_view_scheme(self))
            # Stack the three scalar components onto a NEW last axis (like ``jacobian``), not ``concat``
            # (concatenate-on-last): for an FEM test function each component is per-DOF ``(n_quad, n_dof)``,
            # which concat would merge into ``(n_quad, 3·n_dof)``; stacking gives the correct
            # ``(n_quad, n_dof, 3)`` vector. A per-point field's components keep their axis, ``(n, 1)`` (see
            # ``_component_keeps_axis``): that axis goes before stacking, or the curl is ``(n, 1, 3)`` and a
            # product with an ``(n, 3)`` field broadcasts to ``(n, n, 3)``.
            from . import _component_keeps_axis

            if _component_keeps_axis(self._expr):
                fn = lambda *cs: jnp.stack([c[..., 0] for c in cs], axis=-1)  # noqa: E731
            else:
                fn = lambda *cs: jnp.stack(cs, axis=-1)  # noqa: E731
            return VectorView(FunctionCall(fn, [cx, cy, cz], "stack"))
        raise ValueError("curl requires 2 or 3 spatial variables")

    # -- reductions / pairwise --
    def norm(self, space: "str | None" = None, **opts):
        """Euclidean norm ``sqrt(∑ u_i²)`` per point → ScalarView; with a ``space``, the function-space norm of
        the field, a scalar built on that pointwise norm: ``(∫ |u|² dx)^(1/2)`` for ``"L2"``, the sum of the
        components' squared norms for a Sobolev space such as ``"H-1"``.

        Args:
            space: ``None`` for the pointwise norm, or a space name (``"l2"``, ``"L2"``, ``"L1"``, ``"Linf"``,
                ``"H1"``, ``"H-1"``, ``"H^s"``).
            **opts: the options of the function-space norm, as for a scalar field: ``bc``, ``scale``,
                ``method``, ``solver``, ``precond``.

        Returns:
            ScalarView: the norm per point, or a scalar ``Norm`` node.
        """
        if space is not None:
            return Placeholder.norm(self._expr, space, **opts)
        return ScalarView(FunctionCall(lambda x: jnp.linalg.norm(x, axis=-1), [self._expr], "norm", True))

    def dot(self, other) -> "ScalarView":
        """Dot product ``u·v`` → ScalarView.

        Args:
            other: a vector of the same length (a view, Placeholder or array).

        Returns:
            ScalarView: ``Σ_i u_i v_i``.
        """
        product = self._expr * _unwrap(other)
        return ScalarView(FunctionCall(lambda x: jnp.sum(x, axis=-1), [product], "dot", True))

    def cross(self, other) -> "VectorView":
        """Cross product ``u×v`` (3-D only) → VectorView.

        Args:
            other: a 3-vector (a view, Placeholder or array).

        Returns:
            VectorView: the cross product.
        """
        return VectorView(FunctionCall(lambda a, b: jnp.cross(a, b), [self._expr, _unwrap(other)], "cross"))

    def normalize(self) -> "VectorView":
        """Unit vector ``u / (||u|| + ε)`` → VectorView."""
        return VectorView(
            FunctionCall(
                lambda x: x / (jnp.linalg.norm(x, axis=-1, keepdims=True) + 1e-8),
                [self._expr],
                "normalize",
            )
        )

    def outer(self, other) -> "MatrixView":
        """Outer product ``v ⊗ w`` → ``[..., n, m]`` MatrixView.

        Args:
            other: the second vector, length ``m``.

        Returns:
            MatrixView: ``M[..., i, j] = v_i w_j``.
        """
        return MatrixView(
            FunctionCall(
                lambda a, b: a[..., :, jnp.newaxis] * b[..., jnp.newaxis, :],
                [self._expr, _unwrap(other)],
                "outer",
            )
        )

    def jacobian(self, *vars) -> "MatrixView":
        """Full Jacobian ``∂u_i/∂x_j`` of this vector field → MatrixView.

        Stacks ``self._expr.d(v)`` for each variable along a new last axis,
        so for an ``[..., n]`` vector and ``m`` variables the result is
        ``[..., n, m]`` with ``J[..., i, j] = ∂u_i/∂x_j``. With no arguments, uses the
        coordinates bound by ``.bind(x=.., y=..)``.

        Args:
            *vars: the coordinate Variables (``x, y[, z]``); none uses the coordinates bound with
                ``.bind(x=.., y=..)``.

        Returns:
            MatrixView: the Jacobian, ``[..., n, m]``.
        """
        vars = self._ops_coords(vars)
        cols = [self._expr.d(v, scheme=_view_scheme(self)) for v in vars]
        return MatrixView(
            FunctionCall(
                lambda *cs: jnp.stack(cs, axis=-1),
                cols,
                "jacobian",
            )
        )

    def grad(self, *vars) -> "MatrixView":
        """Spatial gradient of a vector field, i.e. its Jacobian ``∂u_i/∂x_j`` → MatrixView.

        The same as :meth:`jacobian`, named so that ``vec.grad(x, y)`` mirrors the scalar
        ``u.grad(x, y) → VectorView`` pattern in dimension.

        Args:
            *vars: the coordinate Variables (``x, y[, z]``); none uses the coordinates bound with
                ``.bind(x=.., y=..)``.

        Returns:
            MatrixView: the Jacobian, ``[..., n, m]``.
        """
        return self.jacobian(*vars)

    def laplacian(self, *vars, scheme: str | None = None) -> "VectorView":
        """Component-wise Laplacian ``Σ_j ∂²u_i/∂x_j²`` → VectorView. With no arguments, uses the
        coordinates bound by ``.bind(x=.., y=..)``; finite differences by default for a nodal field.

        Args:
            *vars: the coordinate Variables (``x, y[, z]``); none uses the coordinates bound with
                ``.bind(x=.., y=..)``.
            scheme: the derivative scheme; ``None`` uses the binding's scheme, else finite differences
                for a nodal field and automatic differentiation otherwise.

        Returns:
            VectorView: the component-wise Laplacian.
        """
        vars = self._ops_coords(vars)
        return self._rewrap(self._expr.laplacian(*vars, scheme=_view_scheme(self, scheme)))

    # -- arithmetic — all paths go through _rewrap so subclasses keep state --
    def __add__(self, other):
        return self._rewrap(self._expr + _unwrap(other), other=other)

    def __radd__(self, other):
        return self._rewrap(_unwrap(other) + self._expr, other=other)

    def __sub__(self, other):
        return self._rewrap(self._expr - _unwrap(other), other=other)

    def __rsub__(self, other):
        return self._rewrap(_unwrap(other) - self._expr, other=other)

    def __neg__(self):
        return self._rewrap(-self._expr)

    def __pos__(self):
        """``+expr`` is the identity, as it is for a Python number: returns ``self`` unchanged.

        Defined so a term list can write a signed source symmetrically -- ``[-r, -r, +r, +r]`` reads as
        stoichiometry, and without this the ``+r`` legs raise ``TypeError`` while the ``-r`` legs work.
        Returns ``self`` rather than a ``1 * expr`` node, so it costs nothing in the graph."""
        return self

    def __mul__(self, other):
        return self._rewrap(self._expr * _unwrap(other), other=other)

    def __rmul__(self, other):
        return self._rewrap(_unwrap(other) * self._expr, other=other)

    def __truediv__(self, other):
        return self._rewrap(self._expr / _unwrap(other), other=other)

    def __rtruediv__(self, other):
        return self._rewrap(_unwrap(other) / self._expr, other=other)

    def __pow__(self, n):
        return self._rewrap(self._expr ** _unwrap(n))

    def __matmul__(self, other):
        """``v @ A`` (row-vec times matrix) → VectorView; ``v @ w`` → Placeholder dot."""
        if isinstance(other, MatrixView):
            return VectorView(
                FunctionCall(
                    lambda v, A: _matmul(v[..., jnp.newaxis, :], A)[..., 0, :],
                    [self._expr, other._expr],
                    "vecmat",
                )
            )
        return FunctionCall(_matmul, [self._expr, _unwrap(other)], "dot")


# ---------------------------------------------------------------------------
# ComplexView
# ---------------------------------------------------------------------------


class ComplexView(_DelegatesToPlaceholder):
    """Semantic view of a Placeholder as a complex field, last dim = 2 = [re, im].

    For native JAX ``complex64`` Placeholders, use ``placeholder.real`` /
    ``.imag`` directly (added to :class:`Placeholder`).

    Args:
        expr: the Placeholder the view wraps.
    """

    def __init__(self, expr: Placeholder) -> None:
        self._expr = expr

    # docstring-from: jno.trace.views.ScalarView.expr
    @property
    def expr(self) -> Placeholder:
        """The underlying Placeholder — pass this to ``jno.np`` functions."""
        return self._expr

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_expr"), name)

    def _rewrap(self, new_expr, other=None) -> "ComplexView":
        """Wrap ``new_expr`` in the same view subclass as ``self``."""
        return ComplexView(new_expr)

    # docstring-from: jno.trace.views.ScalarView.integrate
    def integrate(self, *args, **kwargs) -> "ComplexView":
        """Integrate the underlying field, keeping the view type.

        ``.integrate()`` (collocation / mesh quadrature over the field's points) returns the same kind
        of view. ``.integrate(fem)`` / ``.integrate(d)`` -- an integral over a solve or a domain, one
        number -- is handed through as the node it is: re-wrapped, it would carry the quadrature points'
        coordinate bindings into any form it is multiplied into.

        Args:
            *args: optionally the ``jno.fem`` problem or domain to integrate over (see
                :meth:`Placeholder.integrate`).
            **kwargs: passed to :meth:`Placeholder.integrate` (e.g. ``quadrature=``).

        Returns:
            The integral: a view of the same kind, or the plain node for ``integrate(fem)`` /
            ``integrate(d)``.
        """
        return self._rewrap(self._expr.integrate(*args, **kwargs))

    @property
    def stop_gradient(self) -> "ComplexView":
        """Block gradient flow through the [re, im] pair, preserving ComplexView."""
        return self._rewrap(self._expr.stop_gradient)

    # docstring-from: jno.trace.views.ScalarView.d
    def d(self, v, scheme: str | None = None) -> "ComplexView":
        """``∂self/∂v`` — same view type.

        ``v`` may be a coordinate Variable (``∂self/∂x``) or a boundary/interface **normal** from
        ``domain.variable(tag, normals=True)``, in which case this is the normal derivative ``∂self/∂n``
        (the assembler resolves the flux ``∇self·n``). So an interface flux / material condition reads
        with the same ``.d`` as a plain derivative::

            n = domain.variable("interface_A_B", normals=True)
            kA * uA.d(n) - kB * uB.d(n)          # flux continuity across the interface

        ``v`` may also be a **vector of components** ``(c_x, c_y[, c_z])``: the directional derivative
        ``Σ c_i ∂self/∂x_i`` along the coordinates bound with ``.bind(x=.., y=..)``. With the components
        of a normal, ``ub.d((nx, ny))`` is ``∂u/∂n``; any other direction works the same way.

        For a vector, matrix or complex view the derivative is taken component-wise and the result is a
        view of the same kind.

        Args:
            v: a coordinate Variable, a normal from ``domain.variable(tag, normals=True)``, or a tuple of
                direction components ``(c_x, c_y[, c_z])``.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The derivative, as a view of the same kind.
        """
        if isinstance(v, (tuple, list)):  # a direction (c_x, c_y[, c_z]): Σ c_i ∂/∂x_i
            return _directional(self, v, scheme)
        return self._rewrap(self._expr.d(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.d2
    def d2(self, v, scheme: str | None = None) -> "ComplexView":
        """``∂²self/∂v²`` — the second derivative in one variable, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the coordinate Variable.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The second derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.d2(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.dd
    def dd(self, v, w=None, scheme: str | None = None) -> "ComplexView":
        """Mixed second derivative ``∂²self/∂v∂w``, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the first coordinate Variable.
            w: the second; ``None`` means ``v`` again (``∂²/∂v²``).
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The mixed derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.dd(v, w, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.partials
    def partials(self, **named_vars):
        """Bind Variables to names for partial-derivative-by-attribute access.

        ``u.scalar.partials(x=x, y=y, t=t).x`` → ``ScalarView`` of ``∂u/∂x``;
        ``u.xy`` → ``∂²u/∂x∂y`` (up to 4th order; see :func:`_parse_partial_sequence`).
        ``u.t`` works the same as any other bound name — registration is
        purely lexical, no spatial-vs-temporal distinction.

        ``bind`` is the same method.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y, t=t``; an optional
                ``scheme=`` sets the derivative scheme every later ``.d`` / attribute derivative uses.

        Returns:
            The bound view (same kind), with attribute derivatives ``.x``, ``.xy``, ... available.
        """
        return _coords_dispatch(self, (), named_vars)

    bind = partials  # synonym

    @property
    def real(self) -> "ScalarView":
        """Real part ``expr[..., 0]`` → ScalarView."""
        return ScalarView(self._expr[..., 0])

    @property
    def imag(self) -> "ScalarView":
        """Imaginary part ``expr[..., 1]`` → ScalarView."""
        return ScalarView(self._expr[..., 1])

    @property
    def abs(self) -> "ScalarView":
        """Modulus ``sqrt(re² + im²)`` → ScalarView."""
        return ScalarView(FunctionCall(lambda x: jnp.linalg.norm(x, axis=-1), [self._expr], "cabs", True))

    @property
    def angle(self) -> "ScalarView":
        """Phase angle ``arctan2(im, re)`` → ScalarView."""
        return ScalarView(
            FunctionCall(
                lambda x: jnp.arctan2(x[..., 1], x[..., 0]),
                [self._expr],
                "angle",
                True,
            )
        )

    @property
    def conj(self) -> "ComplexView":
        """Complex conjugate ``[re, -im]`` → ComplexView."""
        return ComplexView(concat([self._expr[..., 0], -self._expr[..., 1]]))

    def to_native(self) -> Placeholder:
        """Convert split ``[re, im]`` → native JAX complex64 Placeholder."""
        return FunctionCall(lambda x: x[..., 0] + 1j * x[..., 1], [self._expr], "to_native")

    def mul(self, other) -> "ComplexView":
        """Complex multiplication ``(a+bi)(c+di) = (ac-bd) + (ad+bc)i``.

        Args:
            other: a complex view, or a real expression (treated as its real part).

        Returns:
            ComplexView: the product.
        """
        o = other if isinstance(other, ComplexView) else ComplexView(_unwrap(other))
        re = self.real.expr * o.real.expr - self.imag.expr * o.imag.expr
        im = self.real.expr * o.imag.expr + self.imag.expr * o.real.expr
        return ComplexView(concat([re, im]))

    # -- elementwise (scalar) arithmetic; for complex product use .mul --
    def __add__(self, other):
        return self._rewrap(self._expr + _unwrap(other), other=other)

    def __radd__(self, other):
        return self._rewrap(_unwrap(other) + self._expr, other=other)

    def __sub__(self, other):
        return self._rewrap(self._expr - _unwrap(other), other=other)

    def __rsub__(self, other):
        return self._rewrap(_unwrap(other) - self._expr, other=other)

    def __neg__(self):
        return self._rewrap(-self._expr)

    def __pos__(self):
        """``+expr`` is the identity, as it is for a Python number: returns ``self`` unchanged.

        Defined so a term list can write a signed source symmetrically -- ``[-r, -r, +r, +r]`` reads as
        stoichiometry, and without this the ``+r`` legs raise ``TypeError`` while the ``-r`` legs work.
        Returns ``self`` rather than a ``1 * expr`` node, so it costs nothing in the graph."""
        return self

    def __mul__(self, other):
        return self._rewrap(self._expr * _unwrap(other), other=other)

    def __rmul__(self, other):
        return self._rewrap(_unwrap(other) * self._expr, other=other)

    def __truediv__(self, other):
        return self._rewrap(self._expr / _unwrap(other), other=other)

    def __rtruediv__(self, other):
        return self._rewrap(_unwrap(other) / self._expr, other=other)

    def __pow__(self, n):
        return self._rewrap(self._expr ** _unwrap(n))


# ---------------------------------------------------------------------------
# ComplexVectorView
# ---------------------------------------------------------------------------


class ComplexVectorView(_DelegatesToPlaceholder):
    r"""Semantic view of a Placeholder as a **complex vector** field, shape ``[..., d, 2]`` (``d``
    vector components; last axis ``= 2 = [re, im]``). Reached via ``placeholder.vector.complex``.

    ``.real`` / ``.imag`` return the real and imaginary parts as :class:`VectorView`\s (each a real
    ``d``-vector), so ``E.real.dot(n)`` / ``E.imag.div(x, y)`` work. Complex algebra (``.mul``,
    ``.conj``) is componentwise (Hadamard) over the vector; ``.mul`` against a complex *scalar*
    (:class:`ComplexView`) broadcasts. Mirrors :class:`ComplexView`, but each part is a vector. The
    natural FEM realisation is two coupled real vector fields ``(E_r, E_i)``.

    Args:
        expr: the Placeholder the view wraps.
    """

    def __init__(self, expr: Placeholder) -> None:
        self._expr = expr

    # docstring-from: jno.trace.views.ScalarView.expr
    @property
    def expr(self) -> Placeholder:
        """The underlying Placeholder — pass this to ``jno.np`` functions."""
        return self._expr

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_expr"), name)

    def _rewrap(self, new_expr, other=None) -> "ComplexVectorView":
        return ComplexVectorView(new_expr)

    @staticmethod
    def _pack(re_expr, im_expr) -> Placeholder:
        """Rebuild the ``[..., d, 2]`` layout from real/imag vector parts (new last axis = [re, im])."""
        return FunctionCall(lambda a, b: jnp.stack([a, b], axis=-1), [re_expr, im_expr], "cvpack")

    @property
    def real(self) -> "VectorView":
        """Real part ``expr[..., 0]`` (a real ``d``-vector) → VectorView."""
        return VectorView(_pair_part(self._expr, 0))

    @property
    def imag(self) -> "VectorView":
        """Imaginary part ``expr[..., 1]`` (a real ``d``-vector) → VectorView."""
        return VectorView(_pair_part(self._expr, 1))

    @property
    def conj(self) -> "ComplexVectorView":
        """Complex conjugate ``[re, -im]`` (componentwise) → ComplexVectorView."""
        return ComplexVectorView(self._pack(self.real.expr, -self.imag.expr))

    def mul(self, other) -> "ComplexVectorView":
        """Componentwise complex product ``(a+bi)(c+di)=(ac-bd)+(ad+bc)i``. A real ``other`` scales
        both parts; a :class:`ComplexView` (complex scalar) broadcasts against the vector."""
        if not isinstance(other, (ComplexView, ComplexVectorView)):
            return self._rewrap(self._expr * _unwrap(other))
        re = self.real.expr * other.real.expr - self.imag.expr * other.imag.expr
        im = self.real.expr * other.imag.expr + self.imag.expr * other.real.expr
        return ComplexVectorView(self._pack(re, im))

    @property
    def abs(self) -> "VectorView":
        """Per-component modulus ``sqrt(re² + im²)`` → VectorView."""
        return VectorView(FunctionCall(lambda x: jnp.sqrt(x[..., 0] ** 2 + x[..., 1] ** 2), [self._expr], "cvabs"))

    @property
    def stop_gradient(self) -> "ComplexVectorView":
        """The same complex vector with gradients stopped (``jax.lax.stop_gradient``)."""
        return self._rewrap(self._expr.stop_gradient)

    # docstring-from: jno.trace.views.ScalarView.integrate
    def integrate(self, *args, **kwargs) -> "ComplexVectorView":
        """Integrate the underlying field, keeping the view type.

        ``.integrate()`` (collocation / mesh quadrature over the field's points) returns the same kind
        of view. ``.integrate(fem)`` / ``.integrate(d)`` -- an integral over a solve or a domain, one
        number -- is handed through as the node it is: re-wrapped, it would carry the quadrature points'
        coordinate bindings into any form it is multiplied into.

        Args:
            *args: optionally the ``jno.fem`` problem or domain to integrate over (see
                :meth:`Placeholder.integrate`).
            **kwargs: passed to :meth:`Placeholder.integrate` (e.g. ``quadrature=``).

        Returns:
            The integral: a view of the same kind, or the plain node for ``integrate(fem)`` /
            ``integrate(d)``.
        """
        return self._rewrap(self._expr.integrate(*args, **kwargs))

    # docstring-from: jno.trace.views.ScalarView.d
    def d(self, v, scheme: str | None = None) -> "ComplexVectorView":
        """``∂self/∂v`` — same view type.

        ``v`` may be a coordinate Variable (``∂self/∂x``) or a boundary/interface **normal** from
        ``domain.variable(tag, normals=True)``, in which case this is the normal derivative ``∂self/∂n``
        (the assembler resolves the flux ``∇self·n``). So an interface flux / material condition reads
        with the same ``.d`` as a plain derivative::

            n = domain.variable("interface_A_B", normals=True)
            kA * uA.d(n) - kB * uB.d(n)          # flux continuity across the interface

        ``v`` may also be a **vector of components** ``(c_x, c_y[, c_z])``: the directional derivative
        ``Σ c_i ∂self/∂x_i`` along the coordinates bound with ``.bind(x=.., y=..)``. With the components
        of a normal, ``ub.d((nx, ny))`` is ``∂u/∂n``; any other direction works the same way.

        For a vector, matrix or complex view the derivative is taken component-wise and the result is a
        view of the same kind.

        Args:
            v: a coordinate Variable, a normal from ``domain.variable(tag, normals=True)``, or a tuple of
                direction components ``(c_x, c_y[, c_z])``.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The derivative, as a view of the same kind.
        """
        if isinstance(v, (tuple, list)):  # a direction (c_x, c_y[, c_z]): Σ c_i ∂/∂x_i
            return _directional(self, v, scheme)
        return self._rewrap(self._expr.d(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.partials
    def partials(self, **named_vars):
        """Bind Variables to names for partial-derivative-by-attribute access.

        ``u.scalar.partials(x=x, y=y, t=t).x`` → ``ScalarView`` of ``∂u/∂x``;
        ``u.xy`` → ``∂²u/∂x∂y`` (up to 4th order; see :func:`_parse_partial_sequence`).
        ``u.t`` works the same as any other bound name — registration is
        purely lexical, no spatial-vs-temporal distinction.

        ``bind`` is the same method.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y, t=t``; an optional
                ``scheme=`` sets the derivative scheme every later ``.d`` / attribute derivative uses.

        Returns:
            The bound view (same kind), with attribute derivatives ``.x``, ``.xy``, ... available.
        """
        return _coords_dispatch(self, (), named_vars)

    bind = partials

    def to_native(self) -> Placeholder:
        """Convert split ``[..., d, 2]`` → native complex ``[..., d]``."""
        return FunctionCall(lambda x: x[..., 0] + 1j * x[..., 1], [self._expr], "to_native")

    # elementwise (scalar) arithmetic; for the complex product use .mul — mirrors ComplexView
    def __add__(self, other):
        return self._rewrap(self._expr + _unwrap(other), other=other)

    def __radd__(self, other):
        return self._rewrap(_unwrap(other) + self._expr, other=other)

    def __sub__(self, other):
        return self._rewrap(self._expr - _unwrap(other), other=other)

    def __rsub__(self, other):
        return self._rewrap(_unwrap(other) - self._expr, other=other)

    def __neg__(self):
        return self._rewrap(-self._expr)

    def __pos__(self):
        """``+expr`` is the identity, as it is for a Python number: returns ``self`` unchanged.

        Defined so a term list can write a signed source symmetrically -- ``[-r, -r, +r, +r]`` reads as
        stoichiometry, and without this the ``+r`` legs raise ``TypeError`` while the ``-r`` legs work.
        Returns ``self`` rather than a ``1 * expr`` node, so it costs nothing in the graph."""
        return self

    def __mul__(self, other):
        return self._rewrap(self._expr * _unwrap(other), other=other)

    def __rmul__(self, other):
        return self._rewrap(_unwrap(other) * self._expr, other=other)


# ---------------------------------------------------------------------------
# ComplexPair — complex as two SEPARATE real parts (FEM-friendly)
# ---------------------------------------------------------------------------


def _is_complex_pair(o) -> bool:
    return isinstance(o, ComplexPair)


def _radd(a, b):
    """``a + b`` with ``None`` standing for an identically-zero part."""
    if a is None:
        return b
    if b is None:
        return a
    return a + b


def _rsub(a, b):
    if a is None and b is None:
        return None
    if a is None:
        return -b
    if b is None:
        return a
    return a - b


def _rmul(a, b):
    if a is None or b is None:
        return None
    return a * b


def _as_pair(o):
    """Coerce ``o`` to a :class:`ComplexPair` (``NotImplemented`` if not possible).

    A Python ``complex`` becomes its ``(real, imag)`` constants; a real expression/number becomes ``(o, 0)``. An
    expression that CONTAINS a complex constant -- ``1j * w * d.sigma`` is built left to right, so the ``1j``
    meets the real coefficient before it meets the pair -- is split into its real and imaginary parts
    (:func:`_split_complex`) rather than treated as real, which would drop or mangle the imaginary part."""
    if isinstance(o, ComplexPair):
        return o
    if isinstance(o, complex):
        return ComplexPair(o.real if o.real != 0 else None, o.imag if o.imag != 0 else None)
    if isinstance(o, (int, float)):
        return ComplexPair(o, None)
    if isinstance(o, (np.ndarray, np.generic, jax.Array)):
        # a constant array (or numpy scalar of any width): real stays a real constant, complex splits into parts
        if jnp.iscomplexobj(o):
            return ComplexPair(jnp.real(o), jnp.imag(o))
        return ComplexPair(o, None)
    if isinstance(o, (Placeholder, ScalarView, VectorView)):
        split = _split_complex(o)
        return ComplexPair(o, None) if split is None else ComplexPair(*split)
    return NotImplemented


def _split_complex(o):
    """``(re, im)`` of an expression that contains complex constants (``None`` for a zero part), or ``None``
    when it contains none. Distributes over ``+ - * /``; a complex constant inside any other operation (a
    function call, a power of a complex value) raises: its real and imaginary parts are not separable here."""
    from . import BinaryOp, Literal

    def has_complex(e):
        e = e._expr if isinstance(e, _VIEW_TYPES) else e
        if isinstance(e, Literal):
            try:
                return bool(jnp.iscomplexobj(jnp.asarray(e.value)))
            except Exception:  # noqa: BLE001
                return False
        if isinstance(e, BinaryOp):
            return has_complex(e.left) or has_complex(e.right)
        if isinstance(e, Placeholder):
            return any(has_complex(v) for v in getattr(e, "args", []) or [] if isinstance(v, Placeholder))
        return isinstance(e, complex)

    if not has_complex(o):
        return None

    def add(a, b):
        return b if a is None else a if b is None else a + b

    def sub(a, b):
        return (None if b is None else -b) if a is None else a if b is None else a - b

    def mul(a, b):
        return None if a is None or b is None else a * b

    def parts(e):
        e = e._expr if isinstance(e, _VIEW_TYPES) else e
        if isinstance(e, complex):
            return (e.real or None, e.imag or None)
        if isinstance(e, Literal):
            v = jnp.asarray(e.value)
            if jnp.iscomplexobj(v):
                re, im = jnp.real(v), jnp.imag(v)
                return (Literal(re) if bool(jnp.any(re != 0)) else None, Literal(im) if bool(jnp.any(im != 0)) else None)
            return (e, None)
        if isinstance(e, BinaryOp) and has_complex(e):
            (ar, ai), (br, bi) = parts(e.left), parts(e.right)
            if e.op == "+":
                return add(ar, br), add(ai, bi)
            if e.op == "-":
                return sub(ar, br), sub(ai, bi)
            if e.op == "*":
                return sub(mul(ar, br), mul(ai, bi)), add(mul(ar, bi), mul(ai, br))
            if e.op == "/":
                if bi is None:
                    return (None if ar is None else ar / br, None if ai is None else ai / br)
                den = add(mul(br, br), mul(bi, bi))
                re, im = add(mul(ar, br), mul(ai, bi)), sub(mul(ai, br), mul(ar, bi))
                return (None if re is None else re / den, None if im is None else im / den)
            raise NotImplementedError(f"a complex constant inside '{e.op}' cannot be split into real and imaginary parts.")
        if has_complex(e):
            raise NotImplementedError(
                f"a complex constant inside {type(e).__name__} cannot be split into real and imaginary parts; "
                "write the complex factor outside the function (e.g. 1j * w * f(x), not f(1j * x))."
            )
        return (e, None)

    return parts(o)


def _complex_times_real(real_view, c: complex) -> "ComplexPair":
    """``c * (real field)`` → a :class:`ComplexPair` (``1j·field`` → ``(0, field)``)."""

    def scale(coeff):
        if coeff == 0:
            return None
        if coeff == 1:
            return real_view
        return coeff * real_view

    return ComplexPair(scale(c.real), scale(c.imag))


class ComplexPair:
    """A complex quantity held as two **separate** real parts ``(re, im)``.

    Unlike :class:`ComplexView` (which packs ``[re, im]`` into one Placeholder's
    last axis), each part here is an independent expression — the FEM-friendly
    representation of a complex field built from two real ``d.unknown()`` fields::

        E = Er.bind(x=x, y=y) + 1j * Ei.bind(x=x, y=y)      # -> ComplexPair

    ``1j`` is just the imaginary unit; the tracer carries the real and imaginary
    parts through every operation (``*`` is the complex product, ``.conj``, ``.x``,
    ``[i]`` map over both). ``.real`` / ``.imag`` hand back the two parts as the
    user's own real fields, so a complex weak form's ``.real`` lowers directly onto
    the coupled (multifield) real system that ``jno.fem`` already assembles — no
    separate complex machinery. A ``None`` part means "identically zero"."""

    __slots__ = ("_re", "_im")

    # Duck-typed marker for Placeholder._wrap: a pair holds TWO expressions, so it cannot be wrapped
    # as one operand -- the Placeholder-side binary op must yield to ComplexPair's reflected op, which
    # distributes over (re, im). Without this, `parameter * pair` died in jnp.asarray(ComplexPair)
    # INSIDE Placeholder.__mul__, so Python never consulted the pair at all.
    _is_complex_pair = True
    __array_ufunc__ = None  # ndarray + pair defers to the pair reflected op, not an object array of pairs

    def __init__(self, re, im=None):
        self._re = re
        self._im = im

    # -- accessors --
    @property
    def real(self):
        """The real part."""
        return self._re

    @property
    def imag(self):
        """The imaginary part (``0.0`` for a pair built from a real value)."""
        return self._im if self._im is not None else 0.0

    def initialize(self, value) -> "ComplexPair":
        """The complex field's starting value or initial state (see ``TrialFunction.initialize``): a complex
        number, a complex nodal array, or a formula (a complex constant in it is split into its real and
        imaginary parts). Sets both real fields of a ``d.unknown(complex=True)`` field."""
        if isinstance(value, (Placeholder, ScalarView, VectorView, ComplexPair)):
            p = _as_pair(value)
            re, im = p._re, p._im
        else:
            v = jnp.asarray(value)
            re, im = jnp.real(v), jnp.imag(v)
        for part, val in ((self._re, re), (self._im, im)):
            field = part._expr if isinstance(part, (ScalarView, VectorView)) else part
            if not hasattr(field, "initialize"):
                raise TypeError(
                    "initialize: only a field from d.unknown(complex=True) has a starting value; this complex "
                    f"quantity's part is a {type(field).__name__}."
                )
            field.initialize(0.0 if val is None else val)
        return self

    def __call__(self, *args, **kw) -> "ComplexPair":
        """``A(x, y)``: both parts bound to the coordinates (e.g. a Dirichlet value on a tag)."""
        return ComplexPair(
            None if self._re is None else self._re(*args, **kw), None if self._im is None else self._im(*args, **kw)
        )

    def __abs__(self):
        """``abs(A)``: the modulus sqrt(Re^2 + Im^2). ``abs(A)**2`` is exactly Re^2 + Im^2 (no square root, so its
        derivative stays finite where A = 0 -- the Joule heat sigma w^2 |A|^2 / 2 of a field that vanishes on an
        axis)."""
        from . import FunctionCall

        sq = None
        for p in (self._re, self._im):
            if p is not None:
                sq = p * p if sq is None else sq + p * p
        if sq is None:
            return 0.0
        return _Modulus(FunctionCall(jnp.sqrt, [_unwrap(sq)], name="abs"), sq)

    @property
    def conj(self) -> "ComplexPair":
        """The complex conjugate, ``re - i·im``."""
        return ComplexPair(self._re, None if self._im is None else -self._im)

    # -- field-like passthroughs (map over both parts) --
    def _map(self, fn) -> "ComplexPair":
        return ComplexPair(fn(self._re), None if self._im is None else fn(self._im))

    @property
    def x(self) -> "ComplexPair":
        """``∂/∂x`` of both parts (``x`` must be a bound coordinate name)."""
        return self._map(lambda p: p.x)

    @property
    def y(self) -> "ComplexPair":
        """``∂/∂y`` of both parts (``y`` must be a bound coordinate name)."""
        return self._map(lambda p: p.y)

    @property
    def z(self) -> "ComplexPair":
        """``∂/∂z`` of both parts (``z`` must be a bound coordinate name)."""
        return self._map(lambda p: p.z)

    @property
    def t(self) -> "ComplexPair":
        """``∂/∂t`` of both parts (``t`` must be a bound coordinate name)."""
        return self._map(lambda p: p.t)

    def __getitem__(self, i) -> "ComplexPair":
        return self._map(lambda p: p[i])

    def bind(self, **kw) -> "ComplexPair":
        """Bind named coordinate Variables on both parts (``partials`` is the same method).

        Args:
            **kw: coordinate name to Variable, e.g. ``x=x, y=y``.

        Returns:
            ComplexPair: the bound pair.
        """
        return self._map(lambda p: p.bind(**kw))

    def test(self) -> "ComplexPair":
        """The test function of a complex unknown (``domain.unknown(..., complex=True)``): the pair of the
        real and imaginary parts' test functions."""
        return self._map(lambda p: p.test())

    partials = bind

    def d(self, v, **kw) -> "ComplexPair":
        """``∂self/∂v`` of both parts, or a directional derivative.

        Args:
            v: a coordinate Variable, or direction components ``(c_x, c_y[, c_z])`` for ``Σ c_i ∂/∂x_i``.
            **kw: passed to the parts' ``.d`` (e.g. ``scheme=``).

        Returns:
            ComplexPair: the derivative.
        """
        if isinstance(v, (tuple, list)):  # a direction (c_x, c_y[, c_z]): Σ c_i ∂/∂x_i
            return _directional(self, v, kw.get("scheme", "automatic_differentiation"))
        return self._map(lambda p: p.d(v, **kw))

    def dot(self, other) -> "ComplexPair":
        """Complex dot ``∑_i self_i · other_i`` of two complex vectors → complex scalar.

        Args:
            other: a complex vector (a pair, or a real vector).

        Returns:
            ComplexPair: the complex scalar.
        """
        o = _as_pair(other)
        if o is NotImplemented:
            return NotImplemented
        rr = self._re.dot(o._re) if (self._re is not None and o._re is not None) else None
        ii = self._im.dot(o._im) if (self._im is not None and o._im is not None) else None
        ri = self._re.dot(o._im) if (self._re is not None and o._im is not None) else None
        ir = self._im.dot(o._re) if (self._im is not None and o._re is not None) else None
        return ComplexPair(_rsub(rr, ii), _radd(ri, ir))

    # -- complex algebra --
    def __add__(self, other) -> "ComplexPair":
        o = _as_pair(other)
        if o is NotImplemented:
            return NotImplemented
        return ComplexPair(_radd(self._re, o._re), _radd(self._im, o._im))

    __radd__ = __add__

    def __sub__(self, other) -> "ComplexPair":
        o = _as_pair(other)
        if o is NotImplemented:
            return NotImplemented
        return ComplexPair(_rsub(self._re, o._re), _rsub(self._im, o._im))

    def __rsub__(self, other) -> "ComplexPair":
        o = _as_pair(other)
        if o is NotImplemented:
            return NotImplemented
        return ComplexPair(_rsub(o._re, self._re), _rsub(o._im, self._im))

    def __neg__(self) -> "ComplexPair":
        return ComplexPair(-self._re, None if self._im is None else -self._im)

    def __pos__(self) -> "ComplexPair":
        """``+expr`` is the identity, as it is for a Python number: returns ``self`` unchanged.

        Defined so a term list can write a signed source symmetrically -- ``[-r, -r, +r, +r]`` reads as
        stoichiometry, and without this the ``+r`` legs raise ``TypeError`` while the ``-r`` legs work.
        Returns ``self`` rather than a ``1 * expr`` node, so it costs nothing in the graph."""
        return self

    def __mul__(self, other) -> "ComplexPair":
        o = _as_pair(other)
        if o is NotImplemented:
            return NotImplemented
        re = _rsub(_rmul(self._re, o._re), _rmul(self._im, o._im))
        im = _radd(_rmul(self._re, o._im), _rmul(self._im, o._re))
        return ComplexPair(re, im)

    __rmul__ = __mul__

    def __truediv__(self, other) -> "ComplexPair":
        if isinstance(other, ComplexPair):
            raise TypeError("ComplexPair: division by a complex quantity is not supported")
        return ComplexPair(self._re / other, None if self._im is None else self._im / other)

    def __repr__(self) -> str:
        return f"ComplexPair(re={self._re!r}, im={self._im!r})"


# ---------------------------------------------------------------------------
# MatrixView
# ---------------------------------------------------------------------------


class MatrixView(_DelegatesToPlaceholder):
    """Semantic view of a Placeholder as a full matrix field ``[..., n, m]``.

    For symmetric tensors in Voigt packing (``[..., 3]`` 2-D, ``[..., 6]`` 3-D)
    use :class:`VoigtView` instead. The packed-format constructors
    (``from_upper_tri``, ``from_lower_tri``, ``from_flat``, ``from_diag``)
    accept compactly-stored data and return a ``MatrixView`` so all other
    methods can chain off the unpacked matrix.

    Args:
        expr: the Placeholder the view wraps.
    """

    def __init__(self, expr: Placeholder) -> None:
        self._expr = expr

    # docstring-from: jno.trace.views.ScalarView.expr
    @property
    def expr(self) -> Placeholder:
        """The underlying Placeholder — pass this to ``jno.np`` functions."""
        return self._expr

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_expr"), name)

    def _rewrap(self, new_expr, other=None) -> "MatrixView":
        """Wrap ``new_expr`` in the same view subclass as ``self``."""
        return MatrixView(new_expr)

    # docstring-from: jno.trace.views.ScalarView.integrate
    def integrate(self, *args, **kwargs) -> "MatrixView":
        """Integrate the underlying field, keeping the view type.

        ``.integrate()`` (collocation / mesh quadrature over the field's points) returns the same kind
        of view. ``.integrate(fem)`` / ``.integrate(d)`` -- an integral over a solve or a domain, one
        number -- is handed through as the node it is: re-wrapped, it would carry the quadrature points'
        coordinate bindings into any form it is multiplied into.

        Args:
            *args: optionally the ``jno.fem`` problem or domain to integrate over (see
                :meth:`Placeholder.integrate`).
            **kwargs: passed to :meth:`Placeholder.integrate` (e.g. ``quadrature=``).

        Returns:
            The integral: a view of the same kind, or the plain node for ``integrate(fem)`` /
            ``integrate(d)``.
        """
        return self._rewrap(self._expr.integrate(*args, **kwargs))

    @property
    def stop_gradient(self) -> "MatrixView":
        """Block gradient flow element-wise, preserving the MatrixView type."""
        return self._rewrap(self._expr.stop_gradient)

    # docstring-from: jno.trace.views.ScalarView.d
    def d(self, v, scheme: str | None = None) -> "MatrixView":
        """``∂self/∂v`` — same view type.

        ``v`` may be a coordinate Variable (``∂self/∂x``) or a boundary/interface **normal** from
        ``domain.variable(tag, normals=True)``, in which case this is the normal derivative ``∂self/∂n``
        (the assembler resolves the flux ``∇self·n``). So an interface flux / material condition reads
        with the same ``.d`` as a plain derivative::

            n = domain.variable("interface_A_B", normals=True)
            kA * uA.d(n) - kB * uB.d(n)          # flux continuity across the interface

        ``v`` may also be a **vector of components** ``(c_x, c_y[, c_z])``: the directional derivative
        ``Σ c_i ∂self/∂x_i`` along the coordinates bound with ``.bind(x=.., y=..)``. With the components
        of a normal, ``ub.d((nx, ny))`` is ``∂u/∂n``; any other direction works the same way.

        For a vector, matrix or complex view the derivative is taken component-wise and the result is a
        view of the same kind.

        Args:
            v: a coordinate Variable, a normal from ``domain.variable(tag, normals=True)``, or a tuple of
                direction components ``(c_x, c_y[, c_z])``.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The derivative, as a view of the same kind.
        """
        if isinstance(v, (tuple, list)):  # a direction (c_x, c_y[, c_z]): Σ c_i ∂/∂x_i
            return _directional(self, v, scheme)
        return self._rewrap(self._expr.d(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.d2
    def d2(self, v, scheme: str | None = None) -> "MatrixView":
        """``∂²self/∂v²`` — the second derivative in one variable, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the coordinate Variable.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The second derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.d2(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.dd
    def dd(self, v, w=None, scheme: str | None = None) -> "MatrixView":
        """Mixed second derivative ``∂²self/∂v∂w``, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the first coordinate Variable.
            w: the second; ``None`` means ``v`` again (``∂²/∂v²``).
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The mixed derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.dd(v, w, scheme=_view_scheme(self, scheme)))

    # ------------------------------------------------------------------
    # Basic matrix operations
    # ------------------------------------------------------------------

    def trace(self) -> "ScalarView":
        """Sum of diagonal elements → ScalarView."""
        return ScalarView(FunctionCall(lambda x: jnp.trace(x, axis1=-2, axis2=-1), [self._expr], "trace", True))

    def sym(self) -> "MatrixView":
        """Symmetric part ``(A + Aᵀ)/2`` → MatrixView."""
        return MatrixView(FunctionCall(lambda x: (x + x.swapaxes(-2, -1)) * 0.5, [self._expr], "sym"))

    def skew(self) -> "MatrixView":
        """Skew-symmetric part ``(A − Aᵀ)/2`` → MatrixView."""
        return MatrixView(FunctionCall(lambda x: (x - x.swapaxes(-2, -1)) * 0.5, [self._expr], "skew"))

    def det(self) -> "ScalarView":
        """Determinant → ScalarView."""
        return ScalarView(FunctionCall(_small_det, [self._expr], "det", True))

    def diag(self) -> "VectorView":
        """Diagonal elements → VectorView, shape ``[..., n]``."""
        return VectorView(FunctionCall(lambda x: jnp.diagonal(x, axis1=-2, axis2=-1), [self._expr], "diag"))

    def inv(self) -> "MatrixView":
        """Matrix inverse → MatrixView."""
        return MatrixView(FunctionCall(_small_inv, [self._expr], "inv"))

    def eigvals(self) -> "VectorView":
        """Eigenvalues via ``jnp.linalg.eigh`` (symmetric input, ascending) → VectorView."""
        return VectorView(FunctionCall(lambda x: jnp.linalg.eigh(x)[0], [self._expr], "eigvals"))

    def norm(self, space: "str | None" = None, *, ord="fro", **opts):
        """Matrix norm per point (Frobenius by default) → ScalarView; with a ``space``, the function-space norm
        of the field (a scalar), see :meth:`jno.trace.Placeholder.norm`.

        Args:
            space: ``None`` for the pointwise norm, or a space name (``"L2"``, ``"H-1"``, ...). The legacy
                positional ``ord`` (``M.norm("nuc")``, ``M.norm(2)``) is still read as ``ord``.
            ord: the pointwise norm, as for ``jnp.linalg.norm`` over the last two axes: ``"fro"`` (default),
                ``"nuc"``, ``1``, ``2``, ``-1``, ``-2``, ``inf`` or ``-inf``. With a Sobolev ``space`` only
                ``"fro"`` (a Hilbert norm) is allowed.
            **opts: the options of :meth:`jno.trace.Placeholder.norm` (``bc``, ``scale``, ``method``, ``solver``).

        Returns:
            ScalarView: the norm per point, or a scalar ``Norm`` node.
        """
        if space is not None and (space in ("fro", "nuc") or not isinstance(space, str)):
            space, ord = None, space  # legacy positional ord
        if space is not None:
            if ord == "fro":
                return Placeholder.norm(self._expr, space, **opts)
            from ..residual_norms import parse_space

            if parse_space(space)[0] == "H":
                raise ValueError(
                    f"MatrixView.norm({space!r}, ord={ord!r}): a Sobolev norm needs the Frobenius (Hilbert) "
                    "pointwise norm. Use ord='fro', or an L2/L1/Linf space."
                )
            return Placeholder.norm(self.norm(ord=ord)._expr, space, **opts)
        return ScalarView(
            FunctionCall(
                lambda x, _o=ord: jnp.linalg.norm(x, ord=_o, axis=(-2, -1)),
                [self._expr],
                "mat_norm",
                True,
            )
        )

    def transpose(self) -> "MatrixView":
        """Swap last two dimensions → MatrixView."""
        return MatrixView(FunctionCall(lambda x: x.swapaxes(-2, -1), [self._expr], "transpose"))

    @property
    def T(self) -> "MatrixView":
        """``A.T`` — the transpose over the two matrix axes (the last two), like :meth:`transpose`.

        A field's leading axes are points (and test DOFs), so the array ``.T`` that reverses every axis
        would be wrong here."""
        return self.transpose()

    def __getitem__(self, key):
        """``A[i, j]`` → ScalarView of entry ``(i, j)``; ``A[i]`` → VectorView of row ``i``.

        Indices address the matrix axes (the last two), as for a vector view; ``A[..., i, j]`` is the same
        entry spelled explicitly. Any other key indexes the underlying expression, so a mistake there is
        the array's own error rather than a silent reinterpretation."""
        keys = key if isinstance(key, tuple) else (key,)
        if keys and keys[0] is Ellipsis:
            keys = keys[1:]
        if len(keys) == 2 and all(isinstance(k, int) for k in keys):
            out = ScalarView(self._expr[(Ellipsis,) + tuple(keys)])
        elif len(keys) == 1 and isinstance(keys[0], int):
            out = VectorView(self._expr[(Ellipsis, keys[0], slice(None))])
        else:
            out = None
        if out is not None:
            # Keep a bound view's coordinates, as a vector component does, so `S.bind(x=x, y=y)[0, 1].x`
            # and a per-entry Dirichlet `S(region)[0, 1] - g` both still see the binding.
            cv = getattr(self, "_coord_vars", None)
            if cv:
                return _with_scheme(out.bind(**cv), getattr(self, "_bind_scheme", None))
            return out
        raise TypeError(
            f"{type(self).__name__}[{key!r}]: a matrix view is indexed by an entry `A[i, j]` or a row `A[i]` "
            "(integers). Index the underlying expression (`A.expr[...]`) for anything else."
        )

    def log(self) -> "MatrixView":
        """Matrix logarithm ``logm(A)`` via eigendecomposition (symmetric / SPD), with a gradient that
        stays finite at repeated eigenvalues (Daleckiĭ–Kreĭn form) → MatrixView."""
        return MatrixView(FunctionCall(lambda x: _spectral_matrix_function(x, "log", 0.0), [self._expr], "mat_log"))

    def exp(self) -> "MatrixView":
        """Matrix exponential ``expm(A)`` via eigendecomposition (symmetric), stable at repeated
        eigenvalues → MatrixView."""
        return MatrixView(FunctionCall(lambda x: _spectral_matrix_function(x, "exp", 0.0), [self._expr], "mat_exp"))

    def pow(self, n: float) -> "MatrixView":
        """Matrix power ``Aⁿ`` via eigendecomposition (symmetric), stable at repeated eigenvalues (so
        ``pow(0.5)`` is a differentiable ``sqrtm``) → MatrixView.

        Args:
            n: the exponent (any real number; the matrix must be symmetric).

        Returns:
            MatrixView: ``Aⁿ``.
        """
        return MatrixView(
            FunctionCall(lambda x, _n=float(n): _spectral_matrix_function(x, "pow", _n), [self._expr], f"mat_pow_{n}")
        )

    # ------------------------------------------------------------------
    # Packed-format constructors and converters
    # ------------------------------------------------------------------

    def from_upper_tri(self) -> "MatrixView":
        """Unpack ``[..., k]`` upper-triangle storage → ``[..., n, n]`` symmetric MatrixView.

        Infers ``n`` from ``k = n(n+1)/2`` (k=3 → n=2, k=6 → n=3, k=10 → n=4, …).
        """

        def _unpack(x):
            k = x.shape[-1]
            n = int(round((-1 + (1 + 8 * k) ** 0.5) / 2))
            i_idx, j_idx = jnp.triu_indices(n)
            A = jnp.zeros(x.shape[:-1] + (n, n), dtype=x.dtype)
            A = A.at[..., i_idx, j_idx].set(x)
            A = A + A.swapaxes(-2, -1)
            return jnp.where(jnp.eye(n, dtype=bool), A * 0.5, A)

        return MatrixView(FunctionCall(_unpack, [self._expr], "from_upper_tri"))

    def from_lower_tri(self) -> "MatrixView":
        """Unpack ``[..., k]`` lower-triangle storage → ``[..., n, n]`` symmetric MatrixView."""

        def _unpack(x):
            k = x.shape[-1]
            n = int(round((-1 + (1 + 8 * k) ** 0.5) / 2))
            i_idx, j_idx = jnp.tril_indices(n)
            A = jnp.zeros(x.shape[:-1] + (n, n), dtype=x.dtype)
            A = A.at[..., i_idx, j_idx].set(x)
            A = A + A.swapaxes(-2, -1)
            return jnp.where(jnp.eye(n, dtype=bool), A * 0.5, A)

        return MatrixView(FunctionCall(_unpack, [self._expr], "from_lower_tri"))

    def from_flat(self, n: int, m: Optional[int] = None) -> "MatrixView":
        """Reshape ``[..., n*m]`` → ``[..., n, m]`` (square if ``m`` omitted)."""
        _m = m if m is not None else n
        return MatrixView(
            FunctionCall(
                lambda x, _n=n, _m=_m: x.reshape(x.shape[:-1] + (_n, _m)),
                [self._expr],
                f"from_flat_{n}x{_m}",
            )
        )

    def from_diag(self) -> "MatrixView":
        """Promote ``[..., n]`` diagonal vector → ``[..., n, n]`` diagonal MatrixView."""

        def _fn(x):
            n = x.shape[-1]
            return jnp.einsum("...i,ij->...ij", x, jnp.eye(n, dtype=x.dtype))

        return MatrixView(FunctionCall(_fn, [self._expr], "from_diag"))

    def to_upper_tri(self) -> Placeholder:
        """Pack ``[..., n, n]`` → ``[..., n(n+1)/2]`` upper-triangle entries (Placeholder)."""

        def _fn(x):
            i_idx, j_idx = jnp.triu_indices(x.shape[-1])
            return x[..., i_idx, j_idx]

        return FunctionCall(_fn, [self._expr], "to_upper_tri")

    def to_lower_tri(self) -> Placeholder:
        """Pack ``[..., n, n]`` → ``[..., n(n+1)/2]`` lower-triangle entries (Placeholder)."""

        def _fn(x):
            i_idx, j_idx = jnp.tril_indices(x.shape[-1])
            return x[..., i_idx, j_idx]

        return FunctionCall(_fn, [self._expr], "to_lower_tri")

    # docstring-from: jno.trace.views.ScalarView.partials
    def partials(self, **named_vars):
        """Bind Variables to names for partial-derivative-by-attribute access.

        ``u.scalar.partials(x=x, y=y, t=t).x`` → ``ScalarView`` of ``∂u/∂x``;
        ``u.xy`` → ``∂²u/∂x∂y`` (up to 4th order; see :func:`_parse_partial_sequence`).
        ``u.t`` works the same as any other bound name — registration is
        purely lexical, no spatial-vs-temporal distinction.

        ``bind`` is the same method.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y, t=t``; an optional
                ``scheme=`` sets the derivative scheme every later ``.d`` / attribute derivative uses.

        Returns:
            The bound view (same kind), with attribute derivatives ``.x``, ``.xy``, ... available.
        """
        return _coords_dispatch(self, (), named_vars, positional_factory=NamedMatrixView)

    bind = partials  # synonym

    def coords(self, *args):
        """Name a matrix's axes for attribute element access::

            A.coords("x", "y")        # or A.coords(["x", "y"])

        returns a ``NamedMatrixView`` with element access via ``A.xy``, ``A.yy`` (``ScalarView``
        of ``A[..., 0, 1]``, etc.). To bind coordinates for derivatives use ``.bind(**vars)``.

        Args:
            *args: the axis names, as separate strings or one list.

        Returns:
            NamedMatrixView: the same matrix with named elements.
        """
        return _coords_dispatch(self, args, {}, positional_factory=NamedMatrixView)

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def __add__(self, other):
        return self._rewrap(self._expr + _unwrap(other), other=other)

    def __radd__(self, other):
        return self._rewrap(_unwrap(other) + self._expr, other=other)

    def __sub__(self, other):
        return self._rewrap(self._expr - _unwrap(other), other=other)

    def __rsub__(self, other):
        return self._rewrap(_unwrap(other) - self._expr, other=other)

    def __mul__(self, other):
        return self._rewrap(self._expr * _unwrap(other), other=other)

    def __rmul__(self, other):
        return self._rewrap(_unwrap(other) * self._expr, other=other)

    def __neg__(self):
        return self._rewrap(-self._expr)

    def __pos__(self):
        """``+expr`` is the identity, as it is for a Python number: returns ``self`` unchanged.

        Defined so a term list can write a signed source symmetrically -- ``[-r, -r, +r, +r]`` reads as
        stoichiometry, and without this the ``+r`` legs raise ``TypeError`` while the ``-r`` legs work.
        Returns ``self`` rather than a ``1 * expr`` node, so it costs nothing in the graph."""
        return self

    def __truediv__(self, other):
        return self._rewrap(self._expr / _unwrap(other), other=other)

    def __rtruediv__(self, other):
        return self._rewrap(_unwrap(other) / self._expr, other=other)

    def __pow__(self, n):
        """Elementwise power. For matrix power use ``.pow(n)``."""
        return self._rewrap(self._expr**n)

    def __matmul__(self, other):
        """``A @ B`` → MatrixView. ``A @ v`` (VectorView) → VectorView."""
        if isinstance(other, VectorView):
            return VectorView(
                FunctionCall(
                    lambda A, v: _matmul(A, v[..., jnp.newaxis])[..., 0],
                    [self._expr, other._expr],
                    "matvec",
                )
            )
        return MatrixView(FunctionCall(_matmul, [self._expr, _unwrap(other)], "matmul"))

    def __rmatmul__(self, other):
        """``B @ A`` with a constant (array) or an expression on the left → MatrixView."""
        return MatrixView(FunctionCall(_matmul, [_unwrap(other), self._expr], "matmul"))


# ---------------------------------------------------------------------------
# NamedMatrixView
# ---------------------------------------------------------------------------


class NamedMatrixView(MatrixView):
    """MatrixView with coordinate labels for named component access.

    Created by :meth:`MatrixView.coords`. Inherits every MatrixView operation (``.trace()``,
    ``.det()``, …) and adds attribute-style lookup of components::

        A = sigma.voigt.to_full().coords(["x", "y"])
        A.xy                  # ScalarView for σ_xy
        A.trace()             # ScalarView for σ_xx + σ_yy (inherited)
        A.component("x", "y") # explicit form, also a ScalarView

    Args:
        expr: the matrix Placeholder.
        coord_names: one name per axis entry, e.g. ``["x", "y"]``.
    """

    def __init__(self, expr: Placeholder, coord_names: list) -> None:
        super().__init__(expr)
        # Store on __dict__ via object.__setattr__ to be safe even if
        # __getattr__ is consulted during init for some reason.
        object.__setattr__(self, "_coord_names", list(coord_names))
        object.__setattr__(self, "_coord_map", {n: i for i, n in enumerate(coord_names)})

    def __getattr__(self, key: str):
        if key.startswith("_"):
            raise AttributeError(key)
        # Avoid recursion: pull internals via object.__getattribute__
        names = object.__getattribute__(self, "_coord_names")
        expr = object.__getattribute__(self, "_expr")
        for i, ni in enumerate(names):
            for j, nj in enumerate(names):
                if key == ni + nj or key == f"{ni}_{nj}":
                    return ScalarView(expr[..., i, j])
        # Fall through to underlying Placeholder attributes (.mse, .d, etc.)
        return getattr(expr, key)

    def component(self, name1: str, name2: str) -> "ScalarView":
        """Explicit component lookup → ScalarView.

        Args:
            name1: the row name.
            name2: the column name.

        Returns:
            ScalarView: ``A[..., i, j]``.
        """
        i = self._coord_map[name1]
        j = self._coord_map[name2]
        return ScalarView(self._expr[..., i, j])


# ---------------------------------------------------------------------------
# VoigtView
# ---------------------------------------------------------------------------


class VoigtView(_DelegatesToPlaceholder):
    """Semantic view of a Placeholder as a symmetric tensor in Voigt notation.

    Last-dim layout selects the dimension:
      * 3 → 2-D symmetric tensor ``[σ_xx, σ_yy, σ_xy]``
      * 6 → 3-D symmetric tensor ``[σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy]``

    Arithmetic between two VoigtViews returns a VoigtView (componentwise).
    Use ``.to_full()`` to get a full ``[..., n, n]`` MatrixView for general
    matrix operations (``.inv``, ``.log``, ``.exp``, ``.coords``).

    Args:
        expr: the Placeholder the view wraps.
    """

    def __init__(self, expr: Placeholder) -> None:
        self._expr = expr

    # docstring-from: jno.trace.views.ScalarView.expr
    @property
    def expr(self) -> Placeholder:
        """The underlying Placeholder — pass this to ``jno.np`` functions."""
        return self._expr

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(object.__getattribute__(self, "_expr"), name)

    def _rewrap(self, new_expr, other=None) -> "VoigtView":
        """Wrap ``new_expr`` in the same view subclass as ``self``."""
        return VoigtView(new_expr)

    # docstring-from: jno.trace.views.ScalarView.integrate
    def integrate(self, *args, **kwargs) -> "VoigtView":
        """Integrate the underlying field, keeping the view type.

        ``.integrate()`` (collocation / mesh quadrature over the field's points) returns the same kind
        of view. ``.integrate(fem)`` / ``.integrate(d)`` -- an integral over a solve or a domain, one
        number -- is handed through as the node it is: re-wrapped, it would carry the quadrature points'
        coordinate bindings into any form it is multiplied into.

        Args:
            *args: optionally the ``jno.fem`` problem or domain to integrate over (see
                :meth:`Placeholder.integrate`).
            **kwargs: passed to :meth:`Placeholder.integrate` (e.g. ``quadrature=``).

        Returns:
            The integral: a view of the same kind, or the plain node for ``integrate(fem)`` /
            ``integrate(d)``.
        """
        return self._rewrap(self._expr.integrate(*args, **kwargs))

    @property
    def stop_gradient(self) -> "VoigtView":
        """Block gradient flow component-wise, preserving the VoigtView type."""
        return self._rewrap(self._expr.stop_gradient)

    # docstring-from: jno.trace.views.ScalarView.d
    def d(self, v, scheme: str | None = None) -> "VoigtView":
        """``∂self/∂v`` — same view type.

        ``v`` may be a coordinate Variable (``∂self/∂x``) or a boundary/interface **normal** from
        ``domain.variable(tag, normals=True)``, in which case this is the normal derivative ``∂self/∂n``
        (the assembler resolves the flux ``∇self·n``). So an interface flux / material condition reads
        with the same ``.d`` as a plain derivative::

            n = domain.variable("interface_A_B", normals=True)
            kA * uA.d(n) - kB * uB.d(n)          # flux continuity across the interface

        ``v`` may also be a **vector of components** ``(c_x, c_y[, c_z])``: the directional derivative
        ``Σ c_i ∂self/∂x_i`` along the coordinates bound with ``.bind(x=.., y=..)``. With the components
        of a normal, ``ub.d((nx, ny))`` is ``∂u/∂n``; any other direction works the same way.

        For a vector, matrix or complex view the derivative is taken component-wise and the result is a
        view of the same kind.

        Args:
            v: a coordinate Variable, a normal from ``domain.variable(tag, normals=True)``, or a tuple of
                direction components ``(c_x, c_y[, c_z])``.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The derivative, as a view of the same kind.
        """
        if isinstance(v, (tuple, list)):  # a direction (c_x, c_y[, c_z]): Σ c_i ∂/∂x_i
            return _directional(self, v, scheme)
        return self._rewrap(self._expr.d(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.d2
    def d2(self, v, scheme: str | None = None) -> "VoigtView":
        """``∂²self/∂v²`` — the second derivative in one variable, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the coordinate Variable.
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The second derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.d2(v, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.dd
    def dd(self, v, w=None, scheme: str | None = None) -> "VoigtView":
        """Mixed second derivative ``∂²self/∂v∂w``, as a view of the same kind.

        For a vector, matrix or complex view it is taken component-wise.

        Args:
            v: the first coordinate Variable.
            w: the second; ``None`` means ``v`` again (``∂²/∂v²``).
            scheme: the derivative scheme. ``None`` uses the one the binding carries
                (``u.bind(x=x, y=y, scheme=jno.fd(order=4))``), else finite differences for a nodal
                field and automatic differentiation otherwise. Explicit values are the scheme strings of
                :meth:`Placeholder.d` / :meth:`Placeholder.d2` or a ``jno.fd(...)`` stencil.

        Returns:
            The mixed derivative, as a view of the same kind.
        """
        return self._rewrap(self._expr.dd(v, w, scheme=_view_scheme(self, scheme)))

    # docstring-from: jno.trace.views.ScalarView.partials
    def partials(self, **named_vars):
        """Bind Variables to names for partial-derivative-by-attribute access.

        ``u.scalar.partials(x=x, y=y, t=t).x`` → ``ScalarView`` of ``∂u/∂x``;
        ``u.xy`` → ``∂²u/∂x∂y`` (up to 4th order; see :func:`_parse_partial_sequence`).
        ``u.t`` works the same as any other bound name — registration is
        purely lexical, no spatial-vs-temporal distinction.

        ``bind`` is the same method.

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y, t=t``; an optional
                ``scheme=`` sets the derivative scheme every later ``.d`` / attribute derivative uses.

        Returns:
            The bound view (same kind), with attribute derivatives ``.x``, ``.xy``, ... available.
        """
        return _coords_dispatch(self, (), named_vars)

    bind = partials  # synonym

    # ------------------------------------------------------------------
    # Invariants and physics-style operations
    # ------------------------------------------------------------------

    def trace(self) -> "ScalarView":
        """Sum of normal stresses (first ``n`` components) → ScalarView."""

        def _fn(x):
            if x.shape[-1] == 3:
                return x[..., 0] + x[..., 1]
            return x[..., 0] + x[..., 1] + x[..., 2]

        return ScalarView(FunctionCall(_fn, [self._expr], "voigt_trace", True))

    def hydrostatic(self) -> "ScalarView":
        """Mean normal stress ``trace / n`` → ScalarView."""

        def _fn(x):
            if x.shape[-1] == 3:
                return (x[..., 0] + x[..., 1]) * 0.5
            return (x[..., 0] + x[..., 1] + x[..., 2]) / 3.0

        return ScalarView(FunctionCall(_fn, [self._expr], "hydrostatic", True))

    def von_mises(self) -> "ScalarView":
        """Von Mises equivalent stress → ScalarView.

        2-D Voigt ``[σ_xx, σ_yy, σ_xy]``::

            √(σ_xx² − σ_xx σ_yy + σ_yy² + 3 σ_xy²)

        3-D Voigt ``[σ_xx, σ_yy, σ_zz, σ_yz, σ_xz, σ_xy]``::

            √(½((σ_xx−σ_yy)² + (σ_yy−σ_zz)² + (σ_zz−σ_xx)²) + 3(σ_yz² + σ_xz² + σ_xy²))
        """

        def _fn(x):
            if x.shape[-1] == 3:
                return jnp.sqrt(x[..., 0] ** 2 - x[..., 0] * x[..., 1] + x[..., 1] ** 2 + 3.0 * x[..., 2] ** 2)
            return jnp.sqrt(
                0.5 * ((x[..., 0] - x[..., 1]) ** 2 + (x[..., 1] - x[..., 2]) ** 2 + (x[..., 2] - x[..., 0]) ** 2)
                + 3.0 * (x[..., 3] ** 2 + x[..., 4] ** 2 + x[..., 5] ** 2)
            )

        return ScalarView(FunctionCall(_fn, [self._expr], "von_mises", True))

    def deviatoric(self) -> "VoigtView":
        """Deviatoric part ``σ − (tr σ / n) · I`` (Voigt form) → VoigtView."""

        def _fn(x):
            n = 2 if x.shape[-1] == 3 else 3
            p = x[..., :n].sum(-1, keepdims=True) / n
            return x.at[..., :n].add(-p)

        return VoigtView(FunctionCall(_fn, [self._expr], "deviatoric"))

    def to_full(self) -> "MatrixView":
        """Voigt → full ``[..., n, n]`` symmetric matrix → MatrixView."""

        def _fn(x):
            if x.shape[-1] == 3:
                return jnp.stack(
                    [
                        jnp.stack([x[..., 0], x[..., 2]], axis=-1),
                        jnp.stack([x[..., 2], x[..., 1]], axis=-1),
                    ],
                    axis=-2,
                )
            return jnp.stack(
                [
                    jnp.stack([x[..., 0], x[..., 5], x[..., 4]], axis=-1),
                    jnp.stack([x[..., 5], x[..., 1], x[..., 3]], axis=-1),
                    jnp.stack([x[..., 4], x[..., 3], x[..., 2]], axis=-1),
                ],
                axis=-2,
            )

        return MatrixView(FunctionCall(_fn, [self._expr], "voigt_to_full"))

    def principal(self) -> "VectorView":
        """Principal stresses (eigenvalues of full tensor, ascending) → VectorView."""
        return VectorView(FunctionCall(lambda x: jnp.linalg.eigh(x)[0], [self.to_full()._expr], "principal"))

    def invariants(self) -> "VectorView":
        """Stress invariants → VectorView.

        2-D → ``[I1, I2]``. 3-D → ``[I1, I2, I3]`` with ``I3 = det σ``.
        """

        def _fn(v, A):
            if v.shape[-1] == 3:
                I1 = v[..., 0] + v[..., 1]
                I2 = v[..., 0] * v[..., 1] - v[..., 2] ** 2
                return jnp.stack([I1, I2], axis=-1)
            I1 = v[..., 0] + v[..., 1] + v[..., 2]
            I2 = (
                v[..., 0] * v[..., 1]
                + v[..., 1] * v[..., 2]
                + v[..., 2] * v[..., 0]
                - v[..., 3] ** 2
                - v[..., 4] ** 2
                - v[..., 5] ** 2
            )
            I3 = _small_det(A)
            return jnp.stack([I1, I2, I3], axis=-1)

        return VectorView(FunctionCall(_fn, [self._expr, self.to_full()._expr], "invariants"))

    def max_shear(self) -> "ScalarView":
        """Maximum shear stress ``(σ_max − σ_min) / 2`` → ScalarView."""
        return ScalarView(
            FunctionCall(
                lambda e: (e[..., -1] - e[..., 0]) * 0.5,
                [self.principal()._expr],
                "max_shear",
                True,
            )
        )

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def __add__(self, other):
        return self._rewrap(self._expr + _unwrap(other), other=other)

    def __radd__(self, other):
        return self._rewrap(_unwrap(other) + self._expr, other=other)

    def __sub__(self, other):
        return self._rewrap(self._expr - _unwrap(other), other=other)

    def __rsub__(self, other):
        return self._rewrap(_unwrap(other) - self._expr, other=other)

    def __mul__(self, other):
        return self._rewrap(self._expr * _unwrap(other), other=other)

    def __rmul__(self, other):
        return self._rewrap(_unwrap(other) * self._expr, other=other)

    def __neg__(self):
        return self._rewrap(-self._expr)

    def __pos__(self):
        """``+expr`` is the identity, as it is for a Python number: returns ``self`` unchanged.

        Defined so a term list can write a signed source symmetrically -- ``[-r, -r, +r, +r]`` reads as
        stoichiometry, and without this the ``+r`` legs raise ``TypeError`` while the ``-r`` legs work.
        Returns ``self`` rather than a ``1 * expr`` node, so it costs nothing in the graph."""
        return self

    def __truediv__(self, other):
        return self._rewrap(self._expr / _unwrap(other), other=other)

    def __rtruediv__(self, other):
        return self._rewrap(_unwrap(other) / self._expr, other=other)

    def __pow__(self, n):
        return self._rewrap(self._expr ** _unwrap(n))


# ---------------------------------------------------------------------------
# NamedVectorView — positional component access (mirrors NamedMatrixView)
# ---------------------------------------------------------------------------


class NamedVectorView(VectorView):
    """VectorView with string-labelled components.

    Created by :meth:`VectorView.coords` with positional string arguments.
    Attribute access selects a component::

        v = velocity.vector.coords("x", "y")   # VectorView → NamedVectorView
        v.x   # ScalarView of v[..., 0]
        v.y   # ScalarView of v[..., 1]

    For partial-derivative-by-name semantics use the keyword form
    :meth:`VectorView.coords` with Variables — that returns a
    ``NamedVectorViewWithPartials`` instead.

    Args:
        expr: the vector Placeholder.
        names: one name per component.
    """

    def __init__(self, expr: Placeholder, names) -> None:
        super().__init__(expr)
        object.__setattr__(self, "_names", tuple(names))

    def __getattr__(self, key: str):
        if key.startswith("_"):
            raise AttributeError(key)
        names = object.__getattribute__(self, "_names")
        if key in names:
            return ScalarView(self._expr[..., names.index(key)])
        return getattr(object.__getattribute__(self, "_expr"), key)

    def component(self, name: str) -> "ScalarView":
        """Explicit component lookup by name."""
        i = self._names.index(name)
        return ScalarView(self._expr[..., i])


# ---------------------------------------------------------------------------
# FieldView — FD-only partial derivatives on neural-operator field outputs
# ---------------------------------------------------------------------------

# Boundary slices for 2-D spatial fields (H, W, C) — works with any leading
# batch / time dimensions thanks to the Ellipsis prefix.
# Axis ordering follows equi_distant_rect with indexing="ij": axis 0 = x, 1 = y.
_BOUNDARY_SLICES = {
    "left": (..., slice(None, 1), slice(None), slice(None)),
    "right": (..., slice(-1, None), slice(None), slice(None)),
    "bottom": (..., slice(None), slice(None, 1), slice(None)),
    "top": (..., slice(None), slice(-1, None), slice(None)),
}


class FieldView(ScalarView):
    """Semantic view of a Placeholder as a full mesh-shaped field.

    Used when the wrapped expression is the output of a neural operator
    (Poseidon, FNO, etc.) where x, y, z, t are **not** inputs to the
    network — AD-based partials would be 0.  All derivatives returned by
    this view (via ``.bind(...)``) are evaluated with the structured-grid
    finite-difference scheme.

    The actual derivative attribute access lives on
    :class:`FieldViewWithPartials` — created by ``.bind(...)``.

    Example::

        u = NN(a_phys).field.bind(x=x_var, y=y_var, t=t_var)
        residual = u.t - 220.0**2 * (u.xx + u.yy) + u**3 - u

    Args:
        expr: the Placeholder the view wraps.
    """

    def partials(self, **named_vars):
        """Bind Variables to names; returns a :class:`FieldViewWithPartials` (``bind`` is the same method).

        Args:
            **named_vars: coordinate name to Variable, e.g. ``x=x, y=y, t=t``; an optional ``scheme=``
                sets the derivative scheme.

        Returns:
            FieldViewWithPartials: the bound view.
        """
        scheme = named_vars.pop("scheme", None) if "scheme" in named_vars else getattr(self, "_bind_scheme", None)
        return _with_scheme(FieldViewWithPartials(self._expr, named_vars), scheme)

    bind = partials


_WHOLE_LAPLACIAN_SUBSCHEMES = ("cotangent",)


def _reject_whole_laplacian_scheme(scheme: str, method: str) -> None:
    """A per-axis second derivative cannot carry a sub-scheme that computes the WHOLE Laplacian.

    ``finite_difference:cotangent`` returns ∇²u for every requested dimension, so ``u.d2(x, ...)``
    silently returns the full Laplacian and ``u.d2(x, ...) + u.d2(y, ...)`` silently returns **2∇²u**
    — a solve that converges to half the right answer without raising.
    """
    sub = str(scheme).split(":", 1)[1] if ":" in str(scheme) else ""
    if sub in _WHOLE_LAPLACIAN_SUBSCHEMES:
        raise ValueError(
            f"{method}(scheme={scheme!r}) is not meaningful: the {sub!r} sub-scheme computes the "
            f"WHOLE Laplacian, not a per-axis second derivative, so summing one per axis doubles it. "
            f"Write the Laplacian directly instead: u.laplacian(x, y, scheme={scheme!r})."
        )


class FieldViewWithPartials(ScalarView):
    """Field view with name → Variable bindings and FD-only derivatives.

    Resolves attribute access (``.x``, ``.xx``, ``.t``, ``.tt``, ``.xt``,
    ``.xxt`` …) by parsing the attribute as a sequence of registered names
    and emitting:

    * one :class:`TemporalDerivative` node per occurrence of a temporal
      Variable (``var.axis == "temporal"``);
    * one :class:`Jacobian` (single occurrence) or :class:`Hessian` (two
      occurrences of the same spatial Variable, ``trace=True``) per spatial
      Variable;
    * mixed spatial pairs (``.xy``) → one :class:`Hessian` with
      ``trace=False``;
    * higher-order chains alternate naturally (e.g. ``.xt`` → spatial-FD
      around an inner ``TemporalDerivative``).

    Optional keyword arguments to ``.bind`` of the form ``<name>_coords``
    (numpy / jnp arrays with the same shape as the field) are validated
    against the bound Variable's domain mesh and emit a warning if the
    distance exceeds ``1e-6``.  The validation is purely diagnostic — the
    FD computation always reads coordinates from the domain mesh.

    Args:
        expr: the field Placeholder.
        coord_vars: name to Variable bindings, plus optional ``<name>_coords`` arrays checked
            against the mesh.
    """

    _base_view = ScalarView

    def __init__(self, expr, coord_vars: dict) -> None:
        # Separate Variable bindings from optional *_coords ndarrays.
        import numpy as np

        spatial_coords: dict = {}
        vars_only: dict = {}
        for k, v in coord_vars.items():
            if k.endswith("_coords"):
                spatial_coords[k[: -len("_coords")]] = v
            else:
                vars_only[k] = v

        ScalarView.__init__(self, expr)
        object.__setattr__(self, "_coord_vars", dict(vars_only))
        object.__setattr__(self, "_spatial_coords", spatial_coords)

        # Diagnostic mismatch check against the domain mesh.
        if spatial_coords:
            self._validate_field_coords(np)

    @property
    def inside(self) -> "FieldViewWithPartials":
        """At a boundary face of a ``jno.fvm`` problem: this field read in the cell next to the face, where the view
        itself is the face's value. ``ub - G(ub.inside)`` gives the face its outer state from the inside one (an
        open outflow, an outlet at a back pressure, an inflow from a plenum, a valve closing into a wall)."""
        from . import InsideValue

        cv = object.__getattribute__(self, "_coord_vars")
        return _with_scheme(type(self)(InsideValue(self._expr), dict(cv)), getattr(self, "_bind_scheme", None))

    def _validate_field_coords(self, np_mod) -> None:
        import warnings

        cv = object.__getattribute__(self, "_coord_vars")
        spatial_coords = object.__getattribute__(self, "_spatial_coords")

        domain = None
        for name, coord_arr in spatial_coords.items():
            var = cv.get(name)
            if var is None:
                continue
            d = getattr(var, "_domain", None)
            if d is not None:
                domain = d
                break

        if domain is None or getattr(domain, "mesh_connectivity", None) is None:
            return

        try:
            mesh_pts = np_mod.asarray(domain.mesh_connectivity["points"])
        except Exception:  # pragma: no cover - defensive
            return

        # Order user coords by axis index so the columns line up with
        # mesh_pts (which is N_mesh × ndim, columns ordered by dim index).
        ordered_names = sorted(
            spatial_coords,
            key=lambda nm: cv[nm].dim[0] if nm in cv and hasattr(cv[nm], "dim") else 0,
        )
        try:
            cols = [np_mod.asarray(spatial_coords[nm]).ravel() for nm in ordered_names]
        except Exception:  # pragma: no cover - defensive
            return

        n_user = cols[0].size
        n_mesh = mesh_pts.shape[0]
        if n_user != n_mesh:
            warnings.warn(
                f"FieldView coordinate mismatch: user provided {n_user} points but "
                f"domain mesh has {n_mesh}. FD stencils use the domain mesh — adjust "
                f"the domain resolution (e.g. equi_distant_rect(nx=H-1)) to match."
            )
            return

        ndim_user = len(cols)
        ndim_mesh = mesh_pts.shape[1]
        cmp_dim = min(ndim_user, ndim_mesh)
        diffs = np_mod.stack(cols[:cmp_dim], axis=-1) - mesh_pts[:, :cmp_dim]
        norms = np_mod.linalg.norm(diffs, axis=-1)
        mean = float(norms.mean())
        mx = float(norms.max())
        if mx > 1e-6:
            warnings.warn(
                f"FieldView coordinate mismatch: mean={mean:.3e}, max={mx:.3e}. "
                "FD stencils use the domain mesh coordinates — ensure your field's "
                "grid aligns with the domain (consider equi_distant_rect with the "
                "same range and resolution)."
            )

    # ------------------------------------------------------------------
    # Type preservation through arithmetic and .d(...)
    # ------------------------------------------------------------------

    def _rewrap(self, new_expr, other=None):
        cv = object.__getattribute__(self, "_coord_vars")
        sc = object.__getattribute__(self, "_spatial_coords")
        other_cv = getattr(other, "_coord_vars", None) if other is not None else None
        tie_tags = extra = None
        if other_cv:
            conflict = any(name in cv and cv[name] is not var for name, var in other_cv.items())
            if conflict and _bindings_on_two_meshes(cv, other_cv):
                pass  # an interface condition between problems on two meshes: each side keeps its own binding
                # (`_coord_sets`); nothing can differentiate across the two, so there is nothing ambiguous
            elif conflict and _is_periodic_tie_combination(
                object.__getattribute__(self, "_expr"), getattr(other, "_expr", None)
            ):
                # jno.fdm periodic tie `u(A) - u(B)`: the BinaryOp discards the per-side views, so stash
                # the two region tags here (the only place they survive) for the classifier to read.
                prior = getattr(self, "_periodic_tie", None)
                if prior is not None:
                    # An ALREADY-tied view meeting a third region does not re-tie: `v(A) - v(B) - Z*i(C)`
                    # used to come out stamped ('A', 'C'), quietly losing B and describing a pair the
                    # user never wrote. Keep the original pair and record the newcomer separately, so a
                    # reader can tell a two-terminal form from a three-terminal one instead of guessing.
                    tie_tags, extra = prior, _tag_of_coord_vars(other_cv)
                else:
                    tie_tags = (_tag_of_coord_vars(cv), _tag_of_coord_vars(other_cv))
            elif conflict and _tag_of_coord_vars(cv) != _tag_of_coord_vars(other_cv):
                # Two regions in one expression (`ui.x * vi.x - g * v.bind(x=xr, y=yr)`): no single binding
                # describes it. Keep this side's binding and BOTH regions in `_coord_sets`, as the view of a FEM
                # trial symbol does, so jno.fem sees the term as mixed and refuses it by name.
                pass
            else:
                merged = dict(cv)
                for name, var in other_cv.items():
                    if name in merged and merged[name] is not var:
                        raise ValueError(
                            f"coord binding conflict for {name!r}: cannot combine "
                            f"two FieldView bindings that map {name!r} to different "
                            f"Variables (left={merged[name]!r}, right={var!r}). "
                            f"Re-bind the result explicitly with .bind(...) to resolve."
                        )
                    merged[name] = var
                cv = merged
        if tie_tags is None:
            # An operation on a stamped tie keeps the stamp: `u(A) - u(B) - g` discards the tie's
            # own view at the OUTER subtraction, and the region tags survive nowhere else. Whether
            # the offset form means anything is the reading solver's call -- jno.fem still refuses
            # it, loudly, because _tie_phase does not recognise the outer `-`.
            tie_tags = getattr(self, "_periodic_tie", None) or getattr(other, "_periodic_tie", None)
        new = FieldViewWithPartials.__new__(FieldViewWithPartials)
        ScalarView.__init__(new, new_expr)
        object.__setattr__(new, "_coord_vars", cv)
        object.__setattr__(new, "_coord_sets", _coord_sets_of(self, other))
        object.__setattr__(new, "_spatial_coords", sc)
        _with_scheme(new, getattr(self, "_bind_scheme", None))  # `.bind(..., scheme=...)` survives arithmetic
        if tie_tags is not None:
            object.__setattr__(new, "_periodic_tie", tie_tags)
        extra = extra or getattr(self, "_tie_extra", None) or getattr(other, "_tie_extra", None)
        if extra is not None:
            object.__setattr__(new, "_tie_extra", extra)
        return new

    # ------------------------------------------------------------------
    # Method-style derivatives — default scheme
    # ------------------------------------------------------------------
    # A **nodal parameter** field (``domain.unknown()`` / ``jno.np.parameter(<fem symbol>)``) is a
    # discrete field on the mesh: autodiff w.r.t. a coordinate is meaningless, so its ``.d``/``.d2``
    # default to finite differences — ``ui.d2(x)`` is the FD second derivative, no ``scheme=`` needed.
    # For a neural-operator FieldView the default stays autodiff so the existing AD-on-FD guard keeps
    # forcing an explicit ``scheme="finite_difference"`` (see ``TestFieldViewADGuard``).

    def _default_deriv_scheme(self) -> str:
        return _view_scheme(self)

    def d(self, v, scheme: str | None = None) -> "ScalarView":
        """``∂self/∂v`` — finite differences by default for a nodal field (pass ``scheme=`` to override)."""
        if isinstance(v, (tuple, list)):  # a direction (c_x, c_y[, c_z]): Σ c_i ∂/∂x_i
            return _directional(self, v, scheme)
        return self._rewrap(self._expr.d(v, scheme=scheme or self._default_deriv_scheme()))

    def d2(self, v, scheme: str | None = None) -> "ScalarView":
        """``∂²self/∂v²`` — finite differences by default for a nodal field.

        Args:
            v: the coordinate Variable.
            scheme: the derivative scheme; ``None`` uses the binding's scheme, else finite differences
                for a nodal field and automatic differentiation otherwise.

        Returns:
            ScalarView: the second derivative.
        """
        if scheme is not None:
            _reject_whole_laplacian_scheme(scheme, "d2")
        return self._rewrap(self._expr.d2(v, scheme=scheme or self._default_deriv_scheme()))

    def dd(self, v, w=None, scheme: str | None = None) -> "ScalarView":
        """Mixed second derivative ``∂²self/∂v∂w`` — finite differences by default for a nodal field.

        Args:
            v: the first coordinate Variable.
            w: the second; ``None`` means ``v`` again.
            scheme: the derivative scheme; ``None`` uses the binding's scheme, else finite differences
                for a nodal field and automatic differentiation otherwise.

        Returns:
            ScalarView: the mixed derivative.
        """
        if scheme is not None:
            _reject_whole_laplacian_scheme(scheme, "dd")
        return self._rewrap(self._expr.dd(v, w, scheme=scheme or self._default_deriv_scheme()))

    def laplacian(self, *variables, scheme: str | None = None) -> "ScalarView":
        """``∇²self`` — finite differences by default for a nodal field.

        Without this override the call falls through to :meth:`Placeholder.laplacian`, whose default is
        ``"automatic_differentiation"``. AD is meaningless on a discrete nodal field, and the AD Hessian
        branch has no ``points`` to differentiate at, so it failed with an opaque ``AttributeError``
        instead of doing the finite-difference thing ``.d`` / ``.d2`` / ``.dd`` already do here.

        Args:
            *variables: the coordinate Variables; none uses the bound ones.
            scheme: the derivative scheme; ``None`` uses the binding's scheme, else finite differences
                for a nodal field and automatic differentiation otherwise.

        Returns:
            ScalarView: the Laplacian.
        """
        if not variables:  # the coordinates bound with `.bind(x=.., y=..)`, as `grad()` and `div()` use
            cv = getattr(self, "_coord_vars", None) or {}
            variables = tuple(
                sorted(
                    (v for v in cv.values() if getattr(v, "axis", "spatial") != "temporal"),
                    key=lambda v: int(getattr(v, "dim", [0])[0]),
                )
            )
        return self._rewrap(self._expr.laplacian(*variables, scheme=scheme or self._default_deriv_scheme()))

    # ------------------------------------------------------------------
    # Attribute access — derivative sequence parsing
    # ------------------------------------------------------------------

    @property
    def grid_shape(self) -> "tuple | None":
        """Spatial grid shape ``(H, W)`` (or ``(H, W, D)`` for 3-D) from the
        bound domain, or ``None`` if unavailable.

        Useful for determining boundary indices::

            H, W = u.grid_shape
            # left x-boundary is row 0; right is row H-1.
        """
        cv = object.__getattribute__(self, "_coord_vars")
        for var in cv.values():
            d = getattr(var, "_domain", None)
            if d is not None:
                gs = getattr(d, "_grid_shape", None)
                if gs is not None:
                    return gs
        return None

    def __getattr__(self, key: str):
        if key.startswith("_"):
            raise AttributeError(key)
        # Boundary slicing (2-D spatial): left/right → x-axis, bottom/top → y-axis.
        # Derivative-first is the correct order for Neumann/Robin BCs:
        #   u.x.right (FD on full field then slice) ✓
        #   u.right   (field value at boundary)     ✓
        # Returns ScalarView so that further FD chaining is blocked (calling u.right.x
        # would take FD of a 1-point boundary slice, which gives incorrect results).
        if key in _BOUNDARY_SLICES:
            return ScalarView(self._expr[_BOUNDARY_SLICES[key]])
        cv = object.__getattribute__(self, "_coord_vars")
        seq = _parse_partial_sequence(key, cv)
        if seq is not None:
            return self._build_partial(seq)
        return getattr(object.__getattribute__(self, "_expr"), key)

    def _build_partial(self, seq):
        """Build a derivative node from a parsed name sequence.

        The sequence is consumed left-to-right.  Spatial runs of length 1 or 2
        collapse into a single :class:`Jacobian` / :class:`Hessian` node;
        temporal occurrences each become a :class:`TemporalDerivative`.  This
        yields the natural chained form for mixed spatiotemporal derivatives
        (e.g. ``"xt"`` → ``Jacobian(TemporalDerivative(u, t), [x_var], "fd")``).

        Returns a :class:`FieldViewWithPartials` (via ``_rewrap``) so that
        further boundary slicing chains correctly, e.g.::

            u.x.right   # FieldViewWithPartials(Jacobian) → ScalarView of right slice ✓
            u.t.left    # FieldViewWithPartials(TD) → ScalarView of left slice ✓
        """
        from . import Hessian, Jacobian, TemporalDerivative

        cv = object.__getattribute__(self, "_coord_vars")
        result = self._expr
        fd_scheme = getattr(self, "_bind_scheme", None) or (  # `.bind(..., scheme=jno.fd(...))`
            "spectral_basis" if _nodal_scheme(self._expr) == "spectral_basis" else "finite_difference"
        )

        i = 0
        n = len(seq)
        while i < n:
            name = seq[i]
            var = cv[name]
            is_temporal = getattr(var, "axis", None) == "temporal"
            if is_temporal:
                result = TemporalDerivative(result, var)
                i += 1
                continue

            # Spatial: greedily group with the next slot if it is also spatial
            # AND it is a (possibly different) spatial name; this collapses
            # `.xx`, `.yy`, `.xy` into a single Hessian per step.
            if i + 1 < n:
                next_name = seq[i + 1]
                next_var = cv[next_name]
                next_is_temporal = getattr(next_var, "axis", None) == "temporal"
                if not next_is_temporal:
                    if next_name == name:
                        # Repeated spatial: ∂²/∂var² via Hessian(trace=True)
                        result = Hessian(result, [var], fd_scheme, trace=True)
                    else:
                        # Mixed spatial: ∂²/∂var₁∂var₂ via Hessian(trace=False)
                        result = Hessian(result, [var, next_var], fd_scheme, trace=False)
                    i += 2
                    continue

            # Single spatial: ∂/∂var via Jacobian
            result = Jacobian(result, [var], fd_scheme)
            i += 1

        # Return FieldViewWithPartials (not plain ScalarView) so boundary attrs
        # like .right and .left chain correctly: u.x.right, u.t.left, etc.
        return self._rewrap(result)


# ---------------------------------------------------------------------------
# Named<View>WithPartials — partial-derivative-by-name (kwargs form)
# ---------------------------------------------------------------------------


def _make_named_with_partials_cls(view_cls):
    """Build a Named<view_cls>WithPartials class.

    Records ``{name: Variable}`` bindings, and resolves attribute access
    against sequences of registered names (up to 4th order) by chaining
    ``self._expr.d(var)`` and wrapping the result in ``view_cls``.
    """

    class NamedWithPartials(view_cls):
        """A view with coordinate names bound for attribute derivatives: what ``.bind(x=x, y=y)`` returns.

        Every operation of the underlying view kind is available; in addition an attribute made of
        bound names is a partial derivative: ``u.x`` is ``∂u/∂x``, ``u.xy`` is ``∂²u/∂x∂y``, ``u.t``
        the time derivative (up to fourth order). ``u.fd.x`` forces finite differences.

        Args:
            expr: the field Placeholder.
            coord_vars: name to Variable bindings, e.g. ``{"x": x, "y": y}``.
        """

        _base_view = view_cls

        def __init__(self, expr, coord_vars: dict) -> None:
            view_cls.__init__(self, expr)
            object.__setattr__(self, "_coord_vars", dict(coord_vars))

        def _rewrap(self, new_expr, other=None):
            """Preserve the ``coord_vars`` binding through arithmetic / ``.d``.

            So ``(u - source).x`` works just like ``u.x``: the result of
            arithmetic is still a ``Named<View>WithPartials`` and inherits
            the original ``{name: Variable}`` registration.

            If ``other`` is itself a ``Named*WithPartials``, its bindings are
            merged into ``self``'s — but only if every shared name maps to the
            *same* Variable. A conflicting name (e.g. ``u.bind(x=x1) + v.bind(x=x2)``)
            raises ``ValueError`` rather than silently picking one side, since
            ``(u + v).x`` would otherwise depend on operand order.
            """
            cv = object.__getattribute__(self, "_coord_vars")
            other_cv = getattr(other, "_coord_vars", None) if other is not None else None
            tie_tags = extra = None
            if other_cv:
                conflict = any(name in cv and cv[name] is not var for name, var in other_cv.items())
                if conflict and _bindings_on_two_meshes(cv, other_cv):
                    pass  # see FieldViewWithPartials._rewrap: each mesh keeps its own binding (`_coord_sets`)
                elif conflict and _is_periodic_tie_combination(
                    object.__getattribute__(self, "_expr"), getattr(other, "_expr", None)
                ):
                    # FEM periodic tie `u(A) - u(B)`: a constraint we never differentiate, so the
                    # `.x`-ambiguity guard does not apply. The BinaryOp discards the per-side views, so
                    # stash the two region tags here (the only place they survive) for jno.fem to read.
                    prior = getattr(self, "_periodic_tie", None)
                    if prior is not None:  # see the note in FieldViewWithPartials._rewrap
                        tie_tags, extra = prior, _tag_of_coord_vars(other_cv)
                    else:
                        tie_tags = (_tag_of_coord_vars(cv), _tag_of_coord_vars(other_cv))
                else:
                    merged = dict(cv)
                    for name, var in other_cv.items():
                        if name in merged and merged[name] is not var:
                            raise ValueError(
                                f"coord binding conflict for {name!r}: cannot combine "
                                f"two named views that map {name!r} to different "
                                f"Variables (left={merged[name]!r}, right={var!r}). "
                                f"Re-bind the result explicitly with .bind(...) to resolve."
                            )
                        merged[name] = var
                    cv = merged
            if tie_tags is None:
                # see the note in FieldViewWithPartials._rewrap: an operation on a stamped tie keeps
                # the stamp, because the outer op discards the tie's own view.
                tie_tags = getattr(self, "_periodic_tie", None) or getattr(other, "_periodic_tie", None)
            res = _with_scheme(type(self)(new_expr, cv), getattr(self, "_bind_scheme", None))
            object.__setattr__(res, "_coord_sets", _coord_sets_of(self, other))
            if tie_tags is not None:
                object.__setattr__(res, "_periodic_tie", tie_tags)
            extra = extra or getattr(self, "_tie_extra", None) or getattr(other, "_tie_extra", None)
            if extra is not None:
                object.__setattr__(res, "_tie_extra", extra)
            return res

        def __getattr__(self, key: str):
            if key.startswith("_"):
                raise AttributeError(key)
            cv = object.__getattribute__(self, "_coord_vars")
            seq = _parse_partial_sequence(key, cv)
            if seq is not None:
                from . import Hessian, TemporalDerivative

                result, i = self._expr, 0
                while i < len(seq):
                    var = cv[seq[i]]
                    scheme = getattr(self, "_bind_scheme", None) or _nodal_scheme(result)
                    if getattr(var, "axis", None) == "temporal" and str(scheme).split(":", 1)[0] in _NODAL_FAMILIES:
                        # `u.t` of a nodal field is the strong-form time derivative (as the scalar view builds
                        # it), which a march recognises; a Jacobian in the time coordinate is not.
                        result = TemporalDerivative(result, var)
                        i += 1
                        continue
                    if (
                        str(scheme).split(":", 1)[0] in _NODAL_FAMILIES
                        and i + 1 < len(seq)
                        and seq[i + 1] == seq[i]
                        and getattr(var, "axis", None) != "temporal"
                    ):
                        # `.xx` on a nodal field: the compact second difference, as the scalar view builds
                        # it. Chaining two first derivatives gave the wide gradient-of-gradient stencil
                        # (24 off the Laplacian at the boundary of a Kovasznay grid), and Newton diverged.
                        result = Hessian(result, [var], scheme, trace=True)
                        i += 2
                        continue
                    result = result.d(var, scheme=scheme)
                    i += 1
                if all(getattr(cv[name], "axis", None) == "temporal" for name in seq):
                    # A time derivative lives where the field is bound, so it keeps the binding (as the scalar
                    # field view's does): unbound, a vector equation `q.bind(...).t + ...` said nowhere where it
                    # holds, and an algebraic row beside it read as a pin.
                    return _with_scheme(type(self)(result, cv), getattr(self, "_bind_scheme", None))
                return _derivative_view(self, result)  # a spatial partial: the plain view, still bound
            return getattr(object.__getattribute__(self, "_expr"), key)

        @property
        def inside(self):
            """At a boundary face of a ``jno.fvm`` problem: this field read in the cell next to the face, where the view
            itself is the face's value. ``qb - G(qb.inside)`` gives the face its outer state from the inside one (an
            open outflow, an outlet at a back pressure, an inflow from a plenum, a valve closing into a wall)."""
            from . import InsideValue

            cv = object.__getattribute__(self, "_coord_vars")
            return _with_scheme(type(self)(InsideValue(self._expr), cv), getattr(self, "_bind_scheme", None))

        # No no-args ``grad()`` / ``laplacian()`` convenience methods —
        # tutorials write the explicit form ``u.xx + u.yy`` etc., which reads
        # like the math and is unambiguous about which axes participate.

        def __call__(self, *coords, **named):
            """The same field at other coordinates: ``u(*d.variable("initial"))`` or ``u(x=x0, t=t0)``.

            Every bound coordinate in the expression is replaced by the one given for it, and the result is
            bound to the new coordinates, so its ``.x`` / ``.t`` still work. A positional coordinate goes to
            the bound one on the same axis (``x``, ``y``, ``z`` by dimension, or time), whatever order the
            network takes its inputs in; a time coordinate with no bound counterpart (a steady binding) is
            left out. A keyword names the bound coordinate itself.
            """
            from . import Variable, substitute

            cv = object.__getattribute__(self, "_coord_vars")
            axis_of = lambda v: (getattr(v, "axis", "spatial"), tuple(getattr(v, "dim", None) or ()))
            new = dict(named)
            for v in coords:
                names = [n for n, b in cv.items() if axis_of(b) == axis_of(v)]
                if not names and getattr(v, "axis", "spatial") == "temporal":
                    continue
                if len(names) != 1 or names[0] in new:
                    raise TypeError(
                        f"calling a bound view: {v!r} matches no single bound coordinate of {sorted(cv)} "
                        "(or it is given twice); name it, e.g. u(x=x0, t=t0)."
                    )
                new[names[0]] = v
            extra = sorted(set(new) - set(cv))
            if extra or not new or not all(isinstance(v, Variable) for v in new.values()):
                raise TypeError(
                    f"calling a bound view takes coordinate Variables for its bound names {sorted(cv)}; "
                    f"got {sorted(new) if not extra else extra}."
                )
            expr = substitute(self._expr, {cv[n]: v for n, v in new.items()})
            return _with_scheme(type(self)(expr, {**cv, **new}), getattr(self, "_bind_scheme", None))

        @property
        def fd(self):
            """Finite-difference partial-derivative namespace.

            ``u.fd.x``, ``u.fd.xx``, ``u.fd.xy`` etc. mirror the attribute
            syntax of ``u.x`` / ``u.xx`` / ``u.xy`` but evaluate each partial
            via the finite-difference scheme instead of automatic
            differentiation.
            """
            return _SchemeProxy(self, "finite_difference")

    NamedWithPartials.__name__ = f"Named{view_cls.__name__}WithPartials"
    NamedWithPartials.__qualname__ = NamedWithPartials.__name__
    return NamedWithPartials


NamedScalarViewWithPartials = _make_named_with_partials_cls(ScalarView)
NamedVectorViewWithPartials = _make_named_with_partials_cls(VectorView)
NamedComplexViewWithPartials = _make_named_with_partials_cls(ComplexView)
NamedComplexVectorViewWithPartials = _make_named_with_partials_cls(ComplexVectorView)
NamedMatrixViewWithPartials = _make_named_with_partials_cls(MatrixView)
NamedVoigtViewWithPartials = _make_named_with_partials_cls(VoigtView)


# Populate the tuple now that all classes exist (used by _unwrap()).
_VIEW_TYPES = (ScalarView, VectorView, ComplexView, ComplexVectorView, MatrixView, VoigtView, FieldView)

# Dispatch table used by `_coords_dispatch` to pick the Named<View>WithPartials
# wrapper for each base view type.
_NAMED_PARTIALS_CLS_FOR = {
    ScalarView: NamedScalarViewWithPartials,
    VectorView: NamedVectorViewWithPartials,
    ComplexView: NamedComplexViewWithPartials,
    ComplexVectorView: NamedComplexVectorViewWithPartials,
    MatrixView: NamedMatrixViewWithPartials,
    VoigtView: NamedVoigtViewWithPartials,
}


__all__ = [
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
    "NamedComplexVectorViewWithPartials",
    "NamedMatrixViewWithPartials",
    "NamedVoigtViewWithPartials",
    "FieldView",
    "FieldViewWithPartials",
]


class _Modulus(ScalarView):
    """``abs(A)`` of a :class:`ComplexPair`: behaves as the modulus, but ``abs(A)**2`` is the exact Re^2 + Im^2."""

    def __init__(self, expr, square):
        super().__init__(expr)
        self._square = square

    def __pow__(self, other):
        if isinstance(other, (int, float)) and float(other) == 2.0:
            return self._square
        return super().__pow__(other)
