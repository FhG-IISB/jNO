from __future__ import annotations

"""
Internal FEM assembly utilities.

This module contains low-level helpers shared by the steady FEM route and the
transient semidiscrete-time route. It is intentionally not a public API.

Responsibilities:
- lower jNO weak-form symbols into assembly kernels,
- evaluate symbolic expressions at quadrature points inside volume/surface kernels,
- normalize Dirichlet data and prepare residual/Jacobian runtime objects.
"""
import contextvars as _contextvars
import hashlib as _hashlib
from collections import OrderedDict
from functools import partial
from typing import Any, Dict, List, Optional, Sequence, Tuple

import jax
import jax.experimental.sparse as jsparse
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from ...trace import (
    BinaryOp,
    Cellwise,
    Constant,
    Diff,
    DiffSlot,
    FrozenField,
    FunctionCall,
    Hessian,
    HistoryRef,
    Jacobian,
    Literal,
    ModelCall,
    OperationCall,
    OperationDef,
    Placeholder,
    RegionMask,
    Root,
    RootSlot,
    StateField,
    TagMask,
    TensorTag,
    TestFunction,
    Tracker,
    TrialFunction,
    Variable,
)
from ...utils.logger import get_logger
from .solver_helper import contains_node_type, iter_children


def _default_float_dtype():
    return jnp.asarray(0.0).dtype


def _lower_statefield_to_trial(expr, trial_cache=None):
    """Final safety pass: replace any remaining StateField with one shared TrialFunction.

    This is backend-side insurance for the Phase-1 NN-first weak route.
    """
    if trial_cache is None:
        trial_cache = {}

    if expr is None:
        return None

    if isinstance(expr, StateField):
        key = (int(expr.state_id), str(expr.name), tuple(expr.value_shape))
        if key not in trial_cache:
            trial_cache[key] = TrialFunction(name=expr.name, value_shape=expr.value_shape)
        return trial_cache[key]

    if isinstance(expr, BinaryOp):
        left = _lower_statefield_to_trial(expr.left, trial_cache)
        right = _lower_statefield_to_trial(expr.right, trial_cache)
        if left is not expr.left or right is not expr.right:
            return BinaryOp(expr.op, left, right)
        return expr

    if isinstance(expr, FunctionCall):
        new_args = []
        changed = False
        for a in expr.args:
            if isinstance(
                a,
                (
                    Literal,
                    Constant,
                    TensorTag,
                    Variable,
                    TestFunction,
                    TrialFunction,
                    Jacobian,
                    Hessian,
                    BinaryOp,
                    FunctionCall,
                    ModelCall,
                    OperationDef,
                    OperationCall,
                    Tracker,
                    StateField,
                ),
            ):
                na = _lower_statefield_to_trial(a, trial_cache)
                changed = changed or (na is not a)
                new_args.append(na)
            else:
                new_args.append(a)
        if changed:
            return expr.copy_with_args(new_args)
        return expr

    if isinstance(expr, ModelCall):
        new_args = []
        changed = False
        for a in expr.args:
            if isinstance(
                a,
                (
                    Literal,
                    Constant,
                    TensorTag,
                    Variable,
                    TestFunction,
                    TrialFunction,
                    Jacobian,
                    Hessian,
                    BinaryOp,
                    FunctionCall,
                    ModelCall,
                    OperationDef,
                    OperationCall,
                    Tracker,
                    StateField,
                ),
            ):
                na = _lower_statefield_to_trial(a, trial_cache)
                changed = changed or (na is not a)
                new_args.append(na)
            else:
                new_args.append(a)
        if changed:
            rebuilt = ModelCall(expr.model, new_args)
            rebuilt.op_id = expr.op_id
            return rebuilt
        return expr

    if isinstance(expr, OperationDef):
        new_expr = _lower_statefield_to_trial(expr.expr, trial_cache)
        if new_expr is not expr.expr:
            rebuilt = OperationDef.__new__(OperationDef)
            rebuilt.expr = new_expr
            rebuilt.input_vars = expr.input_vars
            rebuilt.name = getattr(expr, "name", None)
            rebuilt.op_id = expr.op_id
            return rebuilt
        return expr

    if isinstance(expr, OperationCall):
        new_args = []
        changed = False
        for a in expr.args:
            if isinstance(
                a,
                (
                    Literal,
                    Constant,
                    TensorTag,
                    Variable,
                    TestFunction,
                    TrialFunction,
                    Jacobian,
                    Hessian,
                    BinaryOp,
                    FunctionCall,
                    ModelCall,
                    OperationDef,
                    OperationCall,
                    Tracker,
                    StateField,
                ),
            ):
                na = _lower_statefield_to_trial(a, trial_cache)
                changed = changed or (na is not a)
                new_args.append(na)
            else:
                new_args.append(a)
        if changed:
            rebuilt = OperationCall(expr.operation, tuple(new_args))
            rebuilt.op_id = expr.op_id
            return rebuilt
        return expr

    if isinstance(expr, Jacobian):
        new_target = _lower_statefield_to_trial(expr.target, trial_cache)
        new_vars = []
        changed = new_target is not expr.target
        for v in expr.variables:
            if isinstance(
                v,
                (
                    Literal,
                    Constant,
                    TensorTag,
                    Variable,
                    TestFunction,
                    TrialFunction,
                    Jacobian,
                    Hessian,
                    BinaryOp,
                    FunctionCall,
                    ModelCall,
                    OperationDef,
                    OperationCall,
                    Tracker,
                    StateField,
                ),
            ):
                nv = _lower_statefield_to_trial(v, trial_cache)
            else:
                nv = v
            changed = changed or (nv is not v)
            new_vars.append(nv)
        if changed:
            return Jacobian(new_target, new_vars, expr.scheme)
        return expr

    if isinstance(expr, Hessian):
        new_target = _lower_statefield_to_trial(expr.target, trial_cache)
        new_vars = []
        changed = new_target is not expr.target
        for v in expr.variables:
            if isinstance(
                v,
                (
                    Literal,
                    Constant,
                    TensorTag,
                    Variable,
                    TestFunction,
                    TrialFunction,
                    Jacobian,
                    Hessian,
                    BinaryOp,
                    FunctionCall,
                    ModelCall,
                    OperationDef,
                    OperationCall,
                    Tracker,
                    StateField,
                ),
            ):
                nv = _lower_statefield_to_trial(v, trial_cache)
            else:
                nv = v
            changed = changed or (nv is not v)
            new_vars.append(nv)
        if changed:
            return Hessian(new_target, new_vars, expr.scheme, trace=expr.trace)
        return expr

    return expr


def _const_bc_fn(value):
    value = float(value)
    return lambda p, c=value: c


def _normalize_dirichlet_value(value, vec: int):
    """
    Normalize user Dirichlet data into value functions.

    Accepts None, scalar, callable, component list/tuple, or component dict.
    Returns one callable for scalar fields, a length-``vec`` list of callables for
    a fully specified vector field, or a partial ``{component_index: callable}`` dict
    when only some components are constrained (e.g. a roller/symmetry BC
    ``{"y": 0.0}`` pins only ``u_y`` and leaves the other components free).
    """
    if value is None:
        value = 0.0

    if vec < 1:
        raise ValueError(f"'vec' must be >= 1, got {vec}.")

    if callable(value):
        if vec == 1:
            return value
        return [value for _ in range(vec)]

    if np.isscalar(value):
        fn = _const_bc_fn(value)
        if vec == 1:
            return fn
        return [fn for _ in range(vec)]

    if isinstance(value, (list, tuple)):
        if len(value) != vec:
            raise ValueError(f"Dirichlet BC has {len(value)} entries, but vec={vec}.")
        out = []
        for v in value:
            if callable(v):
                out.append(v)
            elif np.isscalar(v):
                out.append(_const_bc_fn(v))
            else:
                raise TypeError("Dirichlet list/tuple entries must be callables or scalars.")
        if vec == 1:
            return out[0]
        return out

    if isinstance(value, dict):
        keymap = {"x": 0, "y": 1, "z": 2}
        # Partial spec: only the named components are constrained; the rest stay
        # free. (Zero-filling here would silently clamp the other components, which
        # breaks roller/symmetry BCs and conflicts at shared corner nodes.)
        out: dict[int, Any] = {}
        for k, v in value.items():
            c = keymap[k.lower()] if isinstance(k, str) else int(k)
            if c < 0 or c >= vec:
                raise ValueError(f"Component index {c} out of range for vec={vec}.")
            if callable(v):
                out[c] = v
            elif np.isscalar(v):
                out[c] = _const_bc_fn(v)
            else:
                raise TypeError("Dirichlet dict entries must be callables or scalars.")
        if vec == 1:
            return out.get(0, _const_bc_fn(0.0))
        return out

    raise TypeError(f"Unsupported Dirichlet BC value type: {type(value).__name__}")


# --------------------------------
# small expression-inspection helpers
# --------------------------------


def _strip_test_function_factor(expr):
    factors = []

    def collect_mul_factors(node):
        if isinstance(node, BinaryOp) and node.op == "*":
            collect_mul_factors(node.left)
            collect_mul_factors(node.right)
        else:
            factors.append(node)

    collect_mul_factors(expr)
    test_factors = [f for f in factors if isinstance(f, TestFunction)]
    if len(test_factors) != 1:
        return None

    coeff_factors = [f for f in factors if not isinstance(f, TestFunction)]
    if len(coeff_factors) == 0:
        return Literal(1.0)

    coeff = coeff_factors[0]
    for f in coeff_factors[1:]:
        coeff = BinaryOp("*", coeff, f)
    return coeff


def _is_simple_neumann_load(expr):
    if not contains_node_type(expr, TestFunction):
        return False
    if contains_node_type(expr, TrialFunction):
        return False
    if contains_node_type(expr, Jacobian):
        return False
    coeff = _strip_test_function_factor(expr)
    return coeff is not None


def _value_shape_num_components(value_shape) -> int:
    if value_shape is None or len(value_shape) == 0:
        return 1
    n = 1
    for s in value_shape:
        n *= int(s)
    return n


def _reshape_components_last(arr, value_shape):
    if value_shape is None or len(value_shape) == 0:
        return arr
    return jnp.reshape(arr, arr.shape[:-1] + tuple(value_shape))


def _drop_scalar_component_axis(grad_list):
    """Per-direction gradients of a ``value_shape == ()`` field, without a component axis.

    Each entry of ``grad_list`` is ``(n_quad, vec)`` and ``vec == 1`` for a scalar field, so the naive
    stack carries a phantom component axis: ``(n_quad, 1)`` for one direction, ``(n_quad, 1, n_dims)``
    for several. ``value_shape == ()`` says there is no component axis, so drop it — the value branch
    makes exactly the same promise for the field itself, and the TEST-function branch already uses this
    convention (``grads[..., d]``, stacked last), so trial and test now agree.

    In a weak term the phantom axis was harmless (``_prefix_align`` inserts singletons after the quad
    axis, absorbing it), which is why it survived. It is *not* harmless in a readout: an evolution
    formula like ``maximum(H.i(-1), 0.5*inner(grad(u,X), grad(u,X), 1))`` compares a genuinely scalar
    ``(n_quad,)`` buffer slice against a ``(n_quad, 1)`` energy and rank-broadcasts to
    ``(n_quad, n_quad)`` — the phase-field driving force, silently the wrong shape."""
    comps = [g[..., 0] for g in grad_list]
    return comps[0] if len(comps) == 1 else jnp.stack(comps, axis=-1)


def _component_basis(n_comp, value_shape, dtype, symmetric=False):
    """The one-hot basis of a field's components, ``(n_comp, *value_shape)``.

    A test function of a field with ``n_comp`` components is ``n_comp`` basis functions per node, the
    ``c``-th carrying a one in component ``c`` (row-major over ``value_shape``) and zeros elsewhere. For a
    vector field this is ``eye(n)``; for a matrix field ``(n, m)`` it is ``eye(n*m)`` reshaped to
    ``(n*m, n, m)``, so a contraction over the value axes (``inner(S, T, 2)``, ``trace(T)``, ``T[..., i, j]``)
    leaves the DOF-component axis, exactly as it does for a vector."""
    vs = tuple(value_shape or ())
    if symmetric:
        return _symmetric_basis(vs[0], dtype)  # (n(n+1)/2, n, n)
    if not vs:
        vs = (n_comp,)
    return jnp.reshape(jnp.eye(n_comp, dtype=dtype), (n_comp,) + vs)


def _is_symmetric_field(node) -> bool:
    """True for a square matrix field stored by its upper triangle (``symmetric=True``). Read from the
    instance dict: a trace node synthesises unknown attributes into nodes, so ``getattr`` would lie."""
    return bool(getattr(node, "__dict__", {}).get("symmetric", False))


def _is_constant_field(node) -> bool:
    """True for a constant unknown (``domain.unknown(..., constant=True)``): one value over the domain."""
    return bool(getattr(node, "__dict__", {}).get("_is_constant", False))


def _field_num_components(node) -> int:
    """Number of values STORED per node for ``node``'s field: ``n(n+1)/2`` for a symmetric ``n x n`` matrix,
    the product of ``value_shape`` otherwise."""
    vs = tuple(getattr(node, "value_shape", ()) or ())
    if _is_symmetric_field(node):
        n = int(vs[0])
        return n * (n + 1) // 2
    return _value_shape_num_components(vs)


def _symmetric_basis(n, dtype=None):
    """``E`` of shape ``(n(n+1)/2, n, n)``: stored value ``c`` (upper triangle, row-major -- ``xx, xy, yy`` in
    2-D, ``xx, xy, xz, yy, yz, zz`` in 3-D) is entry ``(i, j)`` AND ``(j, i)`` of the full matrix. The full
    matrix is ``sum_c s_c E_c``; a test function's ``c``-th basis matrix is ``E_c`` itself, so testing with it
    is testing with the symmetric part -- the Galerkin choice for a symmetric unknown."""
    iu, ju = np.triu_indices(int(n))
    E = np.zeros((iu.size, n, n))
    E[np.arange(iu.size), iu, ju] = 1.0
    E[np.arange(iu.size), ju, iu] = 1.0
    return jnp.asarray(E, dtype=dtype)


def _symmetric_storage_index(n, i, j) -> int:
    """Stored index of entry ``(i, j)`` of a symmetric ``n x n`` field (the upper-triangle slot of the pair)."""
    i, j = (i, j) if i <= j else (j, i)
    return int(i * n - i * (i - 1) // 2 + (j - i))


def _unpack_components(flat, node, axis=1):
    """The stored components on ``axis`` of ``flat`` -> the field's ``value_shape`` in their place.

    A full field reshapes; a symmetric one expands its ``n(n+1)/2`` stored values to the full ``n x n``
    matrix through :func:`_symmetric_basis`, so every expression downstream sees an ordinary matrix."""
    vs = tuple(getattr(node, "value_shape", ()) or ())
    axis = axis % flat.ndim
    if not _is_symmetric_field(node):
        # The components are contiguous on `axis`: split them in place. Moving the axis to the end and
        # back is the same values through two transposes, which under `jacfwd` XLA writes out.
        return jnp.reshape(flat, flat.shape[:axis] + vs + flat.shape[axis + 1 :])
    moved = jnp.moveaxis(flat, axis, -1)
    if _is_symmetric_field(node):
        out = jnp.tensordot(moved, _symmetric_basis(vs[0], moved.dtype), axes=([-1], [0]))  # (..., n, n)
    else:
        out = jnp.reshape(moved, moved.shape[:-1] + vs)
    nv = len(vs)
    return jnp.moveaxis(out, list(range(out.ndim - nv, out.ndim)), list(range(axis, axis + nv)))


def _flat_component_index(field, ints):
    """The flat (row-major) component a getitem key selects on a nodal field.

    A vector field takes one index, ``u[..., i]``. A matrix field takes one per axis, ``S[..., i, j]`` ->
    ``i * m + j``, which is where component ``(i, j)`` sits in the node-major DOF layout. A key with fewer
    indices than the field has axes selects a slice (a row of a matrix), not one component, so it raises
    rather than silently reading the last index alone."""
    vs = tuple(getattr(field, "value_shape", ()) or ())
    ints = [int(k) for k in ints]
    if len(vs) <= 1:
        return ints[-1]
    if len(ints) != len(vs):
        raise IndexError(
            f"jno.fem: a field with value_shape={vs} needs {len(vs)} indices to select one component "
            f"(e.g. S[{', '.join(['0'] * len(vs))}]); got {len(ints)}. A row of a matrix field is not a single "
            "component -- differentiate the components one at a time."
        )
    flat = 0
    for k, n in zip(ints, vs):
        if not -n <= k < n:
            raise IndexError(f"jno.fem: index {k} is out of range for an axis of length {n} (value_shape={vs}).")
        flat = flat * n + (k % n)
    if _is_symmetric_field(field):
        return _symmetric_storage_index(vs[0], ints[0] % vs[0], ints[1] % vs[1])
    return flat


def _expand_test_shape_vals(shape_vals, n_comp, value_shape=None, symmetric=False):
    if n_comp == 1:
        return shape_vals
    basis = _component_basis(n_comp, value_shape, shape_vals.dtype, symmetric)  # (n_comp, *value_shape)
    return shape_vals.reshape(shape_vals.shape + (1,) * basis.ndim) * basis[None, None]


def _infer_trial_metadata(expr) -> Dict[str, Any]:
    """
    Infer the FEM unknown metadata from TrialFunction nodes.

    Returns the unique trial symbol, its value shape, vector size, and whether
    the expression contains a TrialFunction.
    """
    trial_nodes = {}

    def walk(node):
        if node is None:
            return

        if isinstance(node, TrialFunction):
            trial_nodes[node.op_id] = node
            return

        for child in iter_children(node):
            walk(child)

    walk(expr)

    unique_trials = list(trial_nodes.values())
    if len(unique_trials) > 1:
        raise NotImplementedError(
            "The FEM assembler currently supports exactly one TrialFunction "
            "(scalar or vector valued). Multiple coupled FEM unknowns will "
            "come in the next refactor step."
        )

    trial = unique_trials[0] if unique_trials else None
    value_shape = getattr(trial, "value_shape", ()) if trial is not None else ()
    vec = _field_num_components(trial) if trial is not None else 1

    return {
        "trial": trial,
        "value_shape": value_shape,
        "vec": vec,
        "has_trial": trial is not None,
    }


def _infer_fields(expr) -> Tuple[List[Dict[str, Any]], Dict[Any, int]]:
    """All distinct trial *fields* in ``expr``, ordered by first appearance.

    A field is one coupled unknown (one ``fem_symbols()`` call — its trial and test
    share a ``field_key``). Returns ``(fields, field_key->index)`` where each field is
    ``{field_key, value_shape, vec, order}``. The index order is the single source of
    truth threaded into the per-field DOF blocks and the multi-field kernel.
    """
    fields: List[Dict[str, Any]] = []
    seen: Dict[Any, int] = {}

    def walk(node):
        if node is None:
            return
        if isinstance(node, TrialFunction):
            key = getattr(node, "field_key", node.op_id)
            if key not in seen:
                seen[key] = len(fields)
                vs = getattr(node, "value_shape", ())
                fields.append(
                    {
                        "field_key": key,
                        "value_shape": vs,
                        "vec": _field_num_components(node),
                        "symmetric": _is_symmetric_field(node),
                        "constant": _is_constant_field(node),
                        "order": int(getattr(node, "order", 1)),
                        "space": str(getattr(node, "space", "Lagrange")),
                        "region": getattr(node, "field_region", None),
                    }
                )
            return
        for child in iter_children(node):
            walk(child)

    walk(expr)
    if any(f["constant"] for f in fields):  # constants last -- the same order the native assembler uses
        fields = [f for f in fields if not f["constant"]] + [f for f in fields if f["constant"]]
        seen = {f["field_key"]: i for i, f in enumerate(fields)}
    return fields, dict(seen)


def _test_field_keys(expr) -> set:
    """The distinct test-field keys an additive weak term mentions.

    Split out of :func:`_test_field_index` so a caller that has to *report* the ambiguity can say
    which one it hit -- no test field reads very differently from several, and the fix differs too.
    """
    keys = set()

    def walk(node):
        if node is None:
            return
        if isinstance(node, TestFunction):
            keys.add(getattr(node, "field_key", node.op_id))
            return
        for child in iter_children(node):
            walk(child)

    walk(expr)
    return keys


def _test_field_index(expr, field_index: Dict[Any, int]) -> Optional[int]:
    """Index of the single test field in an additive weak term (or ``None``).

    Each additive term must contain exactly one test field (it determines the
    equation/row block); a term with zero or several distinct test fields is
    ambiguous and the caller errors."""
    keys = _test_field_keys(expr)
    if len(keys) != 1:
        return None
    return field_index.get(next(iter(keys)))


def _is_structural_zero(node) -> bool:
    """Is this additive sub-term identically zero by construction?

    The builtin ``sum()`` seeds its accumulation with the integer ``0``, so the most natural
    spelling of a vector source term -- ``sum(f[k] * v[k] for k in range(dim))`` -- reaches the
    classifier carrying a literal-zero sub-term alongside the real ones. Zero belongs to no
    equation block and changes no residual, so it is dropped rather than refused; refusing it
    rejects the spelling users reach for first and blames the absent test function for it.

    Deliberately narrow. Only a **concrete** literal zero counts, or a product with one. A value
    that is not known at build time (a tracer, a runtime parameter) is never structural even if it
    happens to be zero during a solve: that is a real term whose coefficient vanishes, and
    discarding it would drop physics rather than punctuation.
    """
    if isinstance(node, Literal):
        value = node.value
        if isinstance(value, jax.core.Tracer):
            return False
        return bool(np.all(np.asarray(value) == 0))
    if isinstance(node, BinaryOp) and node.op == "*":
        return _is_structural_zero(node.left) or _is_structural_zero(node.right)
    return False


def _expand_product_terms(node, sign: float = 1.0):
    """Distribute products/quotients over sums → a list of ``(sign, product_node)``.

    Used only as a fallback when a coupled weak term carries several test fields
    welded inside a product — e.g. the **real part of a complex weak form**, where
    a coefficient multiplies a sum that straddles two test fields,
    ``c·(u_r·p_r − u_i·q_i)``. Fully distributing yields ``c·u_r·p_r`` and
    ``−c·u_i·q_i``, each of which classifies to a single test field/equation block.
    The cross-product can grow, but weak-form terms are small and this runs only on
    the (rare) terms that would otherwise be rejected."""
    if isinstance(node, BinaryOp):
        if node.op == "+":
            return _expand_product_terms(node.left, sign) + _expand_product_terms(node.right, sign)
        if node.op == "-":
            return _expand_product_terms(node.left, sign) + _expand_product_terms(node.right, -sign)
        if node.op == "*":
            left = _expand_product_terms(node.left, 1.0)
            right = _expand_product_terms(node.right, 1.0)
            return [(sign * sl * sr, BinaryOp("*", lt, rt)) for sl, lt in left for sr, rt in right]
        if node.op == "/":
            # distribute the numerator only; the denominator is treated as a coefficient
            return [(s, BinaryOp("/", t, node.right)) for s, t in _expand_product_terms(node.left, sign)]
    return [(sign, node)]


def _gather_runtime_parameter_tags(node, out=None):
    """Collect names of trainable runtime parameters (ModelCall) used in a coeff."""
    from .parametric_helpers import _is_runtime_scalar_parameter, _parameter_name

    if out is None:
        out = []
    from .parametric_helpers import _is_global_scalar

    if _is_runtime_scalar_parameter(node) or _is_global_scalar(node):
        name = _parameter_name(node)
        if name not in out:
            out.append(name)
        return out
    for child in iter_children(node) or ():
        _gather_runtime_parameter_tags(child, out)
    return out


def _collect_region_mask_names(node, out=None):
    """Sorted-unique region names appearing as ``RegionMask`` leaves in a lowered expression/IR.

    Used so the volume kernel knows the per-cell mask layout and the assembler builds the matching
    masks (see ``_cell_region_mask``). Order is fixed by sorting so kernel and assembler agree."""
    if out is None:
        out = set()
    if isinstance(node, RegionMask):
        out.add(node.region)
    for child in iter_children(node) or ():
        _collect_region_mask_names(child, out)
    return out


def _collect_tag_mask_names(node, out=None):
    """Sorted-unique tag names appearing as ``TagMask`` leaves in a lowered expression/IR.

    The surface twin of :func:`_collect_region_mask_names`: the assembler uses it to build only the
    per-facet masks a term actually references."""
    if out is None:
        out = set()
    if isinstance(node, TagMask):
        out.add(node.tag)
    for child in iter_children(node) or ():
        _collect_tag_mask_names(child, out)
    return out


def region_membership_at(domain, region, X):
    """``(n,)`` bool: which of the points ``X`` (``(n, dim)``) lie in the named region, or ``None`` when the
    region is a mesh-file volume region (known per CELL only, no point membership).

    The geometric sources of a region, in the order :func:`_cell_region_mask` resolves them: a geometry
    part (``domain._source_regions``), a ``domain.tag`` predicate, a ``shape.regions`` sub-region (analytic
    CSG membership minus every higher-priority region). Used at cell centroids by the FEM assembly and at
    arbitrary sample points by RCWA's permittivity grid -- one rule, so the two cannot disagree."""
    X = np.asarray(X)
    dim = int(domain.dimension)
    src = getattr(domain, "_source_regions", {}) or {}
    preds = getattr(domain, "_tag_predicates", {}) or {}
    shape_regions = getattr(domain, "_shape_regions", {}) or {}
    if region in src:
        from shapely import contains_xy

        return np.asarray(contains_xy(src[region], X[:, 0], X[:, 1]), dtype=bool)
    elif region in preds:
        return np.asarray(preds[region](*[X[:, i] for i in range(dim)]), dtype=bool)
    elif region in shape_regions:
        # A shape.regions sub-region: analytic CSG membership of the point (2-D and 3-D),
        # MINUS every higher-priority region, because shape.regions lets regions overlap and resolves
        # them by declaration order -- a cell belongs to the FIRST region containing it, which is how
        # the mesh itself is labelled (`emit._to_meshio`).
        #
        # Without the subtraction these masks are not a partition, and `domain.by_region` (a sum of
        # RegionMask * value) silently double counts. The failure is quiet and physical rather than an
        # error: an enclosing background region -- e.g. a bounding rect declared last to pick up the
        # leftover void -- contains EVERY cell, so its coefficient is added to every other region's.
        # Measured on the furnace: the graphite-felt insulation ran at k = 0.5 + 0.186 instead of 0.5,
        # a 37% leak that pulled the whole crystal region 780 K cold.
        names = list(shape_regions)
        m = np.asarray(shape_regions[region].contains(X), dtype=bool)
        for earlier in names[: names.index(region)]:
            try:
                m &= ~np.asarray(shape_regions[earlier].contains(X), dtype=bool)
            except NotImplementedError as exc:
                raise NotImplementedError(
                    f"jno.fem per-region integration: region {region!r} is declared after {earlier!r}, "
                    f"so resolving it needs to exclude {earlier!r}'s cells -- but {earlier!r} has no "
                    f"closed-form point membership. Declare it first, or give it a CSG-representable "
                    f"shape."
                ) from exc
        return m
    return None


def _cell_region_mask(domain, region):
    """``(num_cells,)`` 0/1 indicator: a mesh cell is in ``region`` iff its **centroid** is.

    ``region`` is a geometry part (``domain._source_regions`` shapely polygon) or a ``domain.tag``
    predicate. Concrete (numpy/shapely), built once per assembly -- exact when the mesh respects the
    region boundaries (gmsh meshes each part separately, so no cell straddles a material interface).

    Classifies against the **assembly mesh** (the cell order the kernel vmaps over, stashed by
    ``_build_fem_problem``) so the per-cell mask aligns with the kernel's cells; falls back to the
    domain mesh only if no assembly mesh is recorded yet."""
    dim = int(domain.dimension)
    a_pts = getattr(domain, "_fem_assembly_points", None)
    a_cells = getattr(domain, "_fem_assembly_cells", None)
    if a_pts is not None and a_cells is not None:
        pts = np.asarray(a_pts)[:, :dim]
        cells = np.asarray(a_cells)
    else:
        mesh = domain.mesh
        pts = np.asarray(mesh.points)[:, :dim]
        from .fem_native import mesh_cell_type

        cells = np.asarray(mesh.cells_dict[mesh_cell_type(domain, dim)])
    centroids = pts[cells].mean(axis=1)  # (num_cells, dim)
    m = region_membership_at(domain, region, centroids)
    if m is not None:
        return np.asarray(m, dtype=bool).astype(np.float64)
    # A NAMED VOLUME REGION OF THE MESH FILE (a gmsh physical volume). Resolved last, so a
    # same-named `domain.tag` predicate keeps winning and nothing that worked before changes.
    #
    # Unlike the geometric sources (`region_membership_at`) this is exact membership, not centroid membership: the mesh
    # already records which cell belongs to which material, so there is nothing to classify.
    # That is the point -- a coordinate predicate evaluated at centroids for one purpose and at
    # quadrature points for another disagrees on cells straddling a material boundary.
    from ...domain.mesh_utils import mesh_cell_region_membership, p1_cells_dict, volume_cell_type

    membership = mesh_cell_region_membership(getattr(domain, "mesh", None), dim)
    if region not in membership:
        raise ValueError(
            f"jno.fem per-region integration: unknown region {region!r}. Define it with "
            f"domain.tag(name, predicate), a shape.regions() sub-region, or a geometry part, "
            f"or name a volume region of the mesh file. Mesh volume regions here: "
            f"{sorted(membership)}."
        )
    m = membership[region]
    if a_cells is not None:
        # The membership indexes the DOMAIN mesh; the mask must describe the cell order the
        # kernel vmaps over. Equal length is not enough -- a rebuild can produce the same count
        # in a different order, and the coefficient would then be permuted per cell rather than
        # wrong in a way anything notices. Compare the connectivity itself.
        _want = volume_cell_type(domain.mesh, dim)
        _dom_cells = np.asarray(p1_cells_dict(domain.mesh)[_want]) if _want else None
        if _dom_cells is None or not np.array_equal(np.asarray(a_cells), _dom_cells):
            raise ValueError(
                f"jno.fem per-region integration: region {region!r} comes from the mesh file's "
                f"cell sets, but the assembly mesh ({len(np.asarray(a_cells))} cells) is not the "
                f"domain mesh it was read from "
                f"({0 if _dom_cells is None else len(_dom_cells)} cells). Re-assemble after the "
                "mesh change so the two agree."
            )
    if not m.any():
        raise ValueError(
            f"jno.fem per-region integration: the mesh region {region!r} owns NO cell on this "
            "mesh, so its coefficient would contribute a silent zero. Check the region name "
            "against domain.avaiable_mesh_tags."
        )
    return np.asarray(m, dtype=bool).astype(np.float64)


def _gather_temporal_tags(node, out=None):
    """
    Collect temporal Variable tags used inside the kernels.

    These tags determine which time values must be passed through the
    batched volume-variable arrays during transient assembly.
    """
    if out is None:
        out = set()

    if isinstance(node, Variable) and getattr(node, "axis", None) == "temporal":
        out.add(str(node.tag))
        return out

    if isinstance(node, BinaryOp):
        _gather_temporal_tags(node.left, out)
        _gather_temporal_tags(node.right, out)
        return out

    if isinstance(node, FunctionCall):
        for a in node.args:
            if isinstance(
                a,
                (
                    Literal,
                    Constant,
                    TensorTag,
                    Variable,
                    TestFunction,
                    TrialFunction,
                    Jacobian,
                    Hessian,
                    BinaryOp,
                    FunctionCall,
                    ModelCall,
                    OperationDef,
                    OperationCall,
                    Tracker,
                    StateField,
                ),
            ):
                _gather_temporal_tags(a, out)
        return out

    if isinstance(node, Jacobian):
        _gather_temporal_tags(node.target, out)
        for v in node.variables:
            if isinstance(
                v,
                (
                    Literal,
                    Constant,
                    TensorTag,
                    Variable,
                    TestFunction,
                    TrialFunction,
                    Jacobian,
                    Hessian,
                    BinaryOp,
                    FunctionCall,
                    ModelCall,
                    OperationDef,
                    OperationCall,
                    Tracker,
                    StateField,
                ),
            ):
                _gather_temporal_tags(v, out)
        return out

    if isinstance(node, Hessian):
        _gather_temporal_tags(node.target, out)
        for v in node.variables:
            if isinstance(
                v,
                (
                    Literal,
                    Constant,
                    TensorTag,
                    Variable,
                    TestFunction,
                    TrialFunction,
                    Jacobian,
                    Hessian,
                    BinaryOp,
                    FunctionCall,
                    ModelCall,
                    OperationDef,
                    OperationCall,
                    Tracker,
                    StateField,
                ),
            ):
                _gather_temporal_tags(v, out)
        return out

    # Any other node (a `diff`, a `root`, a cellwise mean, a history read, ...) evaluates its children in the
    # same kernel, so a `tau` (or `tau.i(-1)`, a rate law's step) below it needs its slot as well; walking
    # only the arithmetic nodes above left it to fall through to the domain context and raise.
    from ...trace import Placeholder as _PlaceholderT

    if isinstance(node, _PlaceholderT):
        from .solver_helper import iter_children

        for child in iter_children(node) or ():
            _gather_temporal_tags(child, out)
    return out


def _runtime_parameter_value_from_internal_vars(local, name):
    """Read a runtime parameter scalar from volume_vars.

    Parameter values are packed AFTER the temporal values, so the volume_vars
    layout is:  [ temporal_tags ... , runtime_parameter_tags ... ].
    """
    temporal_tags = local.get("temporal_tags", ())
    param_tags = local.get("runtime_parameter_tags", ())
    volume_vars = local.get("volume_vars", ())
    if name not in param_tags:
        return None
    idx = len(temporal_tags) + param_tags.index(name)
    if idx >= len(volume_vars):
        return None
    arr = jnp.asarray(volume_vars[idx])
    flat = jnp.reshape(arr, (-1,))
    # Vector parameter: the whole vector; the form indexes it (k[i]) to a scalar coefficient.
    if name in local.get("vector_parameter_tags", ()):
        return flat
    if arr.ndim >= 2:
        # a nodal field parameter on a vector / tensor symbol: the cell's rows `(n_local, *value_shape)`, each
        # component interpolated with the field's shape functions, `(n_quad, *value_shape)` like a field value
        nodal = arr.reshape(arr.shape[0], -1)
        at_q = jnp.sum(local.get("shape_vals")[:, :, None] * nodal[None, :, :], axis=1)
        return _reshape_components_last(at_q, arr.shape[1:])
    # Scalar coefficient (incl. per-cell-constant): one value -> broadcast to quad.
    if flat.shape[0] == 1:
        return flat[0]
    # Node-based field coefficient: the kernel has gathered the cell's local nodal values
    # (size = nodes-per-element); interpolate to quadrature points with the field's
    # shape functions, mirroring the solution interpolation (shape_vals . nodal).
    # Returns (n_quad, 1) like a field value.
    shape_vals = local.get("shape_vals")  # (n_quad, n_local)
    cell_nodal = flat.reshape(flat.shape[0], 1)  # (n_local, 1)
    return jnp.sum(shape_vals[:, :, None] * cell_nodal[None, :, :], axis=1)


def _temporal_value_from_internal_vars(local, tag, dim_start=0, dim_end=1):
    """
    Read a temporal variable value from the batched volume-variable arrays.

    Returns None when the requested temporal tag is not part of the current
    kernel call.
    """
    temporal_tags = local.get("temporal_tags", ())
    volume_vars = local.get("volume_vars", ())

    if tag not in temporal_tags:
        return None

    idx = temporal_tags.index(tag)
    if idx >= len(volume_vars):
        raise IndexError(
            f"Temporal variable tag '{tag}' mapped to slot {idx}, but only {len(volume_vars)} volume_vars were provided."
        )

    arr = jnp.asarray(volume_vars[idx])
    # scalar / (1,) / (1,1) -> one scalar time for this assembly call
    t_scalar = jnp.reshape(arr, (-1,))[0]
    out = jnp.asarray([t_scalar])
    return out[dim_start:dim_end]


# --------------------------------
# Expression evaluation helpers
# --------------------------------


def _broadcast_ok(s1, s2) -> bool:
    """Whether two shapes broadcast under numpy rules (right-aligned, 1s stretch)."""
    for x, y in zip(reversed(s1), reversed(s2)):
        if x != y and x != 1 and y != 1:
            return False
    return True


#: Node types whose value varies over the quadrature points (or with the solution). A subtree with none of
#: them is a CONSTANT: it carries value axes only, no quadrature axis.
_VARYING_NODES = (
    Variable,
    TrialFunction,
    TestFunction,
    StateField,
    ModelCall,
    FrozenField,
    HistoryRef,
    Cellwise,
    RegionMask,
    TagMask,
    Tracker,
    OperationCall,
    DiffSlot,
    Root,
    RootSlot,
)


def _scalar_times_constant_matrix(a, b, left, right):
    """``s * M`` with ``s`` a per-point scalar and ``M`` a constant matrix: ``(n_quad, *M.shape)``.

    A per-point scalar is laid out ``(n_quad, 1)`` (its historical phantom axis) or ``(n_quad,)``, and a
    constant matrix has no quadrature axis at all. At equal rank :func:`_prefix_align` leaves them alone and
    plain broadcasting fails (``(14, 1) * (3, 3)``); at rank 1 it pads the scalar to ``(n_quad, 1)``, with
    the same result. Worse, both SUCCEED when ``n_quad`` equals the matrix's row count (three quadrature
    points times a 3 x 3 matrix) and return a 3 x 3 that is no longer per point. Shape alone cannot tell a constant from a per-point array, so the trace decides: the matrix side
    must contain no varying node. ``tr(A) / 3 * I`` (a deviator) is the case that needs it."""
    a, b = jnp.asarray(a), jnp.asarray(b)
    for s_, m_, s_node, m_node, flip in ((a, b, left, right, False), (b, a, right, left, True)):
        if (
            (s_.ndim == 1 or (s_.ndim == 2 and s_.shape[-1] == 1))  # (n_quad,) or (n_quad, 1): one value per point
            and m_.ndim == 2
            and min(m_.shape) > 1
            and not contains_node_type(m_node, _VARYING_NODES)
            and contains_node_type(s_node, _VARYING_NODES)
        ):
            s2 = s_.reshape(s_.shape[:1] + (1, 1))
            m2 = m_[None]
            return (m2, s2) if flip else (s2, m2)
    return a, b


def _prefix_align(a, b):
    """Broadcast-align two kernel quantities for an elementwise op.

    In the kernel, trial-derived quantities are laid out as ``(n_quad,
    *value)`` while test-derived ones carry extra leading test-DOF axes
    ``(n_quad, *dof, *value)`` (the per-DOF basis expansion). Their shared axis
    is the leading quadrature axis and their value axes are trailing, so when the
    ranks differ we pad the lower-rank operand with singleton axes **right after
    the quad axis** until the ranks match. The trailing value axes then align by
    normal right-broadcasting and the test-DOF axes broadcast against the inserted
    singletons. This mirrors the prefix-padding ``jno.np.inner`` already does, so
    arbitrary tensor algebra between trial- and test-derived quantities works
    (e.g. ``div(u) * div(phi)``), not just explicit contractions.

    Only activates when ranks differ (and both operands are arrays), so
    equal-rank expressions keep their exact current broadcasting.
    """
    a = jnp.asarray(a)
    b = jnp.asarray(b)
    if a.ndim == b.ndim or a.ndim == 0 or b.ndim == 0:
        return a, b

    lo, hi = (a, b) if a.ndim < b.ndim else (b, a)
    pad = (1,) * (hi.ndim - lo.ndim)

    # The usual reading: the low-rank operand shares the quadrature axis, so the singletons go
    # AFTER it and its own trailing axes stay value axes.
    quad_first = jnp.reshape(lo, lo.shape[:1] + pad + lo.shape[1:])
    if _broadcast_ok(quad_first.shape, hi.shape):
        return (quad_first, b) if a.ndim < b.ndim else (a, quad_first)

    # ... but a CONSTANT does not vary over the quadrature points, so it carries no quadrature axis
    # at all: every axis it has is a value axis. `jnp.array([1.0, 2.0])` against a per-point scalar is
    # the ordinary case -- a constant vector coefficient. Padding that on the left instead makes its
    # axes trailing, which is what they are.
    #
    # Reached ONLY when the reading above does not broadcast, i.e. only where this used to raise
    # `mul got incompatible shapes`. No expression that already evaluated can change value here.
    value_only = jnp.reshape(lo, pad + lo.shape)
    if _broadcast_ok(value_only.shape, hi.shape):
        return (value_only, b) if a.ndim < b.ndim else (a, value_only)

    # Neither reading works. If SWAPPING the low operand's first two axes would, it is component-first
    # -- what `jno.np.stack([f0, f1])` builds, since stack defaults to axis=0 while the value axis is
    # trailing everywhere here. Say that, rather than letting the raw broadcast error surface: it is
    # the same diagnosis the VPINN lowering gives for the same weak form, so one spelling means one
    # thing on both paths.
    if lo.ndim >= 2:
        moved = jnp.moveaxis(lo, 0, -1)
        cand = jnp.reshape(moved, moved.shape[:1] + pad + moved.shape[1:])
        if _broadcast_ok(cand.shape, hi.shape) or _broadcast_ok(moved.shape, hi.shape):
            raise ValueError(
                f"weak-form coefficient of shape {tuple(lo.shape)} is COMPONENT-FIRST against a "
                f"quantity of shape {tuple(hi.shape)}: its first two axes are the wrong way round. "
                "That is what `jno.np.stack([f0, f1])` builds, since stack defaults to axis=0. The "
                "value axis is trailing here, so write `jno.np.stack([f0, f1], axis=-1)`."
            )

    # Genuinely unalignable: fall through to the original alignment so the error is the one the
    # kernel has always raised, naming the real shapes.
    return (quad_first, b) if a.ndim < b.ndim else (a, quad_first)


def _field_slot_or_none(local, node):
    """Index into ``local["fields"]`` supplying ``node``'s basis, or ``None`` if no field supplies it.

    Its own key first; failing that, any field on the SAME space and order -- identical nodes,
    connectivity and shape functions on this mesh, so borrowing that slot is exact rather than an
    approximation. See :func:`_resolve_field_slot` for why a foreign key occurs at all.
    """
    idx = local["field_index"].get(getattr(node, "field_key", getattr(node, "op_id", None)))
    if idx is not None:
        return idx
    want_space = str(getattr(node, "space", "Lagrange")) or "Lagrange"
    want_order = int(getattr(node, "order", 1))
    for i, f in enumerate(local["fields"]):
        if int(f.get("order", 1)) == want_order and (str(f.get("space", "Lagrange")) or "Lagrange") == want_space:
            return i
    return None


def _slotless_p1_coefficient_or_raise(local, node):
    """Guard the one case that may read the top-level P1 shape data instead of a field-table slot.

    A frozen P1 coefficient in a form whose fields are all non-nodal -- an N1E problem whose source
    was computed elsewhere -- has no slot to borrow, since no field here is P1. The assembler still
    supplies P1 shape data at the top level for exactly this, so it is read from there.

    Everything else that lands slotless is refused. A frozen coefficient declaring a HIGHER space
    gets :func:`_resolve_field_slot`'s message, because answering it with P1 data would gather the
    wrong nodes -- a P2 field has edge nodes a P1 basis never sees. A node that is not frozen at all
    is an assembler bug, and gets the field-table message.
    """
    _coefficient_only_or_raise(local, node, getattr(node, "field_key", getattr(node, "op_id", None)))
    want_space = str(getattr(node, "space", "Lagrange")) or "Lagrange"
    if want_space != "Lagrange" or int(getattr(node, "order", 1)) != 1:
        _resolve_field_slot(local, node)  # raises: names the space, and what to do about it


def _resolve_field_slot(local, node):
    """Index into ``local["fields"]`` supplying ``node``'s basis, resolving a FOREIGN field by space.

    Normally a node's ``field_key`` is one of this form's unknowns and resolves directly. A frozen
    coefficient carrying another form's solved values (``jno.precond.form`` over one field, with a
    second field's values as data) has a key this form never registered. It declares its own
    ``space``/``order``, and any field here with the same pair has identical nodes, connectivity and
    shape functions on this mesh -- so borrowing that slot is exact.

    Raises rather than guessing when no such field exists: gathering P2 values through a P1 slot
    would read the wrong nodes and return a plausible, wrong operator. The companion check in
    ``fem_native._frozen_field_basis_index`` refuses the same case at gather time with the fuller
    message; this is the kernel-side guard for the paths that reach here first.
    """
    idx = _field_slot_or_none(local, node)
    if idx is not None:
        return idx
    want_space = str(getattr(node, "space", "Lagrange")) or "Lagrange"
    want_order = int(getattr(node, "order", 1))
    raise NotImplementedError(
        f"jno.fem: a field on a {want_space} order-{want_order} space is used in a form whose own "
        "fields do not include that space, so there is no basis to evaluate it on. This is usually a "
        "frozen coefficient (ui.freeze(values)) from a different space than the auxiliary form's "
        "unknown -- project it onto the form's space first, or write the form over a matching field."
    )


def _coefficient_only_or_raise(local, node, key):
    """A missing ``field_index`` entry is legitimate for exactly ONE node kind: a :class:`FrozenField`
    used as a coefficient, whose values ride ``local["frozen_fields"]`` rather than the field table.

    For any other node a missing key is a BUG -- a trial/test function that never made it into the
    field table -- and falling back to the top-level P1 shape data would answer with a silently wrong
    basis instead of failing. Raise there, exactly as ``field_index[key]`` used to.
    """
    if isinstance(node, FrozenField):
        return
    raise KeyError(
        f"jno.fem: field key {key!r} ({type(node).__name__}) is not in this problem's field table "
        f"{list(local.get('field_index') or {})}. Only a frozen COEFFICIENT field may be absent from "
        "it; a trial or test function must be present, so this is an assembler bug rather than a "
        "usage error -- refusing to fall back to the P1 shape data and answer with the wrong basis."
    )


def _field_data(local, node):
    """``(shape_vals, shape_grads, cell_sol)`` for ``node``'s field.

    A multi-field kernel puts per-field arrays in ``local["fields"]`` (indexed by
    field index) and a ``field_key -> index`` map in ``local["field_index"]``. A
    single-field kernel has neither, so this falls back to the flat ``local`` entries
    — leaving the single-field evaluation path byte-identical."""
    fields = local.get("fields")
    if fields is None:
        return local["shape_vals"], local.get("shape_grads"), local.get("cell_sol")
    idx = _field_slot_or_none(local, node)
    if idx is None:
        # A COEFFICIENT-ONLY field: a FrozenField whose source is not among this problem's solved
        # unknowns, and whose space no field here supplies (an N1E form reading a P1 source computed
        # elsewhere). It borrows the top-level P1 shape data the assembler supplies for coefficients.
        # `cell_sol` is None -- a frozen field carries its values via ``local["frozen_fields"]``,
        # never the live state.
        _slotless_p1_coefficient_or_raise(local, node)
        return local["shape_vals"], local.get("shape_grads"), None
    fd = fields[idx]
    return fd["shape_vals"], fd["shape_grads"], fd["cell_sol"]


def _sumfact_slot(local, node):
    """``node``'s field slot when the field is evaluated by sum factorisation -- a Lagrange ``Q_k`` field on a
    quadrilateral / hexahedron, see :class:`fem_lagrange.TensorFactors` -- else ``None``."""
    fields = local.get("fields")
    if fields is None:
        return None
    idx = _field_slot_or_none(local, node)
    if idx is None:
        return None
    fd = fields[idx]
    if fd.get("sumfact") is None or fd.get("cell_sol") is None:
        return None
    return fd


def _sumfact_memo(fd, key, build):
    """``build(cell_sol)``, computed once per slot and cell solution.

    ``u.x``, ``u.y`` and ``u.z`` are three nodes of the trace and each asks for the field's gradient: computed
    per node, the forward pass ran the three axis contractions three times, and -- what no compiler pass can
    merge afterwards -- reverse mode pulled each direction back through its own transposed pass (measured on a
    Q5 hexahedral Poisson: 18 contractions and 9 scatters per apply where 6 and 1 do). One shared array has its
    cotangents summed first and is pulled back once. The memo is tied to the ``cell_sol`` it was built from, so
    a slot copied for another solution (the seeded test function) does not inherit it."""
    cs = fd["cell_sol"]
    memo = fd.get(key)
    if memo is None or memo[0] is not cs:
        memo = (cs, build(cs))
        fd[key] = memo
    return memo[1]


def _sumfact_values(local, node):
    """``(n_quad, vec)``: ``Σ_n φ_n(ξ_q) cell_sol[n]`` by 1-D contractions, or ``None`` (use the tables)."""
    fd = _sumfact_slot(local, node)
    if fd is None:
        return None
    return _sumfact_memo(fd, "_sf_values", fd["sumfact"][0].values)


def _sumfact_grads(local, node):
    """``(n_quad, vec, dim)``: ``Σ_n ∂φ_n/∂x(ξ_q) cell_sol[n]`` by 1-D contractions, or ``None``."""
    fd = _sumfact_slot(local, node)
    if fd is None:
        return None
    factors, K = fd["sumfact"]
    return _sumfact_memo(fd, "_sf_grads", lambda cs: factors.grads(cs, K))


def _frozen_cell_values(local, node):
    """This cell's frozen nodal slice ``(n_local, vec)`` for a :class:`FrozenField`.

    The native kernel gathers each frozen field's per-cell nodal values (a compile-time
    constant -- no ``args`` threading, no ``jacfwd`` tangent) into
    ``local["frozen_fields"][frozen_id]``; here we just read it back to interpolate the
    known value / contract the known gradient with the field's shape data."""
    table = local.get("frozen_fields")
    if table is None or node.frozen_id not in table:
        raise NotImplementedError(
            "A frozen field (ui.freeze(values)) was used in a weak form assembled by a path that does "
            "not thread frozen fields. It is currently wired for the native steady/linear volume path."
        )
    return table[node.frozen_id]


def _coef_slot(local, key, what):
    """The field slot of a coefficient field on its own element space (a frozen N1E / RT / P_k / DG field or
    such a field parameter): ``{shape_vals, shape_grads, cell_sol, space}`` with the KNOWN cell values as
    ``cell_sol``, built by the non-nodal assembler (``local["coef_fields"]``). Raises where it is absent."""
    table = local.get("coef_fields")
    if not table or key not in table:
        raise NotImplementedError(
            f"jno.fem: {what} lives on its own element space (N1E / N2E / RT / DG / P_k), which is evaluated "
            "in VOLUME terms of the non-nodal assembler (a form with such an unknown). This assembly path "
            "(a boundary term, or the nodal Lagrange / 1-D assembler) does not thread it."
        )
    return table[key]


def _slot_value(slot, value_shape):
    """A field's value at the quad points from its slot -- the TrialFunction rule, slot data in place of the
    live solution."""
    vals, cell_sol = slot["shape_vals"], slot["cell_sol"]
    if slot["space"] != "Lagrange":
        return jnp.einsum("qn,n->q", vals, cell_sol) if vals.ndim == 2 else jnp.einsum("qnc,n->qc", vals, cell_sol)
    flat = jnp.sum(vals[:, :, None] * cell_sol[None, :, :], axis=1)
    return flat[..., 0] if len(value_shape) == 0 else _reshape_components_last(flat, value_shape)


def _slot_gradient(slot, value_shape, dims):
    """d(field)/d(x_dims) at the quad points from its slot -- the TrialFunction rule."""
    grads, cell_sol = slot["shape_grads"], slot["cell_sol"]
    if slot["space"] != "Lagrange":
        g = jnp.stack([grads[..., d] for d in dims], axis=-1)
        contracted = jnp.einsum("qn...,n->q...", g, cell_sol)
        return contracted[..., 0] if len(dims) == 1 else contracted
    grad_list = [jnp.sum(grads[:, :, d : d + 1] * cell_sol[None, :, :], axis=1) for d in dims]
    if len(value_shape) == 0:
        return _drop_scalar_component_axis(grad_list)
    flat = grad_list[0] if len(dims) == 1 else jnp.stack(grad_list, axis=-1)
    if len(dims) == 1:
        return _reshape_components_last(flat, value_shape)
    return jnp.reshape(flat, flat.shape[:1] + tuple(value_shape) + (len(dims),))


def _is_space_frozen(node, local=None) -> bool:
    """A frozen field evaluated from a coefficient slot: one on its own element space (anything but P1
    Lagrange), or any frozen field the caller put a slot in for (an integral over a domain does, for all)."""
    if not isinstance(node, FrozenField):
        return False
    if local is not None and ("frozen", node.frozen_id) in (local.get("coef_fields") or {}):
        return True
    if str(node.space).upper() == "LAGRANGE" and local is not None and node.frozen_id in (local.get("frozen_fields") or {}):
        # Its nodal values are gathered for this cell (a previous-step field of a P2 unknown, delivered on
        # the load-path channel): read it on the source field's own basis, whatever its order.
        return False
    return not (str(node.space).upper() == "LAGRANGE" and int(node.order) == 1)


def _field_hess(local, node):
    """Physical shape-function Hessian ``(n_quad, n_dof, dim, dim)`` for ``node``'s field, or ``None`` if
    its element does not tabulate second derivatives (only nodal Lagrange does). Mirrors :func:`_field_data`."""
    fields = local.get("fields")
    if fields is None:
        return local.get("shape_hess")
    idx = _field_slot_or_none(local, node)
    if idx is None:
        # Coefficient-only field: no slot to borrow, and P1 tabulates no second derivative anyway.
        _slotless_p1_coefficient_or_raise(local, node)
        return None
    return fields[idx].get("shape_hess")


def _field_space(local, node):
    """Element family of ``node``'s field (``"Lagrange"`` default).

    Non-nodal families (``"RT"``, ...) are assembled by the native push-forward path
    (:mod:`fem_nonnodal`), which tags each ``local["fields"]`` entry with its ``space`` and
    supplies *physical* (push-forward) shape data. The value branches below switch on this so
    the Lagrange path stays byte-identical (a single-field Lagrange kernel has no ``fields``)."""
    fields = local.get("fields")
    if fields is None:
        return local.get("space", "Lagrange")
    idx = _field_slot_or_none(local, node)
    if idx is None:
        # A COEFFICIENT-ONLY field with no slot to borrow IS nodal Lagrange -- which is also the
        # default, so the value branches downstream take the same path as any P1 coefficient.
        _slotless_p1_coefficient_or_raise(local, node)
        return "Lagrange"
    return fields[idx].get("space", "Lagrange")


def _eval_frozen_coefficient(domain, model, local):
    """Value of a ``.freeze()``d (known) coefficient at the kernel's quadrature points.

    The known value is supplied via ``.initialize`` and read here at assembly time:

    * a **coordinate function** ``(x, y[, z]) -> value`` (``.initialize(lambda x, y: ...)``) is called
      on the physical quadrature coordinates — identical to ``jno.fn`` — and may return a scalar or a
      vector (tuple / last-axis array) field;
    * a **scalar constant** (``.initialize(0.8)``) is returned as-is.

    A raw per-node value array is *not* supported (turning scattered nodal data into a coefficient
    needs mesh interpolation — use ``jno.fn`` or a function instead); a frozen parameter with no value
    fails loud."""
    fn = getattr(model, "_initializer_fn", None)
    if fn is not None:  # coordinate function, evaluated at the quad points (like jno.fn)
        import inspect

        try:
            params = set(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            params = set()
        if {"key", "shape"} & params:  # a JAX initializer (key, shape, dtype), not a coordinate fn
            raise ValueError(
                "jno.fem: a frozen (.freeze()d) coefficient takes a *scalar* or a coordinate function "
                "(x, y[, z]) -> value — not a JAX initializer. For a uniform value use .initialize(<number>); "
                "JAX initializers (jax.nn.initializers.*) are for *trainable* parameters."
            )
        qp = local["physical_quad_points"]
        dim = int(getattr(domain, "dimension", qp.shape[-1]))
        return jnp.asarray(fn(*(qp[..., i] for i in range(dim))))

    weight = getattr(model, "_weight_tree", None)
    if weight is not None:
        arr = jnp.asarray(weight)
        if arr.ndim == 0:  # scalar constant
            return arr
        raise NotImplementedError(
            "jno.fem: a frozen (.freeze()d) coefficient must be a constant or a (x, y[, z]) -> value "
            "function — a raw per-node array is not supported (use jno.fn(...) or a function)."
        )

    raise ValueError(
        f"jno.fem: frozen parameter {getattr(model, '_parameter_name', '<param>')!r} has no value — "
        "call .initialize(<scalar or (x, y[, z]) -> value function>) before .freeze()."
    )


def _call_neural_coefficient(model, module, arg_vals, local):
    """Evaluate one neural coefficient (``jno.nn.wrap(net)`` inside a weak form) at the quad points.

    ``arg_vals`` are the network's arguments already evaluated by ``_eval_integrand`` — coordinate
    Variables arrive as ``(n_quad, 1)`` slices of the physical quadrature points, an interpolated
    trial value as ``(n_quad, c)``, its gradient as ``(n_quad, len(dims))`` — so ``k(x)``, ``k(u)``
    and ``k(∇u)`` all share this call. Everything is normalised to a ``(n_quad, feat)`` batch (the
    same convention as the point-cloud evaluator ``TraceEvaluator._eval_flax_module_call``, which
    foundax MLPs concatenate internally), cast to the model's explicit ``.dtype`` opt-in when set,
    and the network output is returned as ``(n_quad, k)`` — the shape a nodal field parameter
    returns, so it composes with test-expanded factors via ``_prefix_align`` identically.

    ``module`` is the *current* weight pytree threaded through the runtime ``args`` (a
    ``ModelWeights`` slot), so under ``jax.jacfwd`` w.r.t. the cell DOFs a trial-dependent argument
    carries tangents straight through the network — ∂k(u)/∂u enters the element Jacobian
    automatically — and under the outer training loop the weights are the crux-recombined
    trainable leaves, so gradients reach the optimizer.

    Neural-coefficient support follows the unsupervised coefficient/constitutive-recovery setting
    of NN-EUCLID (M. Flaschel, S. Kumar, L. De Lorenzis, "NN-EUCLID: Deep-learning hyperelasticity
    without stress data", J. Mech. Phys. Solids 165 (2022) 105076, §2.2–2.3) and Tartakovsky et
    al., "Learning Parameters and Constitutive Relationships with Physics-Informed Deep Neural
    Networks" (Water Resour. Res. 56, 2020, §2).
    """
    n_quad = int(local["physical_quad_points"].shape[0])

    def _as_quad_batch(v):
        v = jnp.asarray(v)
        if v.ndim == 0:
            return jnp.broadcast_to(v.reshape(1, 1), (n_quad, 1))
        if v.ndim == 1:
            if v.shape[0] == n_quad:
                return v.reshape(n_quad, 1)
            if v.shape[0] == 1:
                return jnp.broadcast_to(v.reshape(1, 1), (n_quad, 1))
        if v.ndim == 2 and v.shape[0] == n_quad:
            return v
        if v.ndim == 2 and v.shape[0] == 1:
            return jnp.broadcast_to(v, (n_quad, v.shape[1]))
        raise NotImplementedError(
            "jno.fem: a neural coefficient's arguments must be per-quad-point values (coordinates, "
            f"the trial or its derivatives, scalars); got an argument of shape {v.shape}. A test "
            "function cannot appear inside a network argument."
        )

    vals = [_as_quad_batch(v) for v in arg_vals]

    # Mixed precision: honour an explicit Model.dtype() opt-in exactly like the point evaluator —
    # cast floating inputs so the net computes in its declared dtype; a plain-f32 net under x64
    # promotes through the surrounding arithmetic instead.
    compute_dtype = getattr(model, "_dtype", None)
    if compute_dtype is not None:
        vals = [
            v.astype(compute_dtype) if jnp.issubdtype(v.dtype, jnp.floating) and v.dtype != compute_dtype else v
            for v in vals
        ]

    out = module(*vals)
    if hasattr(out, "output"):  # structured foundation-model outputs
        out = out.output
    out = jnp.asarray(out)
    if out.ndim == 0:
        return jnp.broadcast_to(out.reshape(1, 1), (n_quad, 1))
    if out.ndim == 1 and out.shape[0] == n_quad:
        return out.reshape(n_quad, 1)
    if out.ndim == 2 and out.shape[0] == n_quad:
        return out
    raise NotImplementedError(
        f"jno.fem: a neural coefficient must return one value (or a feature vector) per quadrature "
        f"point — got output shape {out.shape} for {n_quad} quad points."
    )


def _root_memo_get(local, node):
    """A `root` solved once per evaluation: the residual of a return map reads its multiplier many times
    (stress, flow direction, every state update), and the FEM evaluator has no node memo. Keyed by node identity
    AND the JAX trace, so a value is never reused in another trace (a nested jvp/grad/vmap)."""
    from ...trace_evaluator import _trace_state

    memo = local.setdefault("__root_memo__", {})
    hit = memo.get(id(node))
    ts = _trace_state()
    if hit is not None and hit[0] == ts:
        return memo, ts, hit[1]
    return memo, ts, None


def _eval_root(domain, node, local):
    """``x`` with ``R(x) = 0`` at every quadrature point (:func:`jno.np.root`).

    The residual is an ordinary JAX function of the injected unknown, ``(n_quad, *value_shape)`` in and out, with
    the points independent (a batch axis, as for ``diff``). Newton runs in a ``lax.while_loop`` on the flattened
    per-point unknown ``(n_quad, n)``: the per-point Jacobian is ``n`` JVPs with a basis vector each, never a
    ``(n_quad, n, n_quad, n)`` jacfwd, and the per-point solve is closed-form up to ``n = 3``. ``custom_root`` gives
    the implicit derivative. A point whose step is still above ``tol * (1 + |x|)`` after ``maxiter`` steps is NaN."""
    memo, ts, hit = _root_memo_get(local, node)
    if hit is not None:
        return hit
    from .small_linalg import small_inv

    vs = tuple(node.value_shape)
    n = int(np.prod(vs)) if vs else 1
    nq = int(local["physical_quad_points"].shape[0])
    dtype = jnp.asarray(local["physical_quad_points"]).dtype

    from ...trace import Placeholder as _Ph

    if hasattr(node.x0, "_expr") or isinstance(node.x0, _Ph):
        x0v = _eval_integrand(domain, getattr(node.x0, "_expr", node.x0), local)
    else:
        x0v = jnp.asarray(node.x0, dtype=dtype)
    try:
        X0 = jnp.broadcast_to(jnp.reshape(x0v, x0v.shape[:1] + vs) if x0v.ndim > len(vs) else x0v, (nq,) + vs)
    except (ValueError, TypeError):
        raise ValueError(
            f"jno.np.root: the start x0 has shape {tuple(jnp.shape(x0v))}, which does not fit the unknown's "
            f"per-point shape {vs}."
        ) from None
    X0 = jnp.reshape(X0.astype(dtype), (nq, n))

    def R(Xf):
        """Flattened residual (n_quad, n) of the flattened unknown (n_quad, n)."""
        val = jnp.reshape(Xf, (nq,) + vs)
        sub = {**(local.get("__root_slots__") or {}), node.slot.key: val}
        out = _eval_integrand(domain, node.target, {**local, "__root_slots__": sub, "__root_memo__": {}})
        out = jnp.asarray(out)
        r = len(vs)
        # Component-first, as `jno.np.stack([r0, r1])` builds it from per-point scalars: (*vs, n_quad, 1).
        if r and out.ndim == r + 2 and out.shape[:r] == vs and out.shape[r] == nq and out.shape[-1] == 1:
            out = jnp.moveaxis(out[..., 0], r, 0)
        if out.ndim >= 1 and out.shape[0] == nq and out.size == nq * n:
            return jnp.reshape(out, (nq, n)).astype(dtype)  # point-first: (n_quad, *vs), or (n_quad, 1) for a scalar
        if out.size == n and (out.ndim == 0 or out.shape[0] != nq):  # the same residual at every point
            return jnp.broadcast_to(jnp.reshape(out, (1, n)), (nq, n)).astype(dtype)
        raise ValueError(
            f"jno.np.root: the residual has shape {tuple(out.shape)} at {nq} quadrature points, which is not one "
            f"value of the unknown's shape {vs} per point. Build it from the unknown's components and stack them: "
            "`jno.np.stack([r0, r1])`."
        )

    eye = jnp.eye(n, dtype=dtype)

    def point_jac(lin):
        """(n_quad, n, n): column j is the linear map applied to the j-th basis vector at every point."""
        cols = [lin(jnp.broadcast_to(eye[j], (nq, n))) for j in range(n)]
        return jnp.stack(cols, axis=-1)

    def point_solve(J, b):
        if n == 1:
            return b / J[..., 0]
        if n <= 3:
            return jnp.einsum("qij,qj->qi", small_inv(J), b)
        return jnp.linalg.solve(J, b[..., None])[..., 0]

    tol, maxiter = node.tol, node.maxiter

    def solve(f, x_init):
        def cond(c):
            k, _x, done = c
            return (k < maxiter) & ~jnp.all(done)

        def body(c):
            k, x, done = c
            r, lin = jax.linearize(f, x)
            dx = point_solve(point_jac(lin), -r)
            x_new = jnp.where(done[:, None], x, x + dx)
            small = jnp.max(jnp.abs(dx), axis=-1) <= tol * (1.0 + jnp.max(jnp.abs(x_new), axis=-1))
            return k + 1, x_new, done | (small & jnp.all(jnp.isfinite(x_new), axis=-1))

        _k, x, done = jax.lax.while_loop(cond, body, (0, x_init, jnp.zeros((nq,), dtype=bool)))
        return jnp.where(done[:, None], x, jnp.nan)  # a point that never converged poisons what reads it

    def tangent_solve(g, y):
        return point_solve(point_jac(g), y)

    X = jax.lax.custom_root(R, X0, solve, tangent_solve)
    out = jnp.reshape(X, (nq,) + vs)
    memo[id(node)] = (ts, out)
    return out


#: The node memo of the integrand evaluation in progress (see :func:`_eval_integrand`); ``None`` outside one.
_EVAL_MEMO = _contextvars.ContextVar("jno_fem_eval_memo", default=None)


class eval_scope:
    """One node memo across several :func:`_eval_integrand` calls: inside it, a node evaluated in the SAME
    ``local`` dict and trace is computed once for all of them. A kernel that evaluates several terms against one
    ``local`` (the seeded element residual of a fused or multi-field kernel) shares their common subexpressions
    this way -- a return map read by the force balance and by the heat equation. Only for a ``local`` that is
    not changed in place inside the scope. Nested scopes join the outermost."""

    __slots__ = ("_token",)

    def __enter__(self):
        self._token = _EVAL_MEMO.set({}) if _EVAL_MEMO.get() is None else None
        return self

    def __exit__(self, *exc):
        if self._token is not None:
            _EVAL_MEMO.reset(self._token)
        return False


def _eval_integrand(domain, node, local):
    """Evaluate ``node`` in the kernel context ``local``, each node ONCE per evaluation.

    The tree walk below reads a shared subexpression at every reference, and the copies multiply along the tree
    (``dev(A)`` reads ``A`` twice, a stress reads its strain three times, a flow direction ``xi / |xi|`` doubles
    that again). XLA merges identical operations in a program compiled on its own, but not inside a
    ``while_loop`` body, where a Newton step evaluates its tangent: a finite-strain return map ran its per-point
    ``eigh`` hundreds of times per tangent. So the value of a node is kept for the rest of the outermost call,
    keyed by the node, the EXACT ``local`` dict and the JAX trace. A slot override (``root``, ``diff``) always
    builds a new ``local`` dict, so it never sees a value computed with other slot values; a value computed in
    one trace is never handed to another (an inner jvp/vmap/loop body, or back out of it). The memo holds the
    node and the dict, so neither id can be reused while it lives, and it is dropped when the outermost call
    returns, so a kernel that refills its ``local`` in place between calls starts fresh."""
    memo = _EVAL_MEMO.get()
    if memo is None:
        token = _EVAL_MEMO.set({})
        try:
            return _eval_integrand(domain, node, local)
        finally:
            _EVAL_MEMO.reset(token)
    if isinstance(node, (Literal, Constant)) or not isinstance(node, Placeholder):
        return _eval_integrand_node(domain, node, local)
    from ...trace_evaluator import _trace_state

    key, ts = (id(node), id(local)), _trace_state()
    hit = memo.get(key)
    if hit is not None and hit[0] is node and hit[1] is local and hit[2] == ts:
        return hit[3]
    out = _eval_integrand_node(domain, node, local)
    memo[key] = (node, local, ts, out)
    return out


def _eval_integrand_node(domain, node, local):
    """
    Evaluate a jNO symbolic expression inside a local kernel.

    The `local` dictionary contains quadrature coordinates, shape values,
    shape gradients, local cell DOFs, domain context, and the optional batched
    temporal volume-variable arrays. This evaluator supports literals, constants,
    variables, tensor tags, TrialFunction/TestFunction values, their Jacobians,
    binary operations, and FunctionCall nodes.
    """
    if not isinstance(
        node,
        (
            Literal,
            Constant,
            TensorTag,
            RegionMask,
            TagMask,
            Variable,
            TestFunction,
            TrialFunction,
            FrozenField,
            Jacobian,
            Hessian,
            BinaryOp,
            FunctionCall,
            ModelCall,
        ),
    ):
        try:
            return jnp.asarray(node)
        except Exception:
            pass

    if isinstance(node, Literal):
        return jnp.asarray(node.value)

    if isinstance(node, Constant):
        return jnp.asarray(node.value)

    if isinstance(node, RegionMask):
        # Per-cell sub-region indicator: read the current cell's 0/1 value from the constant per-cell
        # volume_var packed AFTER the temporal + runtime-parameter slots. Fail loud (never silently
        # integrate over the whole domain) if this assembly path did not thread the mask.
        mask_names = local.get("region_mask_names", ())
        volume_vars = local.get("volume_vars", ())
        idx = (
            len(local.get("temporal_tags", ()))
            + len(local.get("runtime_parameter_tags", ()))
            + (list(mask_names).index(node.region) if node.region in mask_names else -1)
        )
        if node.region not in mask_names or idx >= len(volume_vars):
            raise NotImplementedError(
                f"jno.fem per-region integration: the per-cell mask for region '{node.region}' was not "
                f"threaded into this assembly path. Per-region terms ARE supported in steady, nonlinear, "
                f"transient, multifield, parametric and 3D forms (see tests/test_fem_per_region.py); if you "
                f"reach this on such a form, the mask wiring for that specific path is missing — please report it."
            )
        return jnp.reshape(jnp.asarray(volume_vars[idx]), (-1,))[0]

    if isinstance(node, TagMask):
        # Per-facet tag indicator, already sliced to THIS boundary face by the surface kernel. Fail
        # loud rather than defaulting to 1 (which would integrate the term over the whole boundary) or
        # to 0 (which would drop it) -- both are silent physics errors. This is also what rejects a
        # TagMask in a VOLUME term, where `tag_masks` is never populated because there is no facet.
        tag_masks = local.get("tag_masks", None)
        if not tag_masks or node.tag not in tag_masks:
            raise NotImplementedError(
                f"jno.fem per-tag surface integration: the per-facet mask for tag '{node.tag}' was not "
                f"threaded into this assembly path. `domain.by_tag` builds a coefficient for a SURFACE "
                f"term -- one bound to a boundary tag's coordinates. Using it in a volume term, on a "
                f"non-nodal space, or in 1-D is not supported (see docs/fem/elements.md)."
            )
        return jnp.asarray(tag_masks[node.tag])

    if isinstance(node, TensorTag):
        if node.tag not in local["domain_context"]:
            raise KeyError(f"TensorTag '{node.tag}' not found in FEM domain context.")
        tensor = jnp.asarray(local["domain_context"][node.tag])
        if tensor.ndim >= 1 and tensor.shape[0] == 1:
            tensor = tensor[0]
        elif tensor.ndim >= 1 and tensor.shape[0] > 1:
            raise NotImplementedError(
                "The FEM assembler currently supports singleton-batch TensorTag coefficients only. "
                f"Got shape {tensor.shape} for tag '{node.tag}'."
            )
        if node.dim_index is not None and tensor.ndim >= 1:
            tensor = tensor[..., node.dim_index]
        return tensor

    if isinstance(node, Variable):
        dim_start, dim_end = node.dim

        # Local quadrature coordinates. One direction (`x` of `variable(..., split=True)`) is ``(n_quad, 1)``
        # in a weak term: the trailing axis is what lets `x * jnp.array([1., 2.])` and `where(x > a, ...)`
        # broadcast against value and test-DOF axes (`_prefix_align` leaves equal ranks alone). In a STATE
        # READOUT (an `.evolves` formula, no test function) it is a per-point scalar ``(n_quad,)``, like a
        # scalar trial (see below): `(n_quad, 1)` would rank-broadcast against the scalar ``state.i(-1)``
        # slice to ``(n_quad, n_quad)``.
        def _coords():
            q = local["physical_quad_points"][..., dim_start:dim_end]
            return q[..., 0] if dim_end - dim_start == 1 and local.get("__state_readout__") else q

        if local.get("surface", False):
            if isinstance(node.tag, str) and node.tag.startswith("gauss_"):
                return _coords()
        else:
            if node.tag == "fem_gauss":
                return _coords()

        if node.tag == "cell_size":
            arr = local["domain_context"].get("cell_size")
            # The placeholder is the concrete negative sentinel above; a packed h is a positive traced
            # array. Concrete-only, so this never inspects a tracer.
            if arr is None or (isinstance(arr, np.ndarray) and arr.size == 1 and float(arr.reshape(-1)[0]) < 0.0):
                raise NotImplementedError(
                    "jno.fem: `dom.cell_size` is resolved on the native 2-D/3-D assembler's VOLUME terms "
                    "only -- this path (a 1-D form, or a non-nodal element family such as Hermite / "
                    "Argyris / Morley / RT / N1E) packs no element size. It used to read as a silent "
                    "h = 1.0 here. Use it in a volume term of a 2-D/3-D nodal-Lagrange form."
                )
            return jnp.asarray(arr)

        # A per-quadrature-point TENSOR symbol (`dom.cell_metric`). It needs its own branch: the
        # generic context fallback below squeezes a leading singleton axis and slices the LAST one,
        # and both are wrong for a (n_quad, dim, dim) array -- the first would eat the quadrature
        # axis whenever a cell has one quadrature point.
        if node.tag == "cell_metric":
            arr = local["domain_context"].get("cell_metric")
            # A packed metric is always rank 3, `(n_quad, dim, dim)`; the domain-level placeholder is
            # rank 2. Anything else means this kernel never packed one.
            if arr is None or jnp.ndim(arr) != 3:
                raise NotImplementedError(
                    "jno.fem: `dom.cell_metric` is resolved on the native 2-D/3-D assembler's VOLUME "
                    "terms only -- this path (a 1-D form, or a non-nodal element family such as "
                    "Hermite / Argyris / Morley / RT / N1E) packs no element Jacobian, so there is no "
                    "metric to read. Use it in a volume term of a 2-D/3-D nodal-Lagrange form; "
                    "`dom.cell_size` has the same scope. (In a BOUNDARY term it is refused earlier, by "
                    "the region resolver -- a geometry symbol names no region.)"
                )
            return jnp.asarray(arr)

        # Temporal variable in assembly:
        # prefer the batched volume_vars arrays (pure JAX / no domain mutation),
        # then fall back to domain.context for the steady-context path.
        if getattr(node, "axis", None) == "temporal":
            from_iv = _temporal_value_from_internal_vars(
                local,
                str(node.tag),
                dim_start=dim_start,
                dim_end=dim_end,
            )
            if from_iv is not None:
                return from_iv

            if node.tag not in local["domain_context"]:
                if getattr(node, "_is_previous_time", False):
                    raise NotImplementedError(
                        "jno.fem: `tau.i(-1)` is only defined on the `domain(tau=...)` load-path march, which "
                        "delivers the previous step's tau; this evaluation is outside it."
                    )
                raise KeyError(f"Temporal Variable tag '{node.tag}' not found in local/domain context.")
            arr = jnp.asarray(local["domain_context"][node.tag])
            t_scalar = jnp.reshape(arr, (-1,))[0]
            out = jnp.asarray([t_scalar])
            return out[dim_start:dim_end]

        # Fallback to stored tensor/point-data context
        if node.tag in local["domain_context"]:
            arr = jnp.asarray(local["domain_context"][node.tag])
            if arr.ndim >= 1 and arr.shape[0] == 1:
                arr = arr[0]
            out = arr[..., dim_start:dim_end]
            if local.get("surface", False) and str(node.tag).startswith("n_") and out.ndim == 1 and dim_end - dim_start > 1:
                # A facet's normal is ONE vector for all its quadrature points: `(1, dim)`, a per-point vector
                # of length one in the quadrature axis. A bare `(dim,)` met a per-point scalar `(n_q, 1)` in
                # `_prefix_align`, which read its first axis as the quadrature axis, and `c * n` then broadcast
                # silently whenever `n_q == dim` (2 points on a 2-D P1 edge, 3 on a 3-D P1 face).
                out = out[None, :]
            return out

        raise KeyError(f"Variable tag '{node.tag}' not found in local/domain context.")

    if isinstance(node, TestFunction):
        shape_vals, _, _ = _field_data(local, node)
        # Contact reaction: the main body's share of an interface traction is the SAME integrand
        # tested against the main's projected trace. Test and trial otherwise read one table, so the
        # substitution has to happen here -- the trial values must keep the secondary face's own basis.
        _ov = local.get("test_shape_vals")
        if _ov:
            _key = getattr(node, "field_key", getattr(node, "op_id", None))
            _fi = (local.get("field_index") or {}).get(_key)
            if _fi in _ov:
                shape_vals = _ov[_fi]
        if _field_space(local, node) != "Lagrange":
            # non-nodal: shape_vals is already the per-DOF *physical* basis (n_quad, n_dof, *value)
            return shape_vals
        value_shape = getattr(node, "value_shape", ())
        n_comp = _field_num_components(node)
        return _expand_test_shape_vals(shape_vals, n_comp, value_shape, _is_symmetric_field(node))

    if isinstance(node, TrialFunction):
        vals, _, cell_sol = _field_data(local, node)
        if _field_space(local, node) != "Lagrange":
            # non-nodal: u = sum_n cell_sol[n] Phi_n(x). Vector basis (RT) is (n_quad, n_dof, value_size);
            # scalar basis (P0/DG) is (n_quad, n_dof).
            if vals.ndim == 2:
                return jnp.einsum("qn,n->q", vals, cell_sol)
            return jnp.einsum("qnc,n->qc", vals, cell_sol)
        flat_interp = _sumfact_values(local, node)  # (n_quad, vec) by 1-D contractions, where they apply
        if flat_interp is None:
            flat_interp = jnp.sum(vals[:, :, None] * cell_sol[None, :, :], axis=1)
        value_shape = getattr(node, "value_shape", ())
        if len(value_shape) == 0:
            # A scalar field is ``(n_quad,)``, NOT ``(n_quad, 1)`` -- ``value_shape == ()`` says there is
            # no component axis, so the interpolation must not invent one. Keeping it is invisible in a
            # weak term (it contracts with the test function) but RANK-BROADCASTS against anything
            # genuinely scalar: a scalar ``state.i(-1)`` buffer slice is ``(n_quad,)``, so
            # ``maximum(H.i(-1), u)`` silently became ``(n_quad, n_quad)`` and the state readout then
            # produced a buffer of the wrong rank. Squeeze here, at the one place the axis is created.
            return flat_interp[..., 0]
        return _unpack_components(flat_interp, node, axis=-1)

    if isinstance(node, DiffSlot):
        # The hole a `Diff` differentiates through: its value is injected by the branch below.
        slots = local.get("__diff_slots__") or {}
        if node.key not in slots:
            raise RuntimeError(
                f"jno.fem: a diff value slot ({node.key}) was evaluated outside its `jno.np.diff(...)`. "
                "A DiffSlot is internal — it must not appear in a weak form on its own."
            )
        return slots[node.key]

    if isinstance(node, Diff):
        # d(target)/d(wrt), evaluated POINTWISE at this cell's quadrature points.
        #
        # `wrt` is evaluated to a concrete array (n_quad, *value_shape); `target` is re-evaluated with
        # `wrt` swapped for a value slot, so it becomes an ordinary JAX function of that array. Because a
        # constitutive energy is pointwise in `wrt`, the quadrature axis is a batch axis and the Jacobian
        # of the SUMMED scalar is block-diagonal — so `grad(sum(...))` returns exactly d(target_q)/d(wrt_q)
        # per point, with `wrt`'s own shape and no vmap or reshape. Forward-over-reverse through the
        # element `jacfwd` then yields the consistent tangent d(P)/d(F) for free.
        wrt_val = _eval_integrand(domain, node.wrt, local)
        rewritten = node.rewritten()

        def _scalar_of(value):
            sub = {**(local.get("__diff_slots__") or {}), node._slot.key: value}
            # a fresh root memo: a `root` below may depend on the slot, so a value solved outside must not be reused
            out = _eval_integrand(domain, rewritten, {**local, "__diff_slots__": sub, "__root_memo__": {}})
            return jnp.sum(out)

        return jax.grad(_scalar_of)(wrt_val)

    if isinstance(node, RootSlot):
        slots = local.get("__root_slots__") or {}
        if node.key not in slots:
            raise RuntimeError(
                f"jno.fem: the unknown of a `jno.np.root(...)` ({node.key}) was evaluated outside its root. It is "
                "the argument of the residual function and must not escape it."
            )
        return slots[node.key]

    if isinstance(node, Root):
        return _eval_root(domain, node, local)

    if isinstance(node, Cellwise):
        # Per-cell L2 projection onto P0: the quadrature-WEIGHTED mean over this cell, broadcast back to
        # its quadrature points. `weights` is `qw_shared * meas`, so `sum(weights)` is |K| exactly and the
        # ratio is `(∫_K x)/(∫_K 1)`. An unweighted `jnp.mean` would agree only for an equal-weight rule on
        # an affine cell — wrong for P2/P3 rules and wrong wherever `meas` varies within the cell.
        #
        # This reduces over the quadrature axis of ONE cell: the element kernel is a closure over a single
        # cell index, so it cannot reach another cell's points. The element-local `jacfwd` is unaffected —
        # its assumption is about the DOF axis, not this one.
        weights = local.get("quad_weights")
        if weights is None:
            raise NotImplementedError(
                "jno.fem: `jno.np.cellwise(...)` has no per-cell quadrature weights on this assembly path. "
                "The per-cell projection is wired on the real native-Lagrange VOLUME path (2-D/3-D, single "
                "field or coupled). Not carried by: 1-D, non-nodal (Argyris/Morley/RT/N1E) elements, "
                "boundary/surface terms, or a VPINN/collocation residual — averaging over those points "
                "would not be a per-cell mean. Write the term on the volume with Lagrange elements, or "
                "drop the projection."
            )
        val = _eval_integrand(domain, node.target, local)
        wshape = (weights.shape[0],) + (1,) * (val.ndim - 1)
        w = weights.reshape(wshape)
        mean = jnp.sum(val * w, axis=0, keepdims=True) / jnp.sum(weights)
        return jnp.broadcast_to(mean, val.shape)

    if isinstance(node, HistoryRef):
        # STEP-history read ``v.i(k)``: the driver threads this cell's per-quadrature-point buffer slice
        # (shape (n_quad, depth, *value_shape)) as a per-cell constant. We just pick the offset's slot —
        # no shape-function interpolation (history lives AT the quad points, not at nodes). Because the
        # slice is indexed by the cell (not the local DOFs), the per-element ``jacfwd`` sees it as a
        # constant, so the tangent is ``∂σ/∂ε`` with history frozen (correct within a load step).
        table = local.get("qp_history")
        if table is None or node.history_key not in table:
            raise NotImplementedError(
                f"jno.fem: history read {node.name!r} has no per-quadrature-point buffer — this assembly "
                "path does not allocate or thread step history. `.i(k)` history is wired on the real, "
                "steady, native-Lagrange path (2D/3D, single-field or coupled), marched over a "
                "`domain(tau=(start, end, n))` pseudo-time grid by a plain `fem.solve()` — nothing is "
                "passed to it. Not carried by: 1D, non-nodal (Argyris/Morley/edge) elements, VPINN, "
                "a `u.t` transient, or a complex form."
            )
        buf_c = table[node.history_key]  # (n_quad, depth, *value_shape) for this cell
        return buf_c[:, -node.offset - 1]  # offset -1 -> slot 0, -2 -> slot 1, ...  -> (n_quad, *value_shape)

    if isinstance(node, FrozenField):
        if _is_space_frozen(node, local):
            slot = _coef_slot(local, ("frozen", node.frozen_id), f"the frozen {node.space} field {node.name}")
            return _slot_value(slot, getattr(node, "value_shape", ()))
        # KNOWN field: interpolate its frozen nodal slice at the quad points, exactly like the
        # TrialFunction value branch but with frozen values instead of the live cell solution.
        if _field_space(local, node) != "Lagrange":
            raise NotImplementedError("ui.freeze(values): frozen fields are supported for nodal Lagrange only.")
        vals, _, _ = _field_data(local, node)
        fz = _frozen_cell_values(local, node)  # (n_local, vec)
        flat_interp = jnp.sum(vals[:, :, None] * fz[None, :, :], axis=1)
        value_shape = getattr(node, "value_shape", ())
        if len(value_shape) == 0:
            return flat_interp
        return _unpack_components(flat_interp, node, axis=-1)

    if isinstance(node, Jacobian):
        dims = []
        for var in node.variables:
            if not isinstance(var, Variable):
                raise NotImplementedError(
                    "The FEM assembler expects Jacobian variables to be domain.variable(...) placeholders."
                )
            dims.append(var.dim[0])
        if len(dims) == 0:
            raise ValueError("Jacobian node has no differentiation variables")

        if isinstance(node.target, TestFunction):
            _, grads, _ = _field_data(local, node.target)
            if _field_space(local, node.target) != "Lagrange":
                # non-nodal: grads is the per-DOF *physical* gradient (n_quad, n_dof, n_comp, n_dims);
                # pick the requested directions -> (n_quad, n_dof, n_comp[, len(dims)]). trace() then gives div.
                g = jnp.stack([grads[..., d] for d in dims], axis=-1)
                return g[..., 0] if len(dims) == 1 else g
            value_shape = getattr(node.target, "value_shape", ())
            n_comp = _field_num_components(node.target)
            if n_comp == 1:
                comps = [grads[..., dim0] for dim0 in dims]
                return comps[0] if len(comps) == 1 else jnp.stack(comps, axis=-1)
            sym = _is_symmetric_field(node.target)
            comps = [_expand_test_shape_vals(grads[..., dim0], n_comp, value_shape, sym) for dim0 in dims]
            if len(comps) == 1:
                return comps[0]
            return jnp.stack(comps, axis=-1)

        if _is_space_frozen(node.target, local):
            slot = _coef_slot(local, ("frozen", node.target.frozen_id), f"the frozen {node.target.space} field")
            return _slot_gradient(slot, getattr(node.target, "value_shape", ()), dims)
        if isinstance(node.target, FrozenField):
            # gradient of a KNOWN field: contract the SAME physical shape gradients with the frozen
            # nodal slice instead of the live cell solution (byte-identical to the TrialFunction case).
            if _field_space(local, node.target) != "Lagrange":
                raise NotImplementedError("ui.freeze(values): frozen-field gradients are nodal-Lagrange only.")
            _, grads, _ = _field_data(local, node.target)
            fz = _frozen_cell_values(local, node.target)  # (n_local, vec)
            grad_list = [jnp.sum(grads[:, :, dim0 : dim0 + 1] * fz[None, :, :], axis=1) for dim0 in dims]
            value_shape = getattr(node.target, "value_shape", ())
            if len(value_shape) == 0:
                return _drop_scalar_component_axis(grad_list)
            flat = grad_list[0] if len(dims) == 1 else jnp.stack(grad_list, axis=-1)
            return _unpack_components(flat, node.target, axis=1)  # (n_quad, *value_shape[, len(dims)])

        if isinstance(node.target, TrialFunction):
            _, grads, cell_sol = _field_data(local, node.target)
            if _field_space(local, node.target) != "Lagrange":
                # non-nodal: du_i/dx_l = sum_n cell_sol[n] grad[n, i, l] -> (n_quad, n_comp[, len(dims)])
                g = jnp.stack([grads[..., d] for d in dims], axis=-1)
                contracted = jnp.einsum("qn...,n->q...", g, cell_sol)
                return contracted[..., 0] if len(dims) == 1 else contracted
            value_shape = getattr(node.target, "value_shape", ())
            G = _sumfact_grads(local, node.target)  # (n_quad, vec, dim) by 1-D contractions, where they apply
            if G is not None:
                if len(value_shape) == 0 or len(dims) == 1:
                    grad_list = [G[:, :, dim0] for dim0 in dims]
                    if len(value_shape) == 0:
                        return _drop_scalar_component_axis(grad_list)
                    return _unpack_components(grad_list[0], node.target, axis=1)
                flat = G if list(dims) == list(range(G.shape[-1])) else G[:, :, jnp.asarray(dims)]
                return _unpack_components(flat, node.target, axis=1)
            if len(value_shape) == 0 or len(dims) == 1:
                grad_list = [jnp.sum(grads[:, :, dim0 : dim0 + 1] * cell_sol[None, :, :], axis=1) for dim0 in dims]
                if len(value_shape) == 0:
                    return _drop_scalar_component_axis(grad_list)
                return _unpack_components(grad_list[0], node.target, axis=1)  # (n_quad, *value_shape)
            # Every direction in ONE multiply-and-sum over the basis, already (n_quad, n_comp, n_dirs): the
            # per-direction products, their stack and the layout moves between them were what `jacfwd`
            # carried through the element tangent as separate writes.
            g = grads[:, :, jnp.asarray(dims)] if list(dims) != list(range(grads.shape[-1])) else grads
            flat = jnp.sum(g[:, :, None, :] * cell_sol[None, :, :, None], axis=1)
            return _unpack_components(flat, node.target, axis=1)  # (n_quad, *value_shape, len(dims))

        # Component-of-field gradient: ``u[i].d(x)`` lowers to ``Jacobian(getitem(field, i), [x])``.
        # For a NON-NODAL field the value-component cannot be differentiated directly, but
        # ``d(u_i)/dx_l`` IS the (component i, direction l) entry of the whole-field *physical*
        # gradient -- so select that row (this is what makes ``.div()`` / ``.curl()`` sugar work for
        # RT and N1E). For a NODAL Lagrange vector field the same quantity is the scalar-basis
        # gradient contracted against column ``i`` of the node-major cell solution -- which is what
        # lets a tensor-nonlinear form (finite-strain elasticity: ``F = I + du_i/dx_j``, ``det F``,
        # ``F^{-T}``) be written in the natural component spelling instead of forcing every vector
        # problem through ``inner``/``symgrad`` or a coupled-scalar workaround.
        tgt = node.target
        if isinstance(tgt, FunctionCall) and getattr(tgt, "getitem_key", None) is not None and len(tgt.args) == 1:
            field = tgt.args[0]
            ints = [k for k in tgt.getitem_key if isinstance(k, int)]
            if ints and isinstance(field, (TrialFunction, TestFunction)) and _field_space(local, field) != "Lagrange":
                comp = ints[-1]
                _, grads, cell_sol = _field_data(local, field)  # grads: (n_quad, n_dof, n_comp, n_dims)
                gc = grads[:, :, comp, :]  # physical gradient of component `comp` -> (n_quad, n_dof, n_dims)
                g = jnp.stack([gc[..., d] for d in dims], axis=-1)  # (n_quad, n_dof, len(dims))
                g = g[..., 0] if len(dims) == 1 else g
                if isinstance(field, TestFunction):
                    return g  # per-DOF directional derivative of the component
                return jnp.einsum("qn...,n->q...", g, cell_sol)  # contract the trial DOFs
            if ints and _is_space_frozen(field, local):  # a known coefficient field: its slot, the trial rule
                comp = ints[-1]
                slot = _coef_slot(local, ("frozen", field.frozen_id), f"the frozen {field.space} field")
                if slot["space"] != "Lagrange":
                    gc = slot["shape_grads"][:, :, comp, :]
                    g = jnp.stack([gc[..., d] for d in dims], axis=-1)
                    return jnp.einsum("qn...,n->q...", g[..., 0] if len(dims) == 1 else g, slot["cell_sol"])
                comps = [jnp.sum(slot["shape_grads"][..., d] * slot["cell_sol"][None, :, comp], axis=1) for d in dims]
                return comps[0] if len(comps) == 1 else jnp.stack(comps, axis=-1)
            if ints and isinstance(field, (TrialFunction, TestFunction)):
                # Lagrange component gradient. Conventions match the whole-field branches exactly, so
                # component and whole-field spellings mix freely in one term:
                #   trial ``u[i].d(x_l)`` -> (n_quad,)                  a number per quad point
                #   test  ``v[i].d(x_l)`` -> (n_quad, n_local, n_comp)  nonzero only on the DOF-component
                #                                                       column ``i`` (node-major ravel)
                # A scalar field (n_comp == 1) takes the whole-field shapes, so ``u[0]`` on a scalar is
                # the field itself rather than a differently-shaped twin.
                comp = _flat_component_index(field, ints)
                n_comp = _field_num_components(field)
                if not 0 <= comp < n_comp:
                    raise IndexError(
                        f"jno.fem: component {comp} is out of range for a field with "
                        f"value_shape={getattr(field, 'value_shape', ())} ({n_comp} component(s))."
                    )
                _, grads, cell_sol = _field_data(local, field)  # grads (n_quad, n_local, gdim); cell_sol (n_local, vec)
                if isinstance(field, TestFunction):
                    if n_comp == 1:
                        comps = [grads[..., d] for d in dims]  # (n_quad, n_local): the scalar convention
                    else:
                        onehot = jnp.zeros((n_comp,), dtype=grads.dtype).at[comp].set(1.0)
                        comps = [grads[..., d][:, :, None] * onehot[None, None, :] for d in dims]
                elif _sumfact_slot(local, field) is not None:
                    G = _sumfact_grads(local, field)  # every component, shared with the field's other terms
                    comps = [G[:, comp, d] for d in dims]
                else:
                    comps = [jnp.sum(grads[..., d] * cell_sol[None, :, comp], axis=1) for d in dims]  # (n_quad,)
                return comps[0] if len(comps) == 1 else jnp.stack(comps, axis=-1)

        if isinstance(node.target, ModelCall):
            # Gradient of a KNOWN (frozen) network coefficient: evaluate the network's spatial
            # gradient CONTINUOUSLY at the quad points (autodiff of the module w.r.t. its coordinate
            # inputs) — unlike a FrozenField, which is only a P1 nodal projection and carries no
            # sub-grid content. With no live trial in the term it is constant in the unknown, so it
            # lands in the RHS (b = -residual(0)), giving a(u_h, v) = L(v) - a(u_NN, v): the
            # finite-element correction to a network prior (FE-basis enrichment, Barucq et al. 2025).
            from .parametric_helpers import _neural_coefficient_name

            neural_modules = local.get("neural_coefficients")
            module = None if neural_modules is None else neural_modules.get(_neural_coefficient_name(node.target))
            if module is None:
                raise NotImplementedError(
                    "jno.fem: the gradient of a network coefficient needs the neural-coefficient assembly "
                    "path — a known/frozen net (net.freeze()) used alongside a real trial in the weak form."
                )
            args = node.target.args
            if not all(isinstance(a, Variable) for a in args):
                raise NotImplementedError(
                    "jno.fem: ∂net/∂x is supported for a network of coordinate variables only, e.g. jnn.grad(net(x, y), x)."
                )
            arg_dims = [a.dim[0] for a in args]
            pts = local["physical_quad_points"]  # (n_quad, gdim)

            def _net_scalar(pt):  # scalar network value at one physical point, differentiable in pt
                out = module(*[pt[d].reshape(1, 1) for d in arg_dims])
                out = out.output if hasattr(out, "output") else out
                return jnp.reshape(jnp.asarray(out), (-1,))[0]

            full_grad = jax.vmap(jax.grad(_net_scalar))(pts)  # (n_quad, gdim): ∂net/∂x_l at each quad point
            comps = [full_grad[:, dim0 : dim0 + 1] for dim0 in dims]  # each (n_quad, 1)
            return comps[0] if len(comps) == 1 else jnp.concatenate(comps, axis=-1)

        raise NotImplementedError("The FEM assembler supports gradients of TrialFunction/TestFunction only.")

    if isinstance(node, Hessian):
        dims = []
        for var in node.variables:
            if not isinstance(var, Variable):
                raise NotImplementedError(
                    "The FEM assembler expects Hessian variables to be domain.variable(...) placeholders."
                )
            if getattr(var, "axis", None) == "temporal":
                raise NotImplementedError(
                    "A temporal second derivative (u_tt) is handled by the second-order-in-time route, "
                    "not shape-Hessian assembly."
                )
            dims.append(var.dim[0])
        if len(dims) == 0:
            raise ValueError("Hessian node has no differentiation variables")
        if not isinstance(node.target, (TestFunction, TrialFunction)):
            raise NotImplementedError("The FEM assembler supports Hessians of TrialFunction/TestFunction only.")
        if _field_space(local, node.target) != "Lagrange":
            raise NotImplementedError("Second derivatives are assembled for nodal Lagrange fields only.")
        value_shape = getattr(node.target, "value_shape", ())
        n_comp = _field_num_components(node.target)
        sym = _is_symmetric_field(node.target)
        _, _, cell_sol = _field_data(local, node.target)
        # The C1 families (Hermite / Argyris / Morley) present themselves to this evaluator AS Lagrange --
        # their M(cell) DOF-transform is baked into the shape data, so the guard above does not exclude them
        # -- but their DOFs are SCALAR (``cell_sol`` is ``(n_dof, 1)``). Contracting a vector field's
        # components against them would mis-size the block rather than say so, hence the structural check.
        if cell_sol is not None and n_comp != int(jnp.shape(cell_sol)[1]):
            raise NotImplementedError(
                f"jno.fem: a second derivative of a field with {n_comp} components sits on an element whose "
                f"DOFs carry {int(jnp.shape(cell_sol)[1])}. The C1 families (Hermite / Argyris / Morley) hold "
                "SCALAR DOFs, so a vector field has no shape Hessian there. Use a scalar field on that "
                "element, or a nodal Lagrange field (order>=2) for a vector Laplacian/Hessian."
            )
        hess = _field_hess(local, node.target)  # (n_quad, n_dof, dim, dim) physical shape Hessian
        if hess is None:
            raise NotImplementedError(
                "This element does not tabulate second derivatives -- use an order>=2 Lagrange field "
                "(a P1 Hessian is identically zero)."
            )
        da = jnp.asarray(dims)
        hsub = jnp.take(jnp.take(hess, da, axis=2), da, axis=3)  # (n_quad, n_dof, L, L) over requested dirs
        is_test = isinstance(node.target, TestFunction)
        # A vector field's components ride the SAME scalar basis, selected by an identity -- exactly the
        # convention the first-derivative branches use (see the ``jnp.eye`` expansion in the Jacobian test
        # branch above), so the DOF-component axis precedes the value-component axis and the differentiated
        # directions stay last.
        if node.trace:  # Laplacian = sum over the selected diagonal directions
            lap = jnp.einsum("qnii->qn", hsub)  # (n_quad, n_dof) per-DOF Laplacian
            if is_test:
                if n_comp == 1:
                    return lap
                return _expand_test_shape_vals(lap, n_comp, value_shape, sym)  # (n_quad, n_dof, n_comp, *value_shape)
            # ``cell_sol`` is (n_local, vec), so this contracts every component at once: (n_quad, vec).
            # A scalar field keeps its historical phantom (n_quad, 1); a vector one gets Delta u itself.
            flat = jnp.sum(lap[:, :, None] * cell_sol[None, :, :], axis=1)
            return flat if len(value_shape) == 0 else _unpack_components(flat, node.target, axis=-1)
        if is_test:
            if n_comp == 1:
                return hsub  # (n_quad, n_dof, L, L) per-DOF Hessian (e.g. inner(hessian(u), hessian(v)))
            basis = _component_basis(n_comp, value_shape, hsub.dtype, sym)  # (n_comp, *value_shape)
            nb = basis.ndim
            return hsub.reshape(hsub.shape[:2] + (1,) * nb + hsub.shape[2:]) * basis.reshape((1, 1) + basis.shape + (1, 1))
        h = jnp.einsum("qnij,nc->qcij", hsub, cell_sol)  # (n_quad, vec, L, L)
        if len(value_shape) == 0:
            return h[:, 0]  # (n_quad, L, L) trial Hessian -- scalar carries no component axis
        return _unpack_components(h, node.target, axis=1)  # (n_quad, *value_shape, L, L)

    if isinstance(node, BinaryOp):
        a = _eval_integrand(domain, node.left, local)
        b = _eval_integrand(domain, node.right, local)
        a, b = _scalar_times_constant_matrix(a, b, node.left, node.right)
        a, b = _prefix_align(a, b)
        if node.op == "+":
            return a + b
        if node.op == "-":
            return a - b
        if node.op == "*":
            return a * b
        if node.op == "/":
            return a / b
        if node.op == "**":
            return a**b
        raise NotImplementedError(f"Unsupported binary operator: {node.op}")

    if isinstance(node, ModelCall):
        from .parametric_helpers import (
            _is_frozen_parameter,
            _is_runtime_scalar_parameter,
            _neural_coefficient_name,
            _parameter_name,
        )

        if _is_frozen_parameter(node):
            # A .freeze()d (known) coefficient: evaluate its constant / coordinate function at the
            # quadrature points -- exactly like jno.fn -- so it needs no runtime-parameter threading
            # and works in every assembly path (steady/transient/nonlinear/coupled).
            return _eval_frozen_coefficient(domain, node.model, local)
        if _is_runtime_scalar_parameter(node):
            name = _parameter_name(node)
            _space = getattr(node.model, "_fem_space", None)
            if _space is not None:  # a field parameter on its own element space (N1E / RT / P_k / DG)
                slot = _coef_slot(local, ("param", name), f"the field parameter {name!r}")
                return _slot_value(slot, _space[2] if _space[0] in ("Lagrange", "DG") else ())
            val = _runtime_parameter_value_from_internal_vars(local, name)
            if val is None:
                raise KeyError(
                    f"Runtime parameter '{name}' not supplied to the kernel. "
                    "Ensure it was registered in runtime_parameter_tags and packed "
                    "into InternalVars.volume_vars."
                )
            return val
        # Neural coefficient (``jno.nn.wrap(net)`` called inside the weak form): the assembler
        # threads a {name: module} table into ``local`` (trainable modules arrive through the
        # runtime ``args``; frozen ones fall back to their stored weights) and the network is
        # (re-)evaluated here on its kernel-evaluated arguments at the quadrature points.
        neural_modules = local.get("neural_coefficients")
        if neural_modules is not None:
            module = neural_modules.get(_neural_coefficient_name(node))
            if module is not None:
                arg_vals = [_eval_integrand(domain, a, local) for a in node.args]
                return _call_neural_coefficient(node.model, module, arg_vals, local)
        raise NotImplementedError(
            "jno.fem: a neural coefficient (jno.nn.wrap(net) inside the weak form) is supported on the "
            "native 2D/3D Lagrange assembler (single or coupled) and the scalar C¹ non-nodal families "
            "(Argyris/Morley/Hermite) — this assembly path does not thread network weights yet."
        )

    if isinstance(node, FunctionCall):
        from .parametric_helpers import _is_global_scalar, _parameter_name

        if _is_global_scalar(node):
            # one value per solve (another solver's readout): crux evaluated it, the kernel reads it
            val = _runtime_parameter_value_from_internal_vars(local, _parameter_name(node))
            if val is not None:
                return val
        args = [_eval_integrand(domain, arg, local) for arg in node.args]
        kwargs = node.kwargs if node.kwargs else {}
        return node.fn(*args, **kwargs)

    raise NotImplementedError(f"Unsupported weak-form node for the FEM assembler: {type(node).__name__}")


# --------------------------------
# Kernel builders
# --------------------------------


def _eval_volume_integrand(
    domain,
    expr,
    value_shape,
    cell_sol_flat,
    physical_quad_points,
    cell_shape_grads,
    cell_JxW,
    cell_v_grads_JxW,
    temporal_tags,
    runtime_parameter_tags,
    region_mask_names,
    problem_ref,
    *cell_internal_vars,
):
    """
    Evaluate and integrate one volume weak-form expression on one cell.

    Returns the flattened cell residual contribution the assembler expects.
    """
    num_nodes = cell_shape_grads.shape[1]
    vec = _value_shape_num_components(value_shape)
    cell_sol = cell_sol_flat.reshape(num_nodes, vec)

    problem = problem_ref["problem"]
    if problem is None:
        raise RuntimeError("The assembly problem_ref['problem'] was not initialized before kernel evaluation.")

    shape_vals = problem.fes[0].shape_vals
    local = {
        "physical_quad_points": physical_quad_points,
        "shape_vals": shape_vals,
        "shape_grads": cell_shape_grads,
        "cell_sol": cell_sol,
        "tag": "fem_gauss",
        "surface": False,
        "domain_context": domain.context,
        "trial_value_shape": value_shape,
        "trial_vec": vec,
        "temporal_tags": tuple(temporal_tags),
        "runtime_parameter_tags": tuple(runtime_parameter_tags),
        "region_mask_names": tuple(region_mask_names),
        "volume_vars": tuple(cell_internal_vars),
    }

    val = _eval_integrand(domain, expr, local)
    weights = cell_JxW[0]
    wshape = (weights.shape[0],) + (1,) * (val.ndim - 1)
    weighted = val * weights.reshape(wshape)
    return ravel_pytree(jnp.sum(weighted, axis=0))[0]


def _lookup_boundary_normals(domain, tag, physical_surface_quad_points):
    """Outward normals at the face quad points for ``tag`` (or ``None``).

    Nearest-neighbour lookup against ``domain.normals_by_tag`` (keyed by the sampled
    ``gauss_<tag>`` or ``<tag>``), matching the single-field surface path. Shared by
    the single- and multi-field surface integrands so normal-dependent boundary terms
    (e.g. a pressure traction ``p_ext * n``) behave identically in coupled problems."""
    if not hasattr(domain, "normals_by_tag"):
        return None
    normal_lookup_tag = f"gauss_{tag}" if f"gauss_{tag}" in domain.normals_by_tag else tag
    if normal_lookup_tag in domain.normals_by_tag and normal_lookup_tag in getattr(domain, "_mesh_pool", {}):
        normal_pts = jnp.asarray(np.asarray(domain._mesh_pool[normal_lookup_tag])[:, : domain.dimension])
        normal_vals = jnp.asarray(np.asarray(domain.normals_by_tag[normal_lookup_tag])[:, : domain.dimension])
        if len(normal_pts) > 0 and len(normal_pts) == len(normal_vals):
            x_use = physical_surface_quad_points[:, : domain.dimension]
            d2 = jnp.sum((normal_pts[None, :, :] - x_use[:, None, :]) ** 2, axis=-1)
            nn_idx = jnp.argmin(d2, axis=1)
            return normal_vals[nn_idx]
    return None


def _eval_surface_integrand(
    domain,
    expr,
    tag,
    value_shape,
    cell_sol_flat,
    physical_surface_quad_points,
    face_shape_vals,
    face_shape_grads,
    face_nanson_scale,
    temporal_tags,
    runtime_parameter_tags,
    *cell_internal_vars_surface,
):
    """
    Evaluate and integrate one boundary weak-form expression on one face.

    Returns the flattened surface residual contribution the assembler expects.
    """
    vec = _value_shape_num_components(value_shape)

    cell_sol_flat = jnp.asarray(cell_sol_flat)
    physical_surface_quad_points = jnp.asarray(physical_surface_quad_points)
    face_shape_vals = jnp.asarray(face_shape_vals)
    face_shape_grads = jnp.asarray(face_shape_grads)
    face_nanson_scale = jnp.asarray(face_nanson_scale)

    if cell_sol_flat.ndim != 1:
        cell_sol_flat = cell_sol_flat.reshape(-1)

    if cell_sol_flat.size % vec != 0:
        raise ValueError(f"Surface kernel DOF size {cell_sol_flat.size} is not divisible by vec={vec} for tag '{tag}'.")

    n_parent_nodes = cell_sol_flat.size // vec
    cell_sol = cell_sol_flat.reshape(n_parent_nodes, vec)

    if face_shape_vals.ndim != 2:
        raise ValueError(f"Expected face_shape_vals.ndim == 2, got shape {face_shape_vals.shape} for tag '{tag}'.")
    if face_shape_grads.ndim != 3:
        raise ValueError(f"Expected face_shape_grads.ndim == 3, got shape {face_shape_grads.shape} for tag '{tag}'.")
    if physical_surface_quad_points.ndim != 2:
        raise ValueError(
            f"Expected physical_surface_quad_points.ndim == 2, got shape {physical_surface_quad_points.shape} for tag '{tag}'."
        )

    nq = face_shape_vals.shape[0]
    if face_shape_vals.shape[1] != n_parent_nodes:
        raise ValueError(
            f"Boundary shape/node mismatch on '{tag}': "
            f"face_shape_vals.shape={face_shape_vals.shape}, "
            f"but cell_sol implies n_parent_nodes={n_parent_nodes}."
        )
    if face_shape_grads.shape[0] != nq or face_shape_grads.shape[1] != n_parent_nodes:
        raise ValueError(
            f"Boundary grad shape mismatch on '{tag}': "
            f"face_shape_grads.shape={face_shape_grads.shape}, "
            f"expected (nq={nq}, n_parent_nodes={n_parent_nodes}, dim)."
        )
    if physical_surface_quad_points.shape[0] != nq:
        raise ValueError(
            f"Boundary quadrature mismatch on '{tag}': "
            f"physical_surface_quad_points.shape={physical_surface_quad_points.shape}, "
            f"face_shape_vals.shape={face_shape_vals.shape}."
        )

    if face_nanson_scale.ndim == 2:
        weights = face_nanson_scale[0]
    elif face_nanson_scale.ndim == 1:
        weights = face_nanson_scale
    else:
        raise ValueError(f"Unsupported face_nanson_scale shape {face_nanson_scale.shape} for tag '{tag}'.")

    if weights.shape[0] != nq:
        raise ValueError(f"Boundary weight/quadrature mismatch on '{tag}': weights.shape={weights.shape}, nq={nq}.")

    boundary_normals = _lookup_boundary_normals(domain, tag, physical_surface_quad_points)

    local = {
        "physical_quad_points": physical_surface_quad_points,
        "shape_vals": face_shape_vals,
        "shape_grads": face_shape_grads,
        "cell_sol": cell_sol,
        "tag": tag,
        "surface": True,
        "domain_context": domain.context,
        "trial_value_shape": value_shape,
        "trial_vec": vec,
        "boundary_normals": boundary_normals,
        "temporal_tags": tuple(temporal_tags),
        "volume_vars": tuple(cell_internal_vars_surface),
        "runtime_parameter_tags": tuple(runtime_parameter_tags),
    }

    val = _eval_integrand(domain, expr, local)
    wshape = (weights.shape[0],) + (1,) * (val.ndim - 1)
    weighted = val * weights.reshape(wshape)
    return ravel_pytree(jnp.sum(weighted, axis=0))[0]


def _make_universal_volume_kernel(
    domain, expr, value_shape, temporal_tags, runtime_parameter_tags, region_mask_names, problem_ref
):
    """
    Create the universal volume kernel for a lowered weak-form expression.
    """

    def kernel(
        cell_sol_flat,
        physical_quad_points,
        cell_shape_grads,
        cell_JxW,
        cell_v_grads_JxW,
        *cell_internal_vars,
    ):
        return _eval_volume_integrand(
            domain,
            expr,
            value_shape,
            cell_sol_flat,
            physical_quad_points,
            cell_shape_grads,
            cell_JxW,
            cell_v_grads_JxW,
            temporal_tags,
            runtime_parameter_tags,
            region_mask_names,
            problem_ref,
            *cell_internal_vars,
        )

    return kernel


def _eval_multifield_volume_integrand(
    domain,
    term_list,
    fields,
    field_index,
    temporal_tags,
    runtime_parameter_tags,
    region_mask_names,
    problem_ref,
    cell_sol_flat,
    physical_quad_points,
    cell_shape_grads,
    cell_JxW,
    cell_v_grads_JxW,
    *cell_internal_vars,
):
    """Evaluate all coupled volume terms on one cell -> flat block-local residual.

    Splits the cell DOFs per field (``unflatten_fn_dof``), evaluates each additive
    term ``(coeff, test_field_index)`` with per-field shape data (reusing
    ``_eval_integrand``), and accumulates into its test field's residual slot.
    ``ravel_pytree`` concatenates the per-field residuals in field order (matching
    ``unflatten_fn_dof``) so the assembler autodiffs the full block matrix."""
    problem = problem_ref["problem"]
    if problem is None:
        raise RuntimeError("The assembly problem_ref['problem'] was not initialized before kernel evaluation.")

    cell_sol_list = problem.unflatten_fn_dof(cell_sol_flat)
    nfields = len(fields)
    nnodes = [int(problem.fes[i].shape_vals.shape[1]) for i in range(nfields)]
    nc = [0]
    for n in nnodes:
        nc.append(nc[-1] + n)
    per_field = [
        {
            "shape_vals": problem.fes[i].shape_vals,
            "shape_grads": cell_shape_grads[:, nc[i] : nc[i + 1], :],
            "cell_sol": cell_sol_list[i],
        }
        for i in range(nfields)
    ]
    local = {
        "physical_quad_points": physical_quad_points,
        "fields": per_field,
        "field_index": field_index,
        "tag": "fem_gauss",
        "surface": False,
        "domain_context": domain.context,
        "temporal_tags": tuple(temporal_tags),
        "runtime_parameter_tags": tuple(runtime_parameter_tags),
        "region_mask_names": tuple(region_mask_names),
        "volume_vars": tuple(cell_internal_vars),
    }

    residuals = [jnp.zeros((nnodes[i] * int(fields[i]["vec"]),), dtype=cell_sol_flat.dtype) for i in range(nfields)]
    for coeff, test_idx in term_list:
        val = _eval_integrand(domain, coeff, local)
        weights = cell_JxW[test_idx]
        wshape = (weights.shape[0],) + (1,) * (val.ndim - 1)
        contrib = ravel_pytree(jnp.sum(val * weights.reshape(wshape), axis=0))[0]
        residuals[test_idx] = residuals[test_idx] + contrib
    return ravel_pytree(residuals)[0]


def _make_multifield_volume_kernel(
    domain, term_list, fields, field_index, temporal_tags, runtime_parameter_tags, region_mask_names, problem_ref
):
    """Universal volume kernel for a coupled (multi-field) weak form."""

    def kernel(cell_sol_flat, physical_quad_points, cell_shape_grads, cell_JxW, cell_v_grads_JxW, *cell_internal_vars):
        return _eval_multifield_volume_integrand(
            domain,
            term_list,
            fields,
            field_index,
            temporal_tags,
            runtime_parameter_tags,
            region_mask_names,
            problem_ref,
            cell_sol_flat,
            physical_quad_points,
            cell_shape_grads,
            cell_JxW,
            cell_v_grads_JxW,
            *cell_internal_vars,
        )

    return kernel


def _eval_multifield_surface_integrand(
    domain,
    term_list,
    fields,
    field_index,
    tag,
    temporal_tags,
    runtime_parameter_tags,
    problem_ref,
    cell_sol_flat,
    physical_surface_quad_points,
    face_shape_vals,
    face_shape_grads,
    face_nanson_scale,
    *cell_internal_vars_surface,
):
    """Evaluate all coupled boundary terms on one face -> flat block-local residual.

    The surface analogue of :func:`_eval_multifield_volume_integrand`. The kernel receives the
    full multi-field parent-cell DOFs and the per-field face shape data concatenated
    along the node axis (assembler concatenates in ``problem.fes`` order, identical to
    the volume ``shape_grads``), so we split DOFs with ``unflatten_fn_dof`` and slice the
    face shape arrays per field. Each term ``(coeff, test_field_index)`` accumulates into
    its test field's residual slot; ``ravel_pytree`` concatenates in field order so the assembler
    autodiffs the surface contribution into the right block(s) of the load and matrix."""
    problem = problem_ref["problem"]
    if problem is None:
        raise RuntimeError("The assembly problem_ref['problem'] was not initialized before kernel evaluation.")

    cell_sol_list = problem.unflatten_fn_dof(cell_sol_flat)
    nfields = len(fields)
    nnodes = [int(problem.fes[i].shape_vals.shape[1]) for i in range(nfields)]
    nc = [0]
    for n in nnodes:
        nc.append(nc[-1] + n)
    per_field = [
        {
            "shape_vals": face_shape_vals[:, nc[i] : nc[i + 1]],
            "shape_grads": face_shape_grads[:, nc[i] : nc[i + 1], :],
            "cell_sol": cell_sol_list[i],
        }
        for i in range(nfields)
    ]
    local = {
        "physical_quad_points": physical_surface_quad_points,
        "fields": per_field,
        "field_index": field_index,
        "tag": tag,
        "surface": True,
        "domain_context": domain.context,
        "boundary_normals": _lookup_boundary_normals(domain, tag, jnp.asarray(physical_surface_quad_points)),
        "temporal_tags": tuple(temporal_tags),
        "runtime_parameter_tags": tuple(runtime_parameter_tags),
        "volume_vars": tuple(cell_internal_vars_surface),
    }

    face_nanson_scale = jnp.asarray(face_nanson_scale)
    weights = face_nanson_scale[0] if face_nanson_scale.ndim == 2 else face_nanson_scale

    residuals = [jnp.zeros((nnodes[i] * int(fields[i]["vec"]),), dtype=cell_sol_flat.dtype) for i in range(nfields)]
    for coeff, test_idx in term_list:
        val = _eval_integrand(domain, coeff, local)
        wshape = (weights.shape[0],) + (1,) * (val.ndim - 1)
        contrib = ravel_pytree(jnp.sum(val * weights.reshape(wshape), axis=0))[0]
        residuals[test_idx] = residuals[test_idx] + contrib
    return ravel_pytree(residuals)[0]


def _make_multifield_surface_kernel(
    domain, term_list, fields, field_index, tag, temporal_tags, runtime_parameter_tags, problem_ref
):
    """Universal surface kernel for the coupled boundary terms on one tag."""

    def kernel(
        cell_sol_flat,
        physical_surface_quad_points,
        face_shape_vals,
        face_shape_grads,
        face_nanson_scale,
        *cell_internal_vars_surface,
    ):
        return _eval_multifield_surface_integrand(
            domain,
            term_list,
            fields,
            field_index,
            tag,
            temporal_tags,
            runtime_parameter_tags,
            problem_ref,
            cell_sol_flat,
            physical_surface_quad_points,
            face_shape_vals,
            face_shape_grads,
            face_nanson_scale,
            *cell_internal_vars_surface,
        )

    return kernel


def _make_universal_surface_kernel(domain, expr, tag, value_shape, runtime_parameter_tags, temporal_tags):
    def kernel(
        cell_sol_flat,
        physical_surface_quad_points,
        face_shape_vals,
        face_shape_grads,
        face_nanson_scale,
        *cell_internal_vars_surface,
    ):
        return _eval_surface_integrand(
            domain,
            expr,
            tag,
            value_shape,
            cell_sol_flat,
            physical_surface_quad_points,
            face_shape_vals,
            face_shape_grads,
            face_nanson_scale,
            temporal_tags,
            runtime_parameter_tags,
            *cell_internal_vars_surface,
        )

    return kernel


# --------------------------------
# Problem assembly
# --------------------------------


def _meshio_type_for_element(element_type: str) -> str:
    meshio_type_map = {
        "TRI3": "triangle",
        "TRI6": "triangle6",
        "QUAD4": "quad",
        "QUAD8": "quad8",
        "TET4": "tetra",
        "TET10": "tetra10",
        "HEX8": "hexahedron",
        "HEX20": "hexahedron20",
        "HEX27": "hexahedron27",
    }
    if element_type not in meshio_type_map:
        raise KeyError(f"Unsupported element type '{element_type}'.")
    return meshio_type_map[element_type]


# Quadratic (P2) meshio cell type -> (linear source type, per-element edge node list
# in meshio ordering). jno's domain machinery assumes linear cells, so the domain mesh
# stays linear (P1) and we promote *only* the assembly mesh here: insert edge-midpoint
# nodes, vertices preserved (so a P1 field on a P2 problem -- e.g. Taylor-Hood pressure
# -- is just the vertex block).
_P2_FROM_P1 = {
    "triangle6": ("triangle", [(0, 1), (1, 2), (2, 0)]),
    "tetra10": ("tetra", [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]),
}


def _promote_to_quadratic(points, cells_p1, edge_local):
    """Promote a linear simplex mesh to quadratic (P1 -> P2).

    Inserts one node at each *unique* edge midpoint (canonical sorted-vertex-pair
    key, so an edge shared by two cells maps to a single node), preserving the
    original vertices (indices ``0..nverts-1``) and appending the edge nodes.
    Returns ``(points_p2, cells_p2)`` with cells in meshio ``*6``/``*10`` ordering
    (corners first, then ``edge_local`` midpoints)."""
    points = np.asarray(points)
    cells_p1 = np.asarray(cells_p1)
    ncorner = cells_p1.shape[1]
    edge_map: dict[tuple[int, int], int] = {}
    edge_nodes: List[Any] = []
    cells_p2 = np.zeros((cells_p1.shape[0], ncorner + len(edge_local)), dtype=np.int64)
    cells_p2[:, :ncorner] = cells_p1
    nid = points.shape[0]
    for c in range(cells_p1.shape[0]):
        for k, (i, j) in enumerate(edge_local):
            a, b = int(cells_p1[c, i]), int(cells_p1[c, j])
            key = (a, b) if a < b else (b, a)
            n = edge_map.get(key)
            if n is None:
                n = nid
                edge_map[key] = nid
                edge_nodes.append(0.5 * (points[a] + points[b]))
                nid += 1
            cells_p2[c, ncorner + k] = n
    pts = np.vstack([points, np.asarray(edge_nodes)]) if edge_nodes else points
    return pts, cells_p2


def _promote_to_degree(points, cells_p1, ref_pts, cell_type=None, *, entity_keys=False):
    """Promote a linear mesh to a degree-``k`` Lagrange node mesh (P1 -> P{k} / Q1 -> Q{k}, any ``k``).

    ``cell_type`` names the cell for a tensor-product mesh (``"quad"`` / ``"hexahedron"``), whose
    nodes are placed with its degree-1 basis; omitted, the cell is a simplex and the placement is
    barycentric. A tensor-product cell's ``cells_p1`` must be in basix vertex order.

    ``ref_pts`` are the element's reference interpolation points in **basix DOF order** (shape
    ``(n_dof, tdim)``; the first ``ncorner`` are the cell vertices). Each cell's nodes are the affine
    image of ``ref_pts`` through that cell's P1 geometry (a barycentric combination of its vertices);
    nodes are deduplicated by **physical coordinate** (a scale-aware grid hash). So an edge/face shared
    by two cells collapses to one global node *regardless of the cells' local orientation* -- for C0
    Lagrange a DOF is a point value, so coordinate coincidence on a shared entity is exactly the
    conformity condition (no orientation sign or per-edge node ordering, unlike RT/Nedelec; this is what
    lets a single midpoint suffice at P2 and a clean generalisation hold at P3+). Original vertices keep
    ids ``0..nv-1`` (so a P1 field on a P{k} problem is the leading vertex block, e.g. Taylor-Hood
    pressure). Returns ``(points_k, cells_k)`` with ``cells_k`` columns in the same DOF order as
    ``ref_pts`` -- hence as the basis tabulated from the same basix element."""
    points = np.asarray(points, dtype=float)
    cells_p1 = np.asarray(cells_p1)
    ref_pts = np.asarray(ref_pts, dtype=float)
    ncell, ncorner = cells_p1.shape
    ndof = ref_pts.shape[0]
    if cell_type in ("quad", "quadrilateral", "hexahedron", "hex"):
        # The general form: x(xi) = sum_a N_a(xi) x_a, tabulating the cell's DEGREE-1 (geometry)
        # basis at the reference points. The barycentric block below is this same operation
        # specialised to a simplex, where the P1 basis is [1 - sum(xi), xi]. It is kept rather than
        # replaced because the two differ by one ulp (1.1e-16, measured), and a simplex mesh should
        # not shift at the last bit for a change that is about quadrilaterals.
        #
        # `cells_p1` must be in BASIX vertex order here, since that is the order the tabulated basis
        # is written in -- pairing it with meshio/VTK order makes the cell a bow-tie.
        from .fem_lagrange import _lagrange_basix, basix_cell

        weights = np.asarray(_lagrange_basix(basix_cell(cell_type)[0], 1).tabulate(0, ref_pts))[0, :, :, 0]
    else:
        # barycentric weights of each reference point: l0 = 1 - sum(xi), l_i = xi_i
        weights = np.empty((ndof, ncorner), dtype=float)
        weights[:, 0] = 1.0 - ref_pts.sum(axis=1)
        weights[:, 1:] = ref_pts
    phys = np.einsum("dc,ncg->ndg", weights, points[cells_p1])  # (ncell, ndof, gdim) physical node coords
    # scale-aware coordinate hash: coincident nodes differ only by FP roundoff (<< tol); distinct nodes
    # are separated by ~mesh spacing (>> tol).
    extent = float(np.max(points.max(axis=0) - points.min(axis=0))) if points.shape[0] else 1.0
    tol = 1e-7 * (extent or 1.0)

    # Dedup on the TOPOLOGICAL ENTITY, not the physical coordinate. A reference point's non-zero
    # weights name exactly the P1 vertices whose entity it lies on (one -> a vertex, two -> an edge,
    # three -> a face), so `(sorted global vertex ids, the weights in that same order)` identifies the
    # entity independently of either cell's local orientation -- and distinguishes two entities that
    # merely COINCIDE in space.
    #
    # Coordinate keying was the right conformity test for one body and the wrong one for two. On a
    # `shape.regions(..., conforming=False)` mesh the interface is coincident *on purpose*: the seeding
    # loop below used to collapse the two bodies' duplicated vertices into one map entry (last writer
    # wins), and every midpoint synthesised there then resolved to a single node -- welding the bodies,
    # silently. Measured on a two-body bar: 37 nodes referenced by BOTH bodies, all on the interface.
    # Harmless for a tie, wrong for contact, where those DOFs could never separate.
    #
    # For a CONFORMING mesh this is the same partition as before: a shared entity carries the same
    # global vertex ids from either side, so it still collapses to one node.
    # `entity_keys` picks WHICH non-conformity this mesh has, because the two want opposite
    # answers:
    #
    #   two independently meshed BODIES -- coincident on purpose, so merging WELDS them.
    #                                      -> key on the entity
    #   a 2:1 HANGING-NODE refinement    -- a coarse edge's node coincides with the fine edges'
    #                                      shared vertex, and merging them is exactly what makes
    #                                      the constrained refinement continuous.
    #                                      -> key on the coordinate
    #
    # Measured, keying the refined case on entities: order-3 on a refined mesh came out 1.8e-02
    # off against a 1e-5 gate. So this is not a better key, it is a different question, and the
    # caller -- which knows whether the domain carries a non-conforming interface -- must say which.
    _wtol = 1e-9
    _wround = 1e-6
    nv = points.shape[0]
    if entity_keys:
        # One key per reference point: the sorted global vertex ids of its entity, the weights in that same order. A
        # reference point's non-zero weights are the same in every cell, so this is one sort per reference point.
        nzs = [np.flatnonzero(np.abs(weights[d]) > _wtol) for d in range(ndof)]
        m = max((nz.size for nz in nzs), default=0)
        keys = np.full((ncell, ndof, 2 * m), -1, dtype=np.int64)
        for d, nz in enumerate(nzs):
            vids = cells_p1[:, nz].astype(np.int64)
            order = np.argsort(vids, axis=1, kind="stable")
            keys[:, d, : nz.size] = np.take_along_axis(vids, order, axis=1)
            keys[:, d, m : m + nz.size] = np.round(weights[d][nz][order] / _wround).astype(np.int64)
        seed = np.full((nv, 2 * m), -1, dtype=np.int64)
        seed[:, 0] = np.arange(nv)
        seed[:, m] = int(round(1.0 / _wround))
    else:
        keys = np.round(phys / tol).astype(np.int64)
        seed = np.round(points / tol).astype(np.int64)
    # The vertices come first, so they keep ids 0..nv-1; a key several of them share (the two faces of a tied interface)
    # names the last of them. Every other key is a new node, numbered in order of first appearance, cell by cell.
    group, first = _row_groups(np.concatenate([seed, keys.reshape(-1, keys.shape[-1])]))
    gid = np.empty(first.size, dtype=np.int64)
    gid[group[:nv]] = np.arange(nv)  # in order: the last vertex of a group stays
    new = np.flatnonzero(first >= nv)
    new = new[np.argsort(first[new], kind="stable")]
    gid[new] = nv + np.arange(new.size)
    cells_k = gid[group[nv:]].reshape(ncell, ndof)
    new_pts = phys.reshape(-1, phys.shape[-1])[first[new] - nv]
    return np.concatenate([points, new_pts]), cells_k


_ROW_HASH_MULTIPLIER = np.uint64(0x100000001B3)
_ROW_HASH_SHIFT = np.uint64(29)


def _row_groups(rows):
    """``(group, first)``: each row's group of equal rows, and each group's first row.

    By a 64-bit hash of the rows, sorted, with neighbours compared in full; a hash collision (none measured on meshes)
    falls back to sorting the columns themselves. A Python dict over tuples took 25 of the 36 s of a 950 k-dof P2 build."""
    n = rows.shape[0]
    if n == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty
    h = np.full(n, 0xCBF29CE484222325, dtype=np.uint64)
    for j in range(rows.shape[1]):
        h = (h ^ rows[:, j].astype(np.uint64)) * _ROW_HASH_MULTIPLIER
        h ^= h >> _ROW_HASH_SHIFT
    order = np.argsort(h)
    r, hs = rows[order], h[order]
    same_row = np.all(r[1:] == r[:-1], axis=1)
    if np.any((hs[1:] == hs[:-1]) & ~same_row):
        order = np.lexsort(rows.T[::-1])
        r = rows[order]
        same_row = np.all(r[1:] == r[:-1], axis=1)
    starts = np.flatnonzero(np.concatenate([[True], ~same_row]))
    group = np.empty(n, dtype=np.int64)
    group[order] = np.cumsum(np.concatenate([[True], ~same_row])) - 1
    return group, np.minimum.reduceat(order, starts)


def _zero_mass_dirichlet_rows(M, bc):
    """Zero a mass matrix's Dirichlet **rows** so ``M u̇ + A u = c`` reads ``u[d]=g``.

    Symmetric Dirichlet (identity rows) is applied to *every* assembled matrix — correct
    for a stiffness operator, but wrong for the **mass**: a constrained DOF must carry no
    time derivative. Zeroing the Dirichlet rows (``A``'s Dirichlet rows are identity, ``c``
    carries ``g``) makes the Dirichlet row of ``(M + dt A) w = M w_old + dt c`` reduce to
    ``u[d] = g``. The Dirichlet *columns* are deliberately kept: they couple a free row to a
    constrained DOF's time derivative (``M_fd·ġ``), which the stepper's ``M(w_new−w_old)``
    captures — essential for **time-varying** Dirichlet and harmless when ``ġ=0`` (the
    constant case). So M is asymmetric here, by design."""
    rows = None if bc is None else getattr(bc, "bc_rows", None)
    if rows is None:
        return M
    rows = jnp.asarray(rows).reshape(-1)
    if rows.shape[0] == 0:
        return M
    return jnp.asarray(M).at[rows, :].set(0.0)


def _zero_mass_dirichlet_rows_sparse(M, bc):
    """BCOO version of :func:`_zero_mass_dirichlet_rows` — zeros the entries in Dirichlet rows
    without densifying, so the transient mass stays sparse (matrix-free matvec, O(nnz) memory)."""
    rows = None if bc is None else getattr(bc, "bc_rows", None)
    if rows is None:
        return M
    rows = jnp.asarray(rows).reshape(-1)
    if rows.shape[0] == 0:
        return M
    keep = jnp.logical_not(jnp.isin(M.indices[:, 0], rows)).astype(M.data.dtype)
    return type(M)((M.data * keep, M.indices), shape=M.shape)


def _zero_forcing_dirichlet_rows(forcing_fn, bc):
    """Wrap a forcing callback ``f(t)`` to zero its Dirichlet rows.

    The transient forcing is the *raw* source load (assembled without Dirichlet
    elimination), so it has entries at constrained DOFs. The Dirichlet rows must read
    ``u[d]=g`` from the load ``c`` alone — a source contributes only to free DOFs — so the
    forcing is zeroed there before it enters the stepper ``M w_old + dt·(c + f(t))``."""
    rows = None if bc is None else getattr(bc, "bc_rows", None)
    if forcing_fn is None or rows is None:
        return forcing_fn
    rows = jnp.asarray(rows).reshape(-1)
    if rows.shape[0] == 0:
        return forcing_fn

    def cleaned(t, args=None):
        return jnp.asarray(forcing_fn(t, args)).reshape(-1).at[rows].set(0.0)

    return cleaned


def _dense_array(A):
    if hasattr(A, "todense"):
        return jnp.asarray(A.todense())
    if hasattr(A, "toarray"):
        return jnp.asarray(A.toarray())
    try:
        return jnp.asarray(A)
    except Exception:
        return jnp.asarray(np.asarray(A))


def _region_mask_arrays_for_domain(domain):
    """Per-cell sub-region masks for the regions this domain's FEM problem uses, in the kernel's fixed
    (sorted) order -- the order ``_build_fem_problem`` recorded in ``domain._fem_region_mask_order``.

    Each is a constant ``(num_cells, 1)`` 0/1 array (the kernel slices a scalar per cell). Cached per region
    on the domain (depends only on the mesh + region geometry), so transient steps and parametric
    re-evaluations don't rebuild them. Returns ``()`` when the problem has no sub-region terms."""
    names = tuple(getattr(domain, "_fem_region_mask_order", ()) or ())
    if not names:
        return ()
    a_cells = getattr(domain, "_fem_assembly_cells", None)
    n_cells = int(np.asarray(a_cells).shape[0]) if a_cells is not None else None
    cache = getattr(domain, "_fem_region_mask_cache", None)
    if cache is None or cache.get("__ncells__") != n_cells:  # invalidate if the assembly mesh changed
        cache = {"__ncells__": n_cells}
        domain._fem_region_mask_cache = cache
    out = []
    for r in names:
        if r not in cache:
            cache[r] = jnp.asarray(_cell_region_mask(domain, r), dtype=_default_float_dtype()).reshape(-1, 1)
        out.append(cache[r])
    return tuple(out)


def _make_internal_vars(
    fe_module,
    temporal_tags,
    t,
    *,
    n_cells: int,
    dtype=None,
    runtime_parameter_tags=(),
    runtime_parameter_values=None,
    region_mask_arrays=(),
    extra_volume_vars=(),
):
    """
    Build the batched volume-variable arrays the kernel slices per cell.

    Volume-var layout (the order every kernel's ``local`` indexing assumes):
    ``[ temporal ... , runtime_parameter ... , region_mask ... , extra ... ]``. Each temporal variable
    is broadcast to shape (n_cells, 1); region masks are constant per-cell arrays (see
    ``_region_mask_arrays_for_domain``) so any path that threads them gets per-region integration.
    """
    vol = []

    if temporal_tags:
        from ...trace import TAU_PREV_TAG

        if TAU_PREV_TAG in temporal_tags:
            raise NotImplementedError(
                "jno.fem: `tau.i(-1)` (the previous step of a load-path march) is delivered by the native "
                "2-D/3-D Lagrange assembler only; this form assembles through another route (1-D, a non-nodal "
                "element family, or VPINN), which would read the current tau in its place and make every step "
                "size zero. Use a native 2-D/3-D nodal-Lagrange form."
            )
        t0 = jnp.asarray(t, dtype=dtype)
        t_batched = jnp.full((int(n_cells), 1), t0, dtype=t0.dtype)
        vol.extend([t_batched for _ in temporal_tags])
    # Parameter values, in runtime_parameter_tags order, broadcast per cell.
    rpv = runtime_parameter_values or {}
    for name in runtime_parameter_tags:
        p = jnp.asarray(rpv[name], dtype=dtype)
        flat = p.reshape(-1)
        if flat.shape[0] == 1:
            # scalar parameter -> same value in every cell (broadcast to quad in-kernel)
            vol.append(jnp.full((int(n_cells), 1), flat[0], dtype=p.dtype))
        else:
            # field parameter (node- or cell-based) -> pass the global array through;
            # the per-cell gather slices it, the kernel interpolates.
            vol.append(flat)
    # Sub-region masks, after the runtime parameters (matches the evaluator's RegionMask index).
    for m in region_mask_arrays:
        vol.append(jnp.asarray(m, dtype=dtype).reshape(int(n_cells), 1))
    for v in extra_volume_vars:
        arr = jnp.asarray(v, dtype=dtype)
        if arr.ndim == 0:
            arr = jnp.full((int(n_cells), 1), arr, dtype=arr.dtype)
        vol.append(arr)

    return fe_module.InternalVars(volume_vars=tuple(vol))


def _interface_frame(m_pts: np.ndarray, s_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormal tangential frame ``(dim-1, dim)`` and origin for a tied/periodic interface pair.

    Matching a secondary node against the main face means comparing the two **in the interface**, with
    the across-interface coordinate removed. This used to be done by dropping the single global axis
    whose tag means differed most, which silently assumes the faces are planar, axis-aligned, and
    separated by a pure translation along that axis. A **tied** interface breaks that outright — both
    faces are coincident, so every mean difference is ~0 and the dropped axis is whichever coordinate
    happened to carry the largest rounding error — and so does any periodic cell whose lattice vector
    is not a global axis.

    The frame generalises it: its rows are the ``dim-1`` directions of greatest variance of the main
    face's own point cloud — an orthonormal basis of the face's tangent plane, from an SVD. Projecting
    onto them removes exactly the across-interface coordinate and nothing else.

    For the planar axis-aligned case the rows span the same plane the transverse axes did, and
    nearest-neighbour distances, edge parameters and barycentric weights are all invariant under a
    rotation *within* that plane — so the existing conforming and non-matching periodic paths return
    bit-comparable results.

    **Limitation:** one frame per tie, so main and secondary must be (near-)parallel. A wedge-shaped or
    closed (cylindrical) interface has no single tangent plane; the degeneracy guard below catches the
    fully-collapsed cases, but a strongly curved face is merely projected, not refused.
    """
    dim = int(m_pts.shape[1])
    ref = m_pts if m_pts.shape[0] >= dim else np.concatenate([m_pts, s_pts], axis=0)
    origin = ref.mean(axis=0)
    if dim == 1:
        # A 1-D "interface" is a single point: there is no in-interface coordinate at all. The empty
        # (0, 1) frame projects every node to a zero-length vector, so every secondary sits at distance 0
        # from the main and ties exactly -- which is what dropping the only axis did before.
        return np.zeros((0, 1)), origin
    _u, sv, vt = np.linalg.svd(ref - origin, full_matrices=True)
    if sv.size < dim - 1 or float(sv[0]) <= 0.0:
        raise ValueError(
            "Periodic/tied interface: the main face collapses to a single point, so no tangent "
            "plane can be fitted. Check that the tagged region actually selects a boundary face."
        )
    if dim > 2 and float(sv[dim - 2]) <= 1.0e-8 * float(sv[0]):
        raise ValueError(
            "Periodic/tied interface: the main face is degenerate (its nodes are collinear), so no "
            "tangent plane can be fitted. In 3-D a tied face must be a surface, not an edge — check "
            "the tag predicate selects a 2-D patch of the boundary."
        )
    return np.ascontiguousarray(vt[: dim - 1]), origin


def _edge_shape(xi: np.ndarray, k: int) -> np.ndarray:
    """Lagrange shape values ``(..., k)`` on a reference edge at local coordinate(s) ``xi in [0, 1]``.

    ``k == 2`` is the P1 edge ``(a, b)``; ``k == 3`` the P2 edge ``(a, b, mid)`` -- the node order the
    facet tables use, with the midside node LAST."""
    xi = np.asarray(xi, dtype=float)
    if k == 2:
        return np.stack([1.0 - xi, xi], axis=-1)
    if k == 3:
        return np.stack([2.0 * (xi - 0.5) * (xi - 1.0), 2.0 * xi * (xi - 0.5), -4.0 * xi * (xi - 1.0)], axis=-1)
    raise ValueError(f"edge facets carry 2 (P1) or 3 (P2) nodes, got {k}")


def _facet_dual_coeffs(k: int, qp: np.ndarray, qw: np.ndarray) -> np.ndarray:
    """Element-local **dual** basis coefficients ``A``: ``psi_i = sum_k A_ik N_k`` is biorthogonal to
    the primal basis, ``int psi_i N_j = delta_ij int N_i``.

    Rather than hard-coding the dual functions per element order, build them from the facet mass
    matrix: with ``Mass_ij = int N_i N_j`` and ``d_i = int N_i``, taking ``A = diag(d) Mass^-1`` gives
    ``int psi_i N_j = (A Mass)_ij = d_i delta_ij`` by construction. For the P1 edge this recovers the
    textbook ``psi_0 = 2 - 3xi``, ``psi_1 = 3xi - 1`` (Wohlmuth, SIAM J. Numer. Anal. 38(3):989-1012,
    2000, §3), and it extends to P2 with no extra algebra.

    Biorthogonality is **element-local**, so the assembled ``D`` is diagonal only when the segments
    cover each secondary facet completely -- which :func:`_mortar_rows_2d` checks and refuses otherwise.
    The reference-element coefficients carry over unchanged to a straight physical edge, whose
    Jacobian is constant and cancels between ``Mass`` and ``d``."""
    return _dual_coeffs(_edge_shape(qp, k), qw)


def _dual_coeffs(shape_vals: np.ndarray, qw: np.ndarray) -> np.ndarray:
    """Dual coefficients ``A = diag(d) Mass^-1`` from tabulated shape values ``(n_q, n_loc)`` and
    quadrature weights -- the element-shape-agnostic core of :func:`_facet_dual_coeffs`, shared by the
    2-D (edge) and 3-D (triangle) mortar paths."""
    mass = shape_vals.T @ (qw[:, None] * shape_vals)
    return np.diag(qw @ shape_vals) @ np.linalg.inv(mass)


def _tri_shape(bary: np.ndarray, k: int) -> np.ndarray:
    """Lagrange shape values ``(..., k)`` on a triangle from barycentric coordinates ``(..., 3)``.

    ``k == 3`` is the P1 triangle ``(a, b, c)``; ``k == 6`` the P2 triangle
    ``(a, b, c, mab, mbc, mca)`` -- the node order the facet tables use, matching the 3-D branch of
    :func:`_periodic_facet_weights`."""
    l0, l1, l2 = bary[..., 0], bary[..., 1], bary[..., 2]
    if k == 3:
        return np.stack([l0, l1, l2], axis=-1)
    if k == 6:
        return np.stack(
            [
                l0 * (2.0 * l0 - 1.0),
                l1 * (2.0 * l1 - 1.0),
                l2 * (2.0 * l2 - 1.0),
                4.0 * l0 * l1,
                4.0 * l1 * l2,
                4.0 * l2 * l0,
            ],
            axis=-1,
        )
    if k == 4:
        # A hexahedron's facet reaches here only on the INTEGRATED (mortar) path, which clips triangles
        # and has no quadrilateral analogue yet. The COLLOCATED path does support it -- bilinear weights
        # from the inverse of the facet's own map, see `_periodic_facet_weights` -- so a non-matching tie
        # across a hex facet works; it is the mortar coupling specifically that does not.
        raise NotImplementedError(
            "an INTEGRATED (mortar) tie across a HEXAHEDRAL facet is not supported: the mortar rows clip "
            "triangles, and these weights are barycentric, which would interpolate a quadrilateral facet "
            "from three of its four nodes. The collocated coupling handles it and is what a hex tie uses; "
            "reaching this means the mortar path was selected for a quad facet, which is a bug."
        )
    raise ValueError(f"triangle facets carry 3 (P1) or 6 (P2) nodes, got {k}")


def _tri_bary(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Barycentric coordinates ``(n, 3)`` of planar points ``x`` ``(n, 2)`` in the triangle ``v``
    ``(3, 2)``. Affine, so it is invariant to the in-plane rotation the interface frame is free in."""
    jac = np.column_stack([v[1] - v[0], v[2] - v[0]])  # (2, 2)
    lam = np.linalg.solve(jac, (np.atleast_2d(x) - v[0]).T)  # (2, n)
    return np.stack([1.0 - lam[0] - lam[1], lam[0], lam[1]], axis=-1)


def _signed_area(poly: np.ndarray) -> float:
    """Shoelace signed area of a planar polygon ``(n, 2)``; positive when counter-clockwise."""
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _as_ccw(poly: np.ndarray) -> np.ndarray:
    """The same polygon wound counter-clockwise, which is what :func:`_clip_convex` assumes."""
    return poly[::-1] if _signed_area(poly) < 0.0 else poly


def _clip_convex(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Intersection of two **convex, counter-clockwise** planar polygons (Sutherland & Hodgman,
    *Commun. ACM* 17(1):32-42, 1974): clip the subject successively against each half-plane of the
    clip polygon.

    Two triangles intersect in a convex polygon of at most 6 vertices. Returns ``(n, 2)``; fewer than
    3 vertices means the overlap is empty or degenerate (a touching edge or corner), which the caller
    drops -- such a contact carries zero area and contributes nothing to the mortar integral.
    """
    out = [np.asarray(p, dtype=float) for p in subject]
    n_clip = len(clip)
    for i in range(n_clip):
        if len(out) < 3:
            return np.zeros((0, 2))
        a, b = clip[i], clip[(i + 1) % n_clip]
        edge = b - a
        prev, out = out, []
        for j in range(len(prev)):
            p, q = prev[j - 1], prev[j]
            # >= 0 is "left of / on" the directed edge a->b, i.e. inside a CCW clip polygon
            sp = edge[0] * (p[1] - a[1]) - edge[1] * (p[0] - a[0])
            sq = edge[0] * (q[1] - a[1]) - edge[1] * (q[0] - a[0])
            if sq >= 0.0:
                if sp < 0.0:
                    out.append(p + (q - p) * (sp / (sp - sq)))
                out.append(q)
            elif sp >= 0.0:
                out.append(p + (q - p) * (sp / (sp - sq)))
    return np.asarray(out) if len(out) >= 3 else np.zeros((0, 2))


def _tri_quadrature(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss x Gauss on the unit square, Duffy-mapped to the reference triangle.

    ``(u, v) -> (u, v(1-u))`` has Jacobian ``1-u``, so an ``n x n`` tensor rule integrates a degree
    ``2n-2`` polynomial exactly (the Jacobian costs one degree in ``u``). Returns barycentric
    coordinates ``(n_q, 3)`` and weights summing to 1/2 -- the reference triangle's area.

    Chosen over a tabulated symmetric rule because it is one formula at every order, so the P1 and P2
    facet cases share it and the exactness is checkable by integrating monomials."""
    g, gw = np.polynomial.legendre.leggauss(n)
    g, gw = 0.5 * (g + 1.0), 0.5 * gw
    u, v = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
    wu, wv = (a.ravel() for a in np.meshgrid(gw, gw, indexing="ij"))
    x, y = u, v * (1.0 - u)
    return np.stack([1.0 - x - y, x, y], axis=-1), wu * wv * (1.0 - u)


def _tri_dual_available(k: int) -> bool:
    """Can a biorthogonal dual basis be built on a ``k``-node triangle by ``A = diag(d) Mass^-1``?

    Only when every ``d_i = int N_i`` is non-zero. That holds for edges at any order and for the P1
    triangle, but **the P2 triangle's vertex functions integrate to exactly zero**::

        int_T L_a (2 L_a - 1) dA = 2/12 - 1/6 = 0

    so ``diag(d)`` is singular and this construction collapses.

    **Rescaling does not rescue it, and no better basis exists for this architecture.** Taking
    ``c_i = 1`` (``psi = Mass^-1 N``) does give an exactly biorthogonal basis with ``D = I``, and it
    transfers constant/linear/quadratic fields exactly -- but its span does not contain the linear
    functions, because the coefficients needed for that are ``Mass_e . 1``, which varies per element
    while the basis coefficients are global. Lamichhane's thesis proves this is unavoidable: under
    ``supp phi_i == supp mu_i`` (a locally supported dual basis, one multiplier per secondary DOF, exactly
    jNO's structure) **Lemma 3.4** shows there is *no* dual multiplier space containing the piecewise
    linear hat functions for quadratic simplicial elements in 3-D -- and containing them is what the
    optimal a priori error estimate needs. The published remedy uses a multiplier space of *lower*
    dimension than the secondary trace space, which makes ``D`` rectangular and the tie a constrained
    solve rather than an elimination; jNO's prolongation cannot express that.

    Note the boundary matches exactly: the same source records that in **two** dimensions the
    quadratic dual space *does* contain the linear hats, which is why the P2 edge path above is sound.

    B. Lamichhane, *Higher Order Mortar Finite Elements with Dual Lagrange Multiplier Spaces and
    Applications*, PhD thesis, Univ. Stuttgart 2006, Remark 2.10 and Lemma 3.4; see also Lamichhane,
    Stevenson & Wohlmuth, *Numer. Math.* 102:93-121, 2005.

    So a P2 triangular interface keeps the collocated coupling and the ``coupling`` key reports it.
    The check is computed rather than hard-coded to the node count so it also guards any element type
    added later whose shape functions have a zero integral.
    """
    if k not in (3, 6):
        # This is an availability QUERY, so an unsupported facet is a False, not a raise. A
        # quadrilateral facet (k = 4, a hexahedron's) has no triangular shape functions to integrate
        # -- asking `_tri_shape` for them aborted the whole periodic build here, before the caller
        # ever reached its node-to-node matching, which is what a conforming hex mesh needs and
        # which does not involve a dual basis at all.
        return False
    bary, w = _tri_quadrature(k // 3 + 2)
    d = np.abs(w @ _tri_shape(bary, k))
    return bool(d.min() > 1.0e-12 * float(d.max()))


def _covers_local_3d(s_facets: np.ndarray, m_facets: np.ndarray, pts3: np.ndarray) -> bool:
    """Does the main surface actually lie under the secondary one, measured IN SPACE?

    The global-frame test below asks whether each secondary vertex falls inside some main triangle
    after both are flattened onto one plane. On a curved interface that flattening folds, the
    containment fails for reasons that have nothing to do with the surfaces, and the tie degrades to
    collocation without a word -- measured on nested spheres, `coupling='collocated'` and a
    constant-gradient patch-test error of 9.8e-01.

    Here the question is asked directly: every secondary vertex must sit on the main surface, i.e. its
    closest point on the main facets must be nearer than a fraction of a facet radius. Two coincident
    surfaces pass however they curve; two genuinely mismatched ones still fail, which is what keeps a
    ragged interface on the collocated path.
    """
    from .contact_search import project_points

    P = np.asarray(pts3, dtype=float)
    sf = np.asarray(s_facets, dtype=int)
    mf = np.asarray(m_facets, dtype=int)
    if sf.size == 0 or mf.size == 0:
        return False
    q = P[unique_values(sf[:, :3])]
    ids, w, _g0, _a = project_points(q, mf, P, np.tile(np.eye(1, P.shape[1], 0), (len(q), 1)))
    proj = np.einsum("qk,qkd->qd", w, P[ids])
    # Judge each vertex against the facet it actually landed on, not against the median facet of the
    # mesh. A chord's distance from the surface it approximates grows with THAT chord, and gmsh
    # grades a curved surface: here a sphere meshed at 0.4 has a median facet radius of 0.23 and a
    # largest of 0.54. Two vertices sitting over those big facets were 0.11 away -- 0.22 of their own
    # facet, comfortably inside the fraction below -- and the median-based bound rejected the whole
    # interface for it, sending a perfectly coincident pair to collocation.
    nv = 2 if P.shape[1] == 2 else 3
    Vq = P[np.asarray(ids, dtype=int)[:, :nv]]
    local_rad = np.linalg.norm(Vq - Vq.mean(axis=1)[:, None, :], axis=2).max(axis=1)
    return bool(np.all(np.linalg.norm(proj - q, axis=1) <= 0.25 * local_rad))


def _main_covers_secondary_3d(s_facets: np.ndarray, m_facets: np.ndarray, loc: np.ndarray) -> bool:
    """Does every secondary facet vertex lie inside some main triangle? The 3-D counterpart of
    :func:`_faces_span_the_same_extent`.

    A mortar integral over the secondary face needs the main basis defined underneath all of it. In 2-D
    that reduces to an interval containment; in 3-D the faces can also be *ragged* (equal bounding
    boxes, mismatched boundaries), so the test is per-vertex containment rather than an extent
    comparison. Failing it means the tie keeps the collocated coupling and reports so.
    """
    s = np.asarray(s_facets, int)[:, :3]
    m = np.asarray(m_facets, int)[:, :3]
    if s.size == 0 or m.size == 0:
        return False
    pts = np.asarray(loc, dtype=float)[unique_values(s)]
    best = np.full(len(pts), -np.inf)
    for f in range(m.shape[0]):
        v = np.asarray(loc, dtype=float)[m[f]]
        if abs(_signed_area(v)) <= 0.0:
            continue
        best = np.maximum(best, _tri_bary(pts, v).min(axis=1))
    return bool(np.all(best >= -1.0e-9))


def _facet_rim_nodes(facets: np.ndarray, *, edges: bool) -> np.ndarray:
    """Global ids of the nodes on the **topological boundary** of a facet patch.

    A sub-facet used by exactly one facet of the patch is on its rim; the nodes of those sub-facets are
    the rim nodes. Written here in numpy rather than reusing ``MeshUtils.extract_boundary_edges`` to keep
    the solver free of a domain-layer import, and because the 2-D case needs a rule that helper does not
    have -- see below.

    ``edges=True`` for a 1-D interface (edge facets, a chain): a rim node is a vertex used by one edge.
    **Columns 0 and 1 only.** A P2 midside node lies in exactly one edge by construction and is interior
    to it, so counting every column would mark every midside node as rim and leave almost nothing tied.
    The column convention is the file's own (see ``_mortar_rows_2d``: "Columns 0, 1 are the edge endpoints
    at every order").
    """
    f = np.asarray(facets)
    if f.ndim != 2 or f.size == 0:
        return np.empty(0, dtype=np.int64)
    if edges:
        ids, counts = np.unique(f[:, :2].reshape(-1), return_counts=True)
        return ids[counts == 1].astype(np.int64)
    tri = f[:, :3]
    e = np.sort(np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=1).reshape(-1, 2), axis=1)
    uniq, counts = np.unique(e, axis=0, return_counts=True)
    return unique_values(uniq[counts == 1]).astype(np.int64) if uniq.size else np.empty(0, dtype=np.int64)


def _rim_redistribution(facets: np.ndarray, s_at: Dict[int, int], n_s: int, *, edges: bool, rim_nodes: Any = None):
    """``(is_rim, C)`` — which local secondary indices are on the rim, and how each rim multiplier's
    weight is redistributed onto interior ones.

    The multiplier of an interior node ``i`` becomes ``psi_i + sum_p C[i,p] psi_p`` over rim nodes ``p``.
    Adding a rim dual to an interior one leaves ``int psi_i N_j = d_i delta_ij`` untouched for every
    eliminated ``j``, so ``D`` stays diagonal on the eliminated columns and the tie stays an elimination
    rather than becoming a constrained solve. The one condition consistency needs is a **column** sum::

        sum_{i interior} C[i, p] == 1     for every rim node p

    which is ``sum psi~ == 1`` restated -- the property the patch test rests on, and exactly what dropping
    the rim multipliers without redistributing would destroy.

    The rule is an equal split over the rim node's interior neighbours in the patch. In 2-D P1 that is a
    single neighbour, so it reduces to Wohlmuth's ``c = 1`` (Lamichhane, *Higher Order Mortar Finite
    Elements with Dual Lagrange Multiplier Spaces*, PhD thesis 2006, §2.3 Thm 2.8 at p=1; the
    general-order form of Wohlmuth, SIAM J. Numer. Anal. 38(3):989-1012, 2000, §3). One rule for both
    dimensions rather than a per-case table.
    """
    is_rim = np.zeros(n_s, dtype=bool)
    C = np.zeros((n_s, n_s))
    rim_global = (
        _facet_rim_nodes(facets, edges=edges) if rim_nodes is None else np.asarray(sorted(rim_nodes), dtype=np.int64)
    )
    rim_local = np.array([s_at[int(g)] for g in rim_global if int(g) in s_at], dtype=int)
    if rim_local.size == 0:
        return is_rim, C  # closed patch: no rim, the transform is the identity
    is_rim[rim_local] = True

    cols = np.asarray(facets)[:, :2] if edges else np.asarray(facets)[:, :3]
    adj: Dict[int, set] = {i: set() for i in range(n_s)}
    for row in cols:
        ids = [s_at[int(x)] for x in row if int(x) in s_at]
        for a in ids:
            adj[a].update(i for i in ids if i != a)

    for p in rim_local:
        # nearest interior nodes, widening through the patch if the 1-ring is all rim (a narrow strip)
        seen, frontier = {int(p)}, set(adj[int(p)])
        targets: List[int] = []
        while frontier and not targets:
            targets = sorted(i for i in frontier if not is_rim[i])
            if targets:
                break
            seen |= frontier
            frontier = {j for i in frontier for j in adj[i]} - seen
        if not targets:
            continue  # every node of this patch is rim; caller falls back to collocation
        C[np.asarray(targets, dtype=int), int(p)] = 1.0 / len(targets)
    return is_rim, C


def _apply_rim_modification(diag, cross, s_nodes, m_nodes, is_rim, C):
    """``{secondary node: [(node, weight)]}`` from the assembled ``D``/``M`` under the modified space.

    Interior rows gain the redistributed rim contributions; rim nodes get **no row at all**, which is
    what keeps them out of ``secondary_set`` and therefore kept DOFs -- no exclusion machinery needed.
    The rim entries are negative and point at nodes on the *secondary* side; ``prolongation_from_ties``
    resolves those to themselves because they are kept.
    """
    interior = np.flatnonzero(~is_rim)
    if interior.size == 0:
        return {}  # nothing to eliminate; the caller falls back to collocation
    tc = cross + C @ cross  # (T M)_i = M_i + sum_p C[i,p] M_p
    rows_out: Dict[int, List[Tuple[int, float]]] = {}
    for i in interior:
        w_main = tc[i] / diag[i]
        row = [(int(s_nodes[j]), -float(C[i, j] * diag[j] / diag[i])) for j in np.flatnonzero(C[i])]
        row += [(int(m_nodes[j]), float(w_main[j])) for j in np.flatnonzero(np.abs(w_main) > 1.0e-14)]
        rows_out[int(s_nodes[i])] = row
    return rows_out


def _mortar_rows_3d(
    s_facets: np.ndarray,
    m_facets: np.ndarray,
    loc: np.ndarray,
    *,
    span: float,
    rim_nodes: Any = None,
    pts3: Any = None,
) -> Dict[int, List[Tuple[int, float]]]:
    """Dual-mortar prolongation rows for a **3-D** interface, whose facets are triangles.

    Same constraint as :func:`_mortar_rows_2d` -- ``D u_s = M u_m`` with a diagonal ``D`` from the
    dual basis -- but the segmentation is genuine polygon geometry rather than an interval
    intersection: each secondary triangle is clipped against every main triangle it overlaps
    (:func:`_clip_convex`), the clip polygon is fan-triangulated, and each sub-triangle carries its
    own quadrature (Puso & Laursen, *CMAME* 193:601-629, 2004).

    This is the case that motivates the whole coupling: point-in-triangle collocation is not an L2
    projection on a surface, so it fails the constant-stress patch test in 3-D where the 2-D edge case
    happens to pass it.

    ``pts3`` switches the geometry into a frame built **per secondary facet** from that facet's own
    vertices, rather than one plane fitted to the whole interface. That is what a curved interface
    needs: with a single global frame the areas are PROJECTED areas, and on a sphere the projection
    folds -- measured, a secondary facet of area 0.0189193 came back covered 0.0378387, exactly twice,
    and at a coarser mesh the containment gate failed instead and the tie degraded silently to
    collocation with a constant-gradient patch-test error of 9.8e-01.

    Projecting each candidate main triangle into the secondary facet's own plane is the standard
    mortar projection and is second-order accurate in the facet size for any smooth surface. Nothing
    else changes: the clipping, the fan triangulation, the quadrature and the dual basis never knew
    where their coordinates came from.

    Without ``pts3`` the old global-frame path is used unchanged, which keeps a planar interface
    bit-identical.
    """
    s_facets = np.asarray(s_facets, dtype=int)
    m_facets = np.asarray(m_facets, dtype=int)
    ks, km = int(s_facets.shape[1]), int(m_facets.shape[1])
    xy = np.asarray(loc, dtype=float)

    s_nodes, m_nodes = unique_values(s_facets), unique_values(m_facets)
    s_at = {int(v): i for i, v in enumerate(s_nodes)}
    m_at = {int(v): i for i, v in enumerate(m_nodes)}
    diag = np.zeros(len(s_nodes))
    cross = np.zeros((len(s_nodes), len(m_nodes)))

    bary_q, w_q = _tri_quadrature(max(ks, km) // 3 + 2)
    dual = _dual_coeffs(_tri_shape(bary_q, ks), w_q)
    area_tol = 1.0e-12 * max(span, 1.0) ** 2

    # Bounding boxes make the facet pairing O(n_s + n_m) per secondary in practice instead of a full
    # O(n_s * n_m) Python double loop, which a face of a few thousand triangles would not survive.
    P3 = None if pts3 is None else np.asarray(pts3, dtype=float)
    if P3 is None:
        m_v = xy[m_facets[:, :3]]  # (n_m, 3, 2)
        m_lo, m_hi = m_v.min(axis=1), m_v.max(axis=1)
    else:
        # A box overlap in the flattened coordinate is meaningless once the surface curves, so pair by
        # PROXIMITY in space instead -- the same centroid/radius + KD-tree the contact pairing uses.
        from scipy.spatial import cKDTree

        from .contact_search import facet_geometry

        _mV, m_cent, m_rad = facet_geometry(m_facets, P3)
        m_tree, m_reach = cKDTree(m_cent), float(m_rad.max())

    for e in range(s_facets.shape[0]):
        if P3 is None:
            sv = xy[s_facets[e, :3]]
            area_e = abs(_signed_area(sv))
            if area_e <= area_tol:
                continue
            s_lo, s_hi = sv.min(axis=0), sv.max(axis=0)
            near = np.flatnonzero(np.all(m_lo <= s_hi, axis=1) & np.all(m_hi >= s_lo, axis=1))
        else:
            V3 = P3[s_facets[e, :3]]
            e1, e2 = V3[1] - V3[0], V3[2] - V3[0]
            nrm = np.cross(e1, e2)
            n2 = float(np.linalg.norm(nrm))
            if 0.5 * n2 <= area_tol:  # a sliver: its local frame is ill-conditioned. Skip on the TRUE
                continue  # 3-D area, never the projected one, which can vanish spuriously.
            t1 = e1 / np.linalg.norm(e1)
            t2 = np.cross(nrm / n2, t1)
            org, F = V3[0], np.stack([t1, t2])  # the secondary facet's OWN plane
            sv = (V3 - org) @ F.T
            area_e = abs(_signed_area(sv))  # == the true 3-D area, by construction
            cen = V3.mean(axis=0)
            near = np.asarray(
                m_tree.query_ball_point(
                    cen, float(np.linalg.norm(V3 - cen, axis=1).max()) + m_reach + 1e-9 * max(span, 1.0)
                ),
                dtype=int,
            )
        rows = [s_at[int(v)] for v in s_facets[e]]
        sv_ccw = _as_ccw(sv)
        covered = 0.0
        for f in near:
            mv = xy[m_facets[f, :3]] if P3 is None else (P3[m_facets[f, :3]] - org) @ F.T
            poly = _clip_convex(sv_ccw, _as_ccw(mv))
            if poly.shape[0] < 3:
                continue
            cols = [m_at[int(v)] for v in m_facets[f]]
            for i in range(1, poly.shape[0] - 1):  # fan-triangulate the convex clip polygon
                sub = poly[[0, i, i + 1]]
                a_sub = abs(_signed_area(sub))
                if a_sub <= area_tol:
                    continue
                covered += a_sub
                x_q = bary_q @ sub  # barycentric -> cartesian on the sub-triangle
                n_s = _tri_shape(_tri_bary(x_q, sv), ks)
                n_m = _tri_shape(_tri_bary(x_q, mv), km)
                psi = n_s @ dual.T
                w = w_q * (a_sub / 0.5)  # reference weights sum to 1/2; rescale to the real area
                diag[rows] += np.einsum("qi,qi,q->i", psi, n_s, w)
                cross[np.ix_(rows, cols)] += np.einsum("qi,qj,q->ij", psi, n_m, w)

        if abs(covered - area_e) > 1.0e-8 * area_e:
            raise ValueError(
                f"Mortar segmentation covered {covered:.6g} of a secondary facet of area {area_e:.6g}. "
                "The main face contains the secondary face's vertices, so this is a HOLE in the main "
                "face -- its triangles do not tile it. Check the main tag selects a connected set "
                "of whole boundary facets."
            )

    if np.any(np.abs(diag) <= area_tol):
        raise ValueError(
            "Mortar coupling produced a singular secondary mass diagonal; a tied secondary node carries no "
            "facet area. Check the secondary tag selects whole boundary facets, not isolated nodes."
        )
    # Boundary-modified multiplier space: the multipliers of rim nodes are redistributed onto their
    # interior neighbours and the rim nodes get no row, so they stay kept DOFs. Without this the rim
    # multipliers enforce an averaged continuity where their support leaves the interface, dragging
    # outer-boundary flux into interior interface equations (measured: the tangential modes at 1.07e-02
    # and 8.4e-03 while the constant and normal ones were at round-off).
    _is_rim, _C = _rim_redistribution(s_facets, s_at, len(s_nodes), edges=False, rim_nodes=rim_nodes)
    return _apply_rim_modification(diag, cross, s_nodes, m_nodes, _is_rim, _C)


def _faces_span_the_same_extent(s_facets: np.ndarray, m_facets: np.ndarray, loc: np.ndarray, *, span: float) -> bool:
    """Does the main face cover the secondary face, so a mortar integral over the secondary is well posed?

    A mortar constraint integrates over the secondary face and needs the main basis defined everywhere
    under it. Two tagged faces do **not** always cover the same extent: a face tagged from geometry
    can exclude its corner nodes, leaving the two sides of a periodic pair with different lengths
    (measured here: a main spanning ``y in [0.1, 0.9]`` against a secondary spanning
    ``[0.0435, 0.9565]``). Collocation tolerates that by clamping each stray secondary node to the nearest
    main facet's endpoint; an integral cannot, so such a tie keeps the collocated coupling and says
    so through the ``coupling`` key rather than integrating over a domain the main does not cover.

    Faces built from a ``domain.tag`` predicate include their corners by construction and pass.
    """
    t = np.asarray(loc, dtype=float)[:, 0]
    s, m = t[np.asarray(s_facets, int)[:, :2]], t[np.asarray(m_facets, int)[:, :2]]
    if s.size == 0 or m.size == 0:
        return False
    tol = 1.0e-8 * max(span, 1.0)
    return bool(m.min() <= s.min() + tol and m.max() >= s.max() - tol)


def _mortar_rows_2d(
    s_facets: np.ndarray,
    m_facets: np.ndarray,
    loc: np.ndarray,
    *,
    span: float,
    rim_nodes: Any = None,
) -> Dict[int, List[Tuple[int, float]]]:
    """Dual-mortar prolongation rows for a **2-D** interface, whose facets are edges.

    The tie is imposed in the integral sense of the mortar method (Bernardi/Maday/Patera 1994; dual
    multiplier spaces from Wohlmuth 2000) rather than collocated at secondary nodes:

        ``int_G psi_i (u_s - u_m . Phi) dG = 0``   =>   ``D u_s = M u_m``,
        ``D_ij = int_G psi_i N_j^s``,  ``M_ij = int_G psi_i (N_j^m . Phi)``

    With the dual ``psi`` of :func:`_facet_dual_coeffs`, ``D`` is **diagonal**, so the secondary DOFs
    eliminate explicitly as ``u_s = D^-1 M u_m`` -- the same one-row-per-secondary shape the collocated
    path produces, and the same shape the existing reduction consumes. Unlike collocation this passes
    the constant-stress patch test and transfers momentum in a variationally balanced way.

    Both integrals are taken over the **segments**: each secondary edge clipped against every main edge
    it overlaps (Puso & Laursen, CMAME 193:601-629, 2004). In 2-D the interface coordinate is scalar,
    so clipping is an interval intersection and is exact -- no polygon geometry is involved.

    ``loc`` is the ``(n_nodes, 1)`` projection onto the interface frame; ``span`` is the interface
    extent, used to scale the degeneracy and coverage tolerances. Returns
    ``{secondary_node_id: [(main_node_id, weight), ...]}``.
    """
    s_facets = np.asarray(s_facets, dtype=int)
    m_facets = np.asarray(m_facets, dtype=int)
    ks, km = int(s_facets.shape[1]), int(m_facets.shape[1])
    t = np.asarray(loc, dtype=float)[:, 0]

    # Columns 0, 1 are the edge endpoints at every order (a midside node is interior to the edge).
    sa, sb = t[s_facets[:, 0]], t[s_facets[:, 1]]
    ma, mb = t[m_facets[:, 0]], t[m_facets[:, 1]]

    s_nodes = unique_values(s_facets)
    m_nodes = unique_values(m_facets)
    s_at = {int(n): i for i, n in enumerate(s_nodes)}
    m_at = {int(n): i for i, n in enumerate(m_nodes)}
    diag = np.zeros(len(s_nodes))
    cross = np.zeros((len(s_nodes), len(m_nodes)))

    # psi (degree p) x N^m (degree p) is degree 2p; this Gauss rule is exact through 2*max(ks,km)+1.
    qp, qw = np.polynomial.legendre.leggauss(max(ks, km) + 2)
    qp, qw = 0.5 * (qp + 1.0), 0.5 * qw  # [-1, 1] -> [0, 1]
    dual = _facet_dual_coeffs(ks, qp, qw)
    seg_tol = 1.0e-10 * max(span, 1.0)

    for e in range(s_facets.shape[0]):
        e_lo, e_hi = min(sa[e], sb[e]), max(sa[e], sb[e])
        length = sb[e] - sa[e]  # signed: the local coordinate must follow the facet's own orientation
        if abs(length) <= seg_tol:
            continue
        rows = [s_at[int(n)] for n in s_facets[e]]
        covered = 0.0
        for f in range(m_facets.shape[0]):
            c0 = max(e_lo, min(ma[f], mb[f]))
            c1 = min(e_hi, max(ma[f], mb[f]))
            seg = c1 - c0
            if seg <= seg_tol:
                continue
            covered += seg
            tq = c0 + qp * seg  # quadrature points along the interface, in interface coordinates
            n_s = _edge_shape((tq - sa[e]) / length, ks)  # (n_q, ks)
            n_m = _edge_shape((tq - ma[f]) / (mb[f] - ma[f]), km)  # (n_q, km)
            psi = n_s @ dual.T
            w = qw * seg  # ds along a straight interface is dt, so these are physical lengths
            cols = [m_at[int(n)] for n in m_facets[f]]
            diag[rows] += np.einsum("qi,qi,q->i", psi, n_s, w)
            cross[np.ix_(rows, cols)] += np.einsum("qi,qj,q->ij", psi, n_m, w)

        _len = e_hi - e_lo
        if abs(covered - _len) > 1.0e-8 * max(_len, seg_tol):
            # OVER-coverage and UNDER-coverage have opposite causes, and calling both a "hole" sent
            # the reader looking for a gap that was not there. Covering a facet more than once means
            # the interface FOLDS onto itself under the single tangent-plane projection this method
            # parametrises by (see `_interface_frame`): a beam standing in a channel touches the fluid
            # on three faces, and its two parallel sides land on the same interval, so every secondary
            # edge finds main edges on the far face too. Measured there: 0.1059 covered of a 0.0529
            # facet -- exactly twice.
            if covered > _len:
                raise ValueError(
                    f"Mortar segmentation covered {covered:.6g} of a secondary facet of length "
                    f"{_len:.6g} -- {covered / _len:.2f}x, so the main face overlaps ITSELF once "
                    "projected onto the interface. The mortar parametrises an interface by a single "
                    "tangent plane, so it needs a (near-)flat one; this interface turns a corner "
                    "(e.g. a body embedded in another, touching it on several faces) and folds. Tie "
                    "each flat face as its own interface, or use a conforming mesh there."
                )
            raise ValueError(
                f"Mortar segmentation covered {covered:.6g} of a secondary facet of length "
                f"{_len:.6g}. The two faces span the same extent, so this is a HOLE in the "
                "main face -- its facets do not tile it. Check the main tag selects a connected "
                "set of whole boundary facets."
            )

    if np.any(np.abs(diag) <= seg_tol):
        raise ValueError(
            "Mortar coupling produced a singular secondary mass diagonal; a tied secondary node carries no "
            "facet area. Check the secondary tag selects whole boundary facets, not isolated nodes."
        )
    # Boundary-modified multiplier space: the multipliers of rim nodes are redistributed onto their
    # interior neighbours and the rim nodes get no row, so they stay kept DOFs. Without this the rim
    # multipliers enforce an averaged continuity where their support leaves the interface, dragging
    # outer-boundary flux into interior interface equations (measured: the tangential modes at 1.07e-02
    # and 8.4e-03 while the constant and normal ones were at round-off).
    _is_rim, _C = _rim_redistribution(s_facets, s_at, len(s_nodes), edges=True, rim_nodes=rim_nodes)
    return _apply_rim_modification(diag, cross, s_nodes, m_nodes, _is_rim, _C)


def main_trace_weights(
    query: np.ndarray,
    m_facets: np.ndarray,
    loc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Weights that evaluate a **main-side** field at arbitrary points of the interface.

    A tie eliminates secondary DOFs, so its weights are only ever needed *at secondary nodes*. Contact needs
    the same trace at **quadrature points**: the signed gap ``g = g0 + n.(u_s - u_m . Phi)`` compares
    the two sides wherever the surface integral samples them, not just where the secondary mesh happens to
    put a node. This is that generalisation, batched.

    ``query`` is ``(n_q, dim-1)`` in the interface frame of :func:`_interface_frame`; ``m_facets`` is
    ``(n_f, k)`` main facet node ids; ``loc`` is every node projected into that frame. Returns
    ``(ids, w)``, both ``(n_q, k)``: the main nodes each query point reads and their shape values.
    ``sum(w, axis=1) == 1``, so a constant main field is reproduced exactly.

    Host/NumPy by design -- locating a point in a facet is a discrete search, the same eager-setup
    exception the rest of the tie machinery takes. The *result* is a plain gather, so a field read
    through it stays differentiable in the DOF values. It is **not** differentiable in the mesh
    coordinates: the weights are frozen at build time, so a shape derivative through a gap would need
    them re-derived in JAX.

    A query outside every facet is clamped to the nearest one, matching
    :func:`_periodic_facet_weights` -- at a rounding-width overhang that is the intended answer, and a
    genuine overhang is refused earlier by the coverage checks.
    """
    q = np.atleast_2d(np.asarray(query, dtype=float))
    m_facets = np.asarray(m_facets, dtype=int)
    k = int(m_facets.shape[1])
    if q.shape[0] == 0 or m_facets.shape[0] == 0:
        return np.zeros((0, k), dtype=int), np.zeros((0, k))

    if q.shape[1] == 1:  # 2-D interface: facets are edges, locate by interval containment
        t = q[:, 0]
        a, b = loc[m_facets[:, 0], 0], loc[m_facets[:, 1], 0]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        eps = 1.0e-9 * float(np.max(hi - lo)) if m_facets.shape[0] else 0.0
        inside = (t[:, None] >= lo[None, :] - eps) & (t[:, None] <= hi[None, :] + eps)
        # the containing edge, else the nearest one (overhang by a rounding width)
        dist = np.minimum(np.abs(t[:, None] - lo[None, :]), np.abs(t[:, None] - hi[None, :]))
        idx = np.where(inside.any(axis=1), np.argmax(inside, axis=1), np.argmin(dist, axis=1))
        span = b[idx] - a[idx]
        xi = np.clip(np.where(np.abs(span) < 1e-300, 0.0, (t - a[idx]) / np.where(span == 0, 1.0, span)), 0.0, 1.0)
        return m_facets[idx], _edge_shape(xi, k)

    # 3-D interface: facets are triangles, locate by barycentric containment
    v = loc[m_facets[:, :3]]  # (n_f, 3, 2)
    v0, v1 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
    det = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    det = np.where(np.abs(det) < 1e-300, 1e-300, det)
    d = q[:, None, :] - v[None, :, 0, :]  # (n_q, n_f, 2)
    l1 = (d[..., 0] * v1[None, :, 1] - d[..., 1] * v1[None, :, 0]) / det[None, :]
    l2 = (v0[None, :, 0] * d[..., 1] - v0[None, :, 1] * d[..., 0]) / det[None, :]
    l0 = 1.0 - l1 - l2
    viol = np.maximum(0.0, -l0) + np.maximum(0.0, -l1) + np.maximum(0.0, -l2)
    idx = np.argmin(viol, axis=1)  # containing triangle, else the least-violating one
    rows = np.arange(q.shape[0])
    bary = np.stack([l0[rows, idx], l1[rows, idx], l2[rows, idx]], axis=-1)
    bary = np.clip(bary, 0.0, 1.0)
    bary = bary / np.maximum(bary.sum(axis=1, keepdims=True), 1e-300)  # renormalise after clamping
    return m_facets[idx], _tri_shape(bary, k)


def interface_gap_data(
    secondary_qp: np.ndarray,
    m_facets: np.ndarray,
    points: np.ndarray,
    secondary_normals: np.ndarray,
    *,
    capture: float | None = None,
    exclude_nodes=None,
    main_normals=None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Everything a signed contact gap needs, precomputed on the host: ``(ids, w, g0)``.

    The gap between two surfaces is ``g = g0 - n . (u_s - u_m . Phi)``, split into a part fixed by the
    geometry and a part that moves with the solution:

    * ``g0 = n . (Phi(x_s) - x_s)`` -- the **initial** separation at each secondary quadrature point, i.e.
      how far it stands off the main surface along the normal. Positive = a gap, negative = initial
      penetration. Zero for two coincident (tied) faces.
    * ``(ids, w)`` -- the gather, so ``u_m . Phi`` at those points is a plain weighted sum of main DOFs
      and therefore differentiable in the solution.

    **Orientation -- the one thing to get right.** ``n`` is the **secondary face's outward normal**, which on
    a contacting pair points *toward* the main body. Secondary motion along ``n`` therefore *closes* the
    gap, which is where the minus sign on the displacement term comes from. Handed the opposite normal
    this returns ``-g``, and every downstream sign follows it: a penetrating body reads as open, and
    ``max(0, .)`` never activates, so free interpenetration is an exact root of the residual and
    Newton converges to it without complaint. The parameter is named ``secondary_normals`` rather than
    ``normals`` because there is nothing in the arrays themselves that distinguishes the two cases.

    The convention that follows is ``g > 0`` separated, ``g < 0`` interpenetrating, contact pressure
    ``p = max(0, -c*g) >= 0``, and a traction term ``+p * inner(n, phi)`` -- the sign that adds a
    *positive*-definite ``+c (n.du)(n.phi)`` to the tangent, since ``dg/du_s = -n``.

    The pairing is :func:`~.contact_search.project_points`: each query point is matched with the facet
    **nearest to it in space**. It used to be matched in a coordinate obtained by flattening the whole
    main face onto one fitted tangent plane, which is exact for a flat interface and wrong in
    proportion to curvature -- on two concentric arcs of true separation 0.3 it reported 0.43, and
    since it over-reports separation the resulting free interpenetration is silent. The ``frame`` /
    ``origin`` arguments that supplied that plane are gone with it: there is no single frame in a local
    projection, and accepting them while ignoring them would be worse than removing them. A flat
    interface is unaffected -- the trace agrees to 1.4e-15 and ``g0`` bit-exactly.

    ``capture`` and ``exclude_nodes`` pass straight to :func:`~.contact_search.project_points`:
    a finite ``capture`` makes a far-away query **inactive** (slot kept, ``w = 0``, ``g0 = OPEN_GAP``)
    instead of clamping it to the nearest facet however distant, and ``exclude_nodes`` keeps a facet
    from pairing with its own neighbours. Both are what a re-running search needs and neither changes
    the build-time defaults, which stay unbounded and unfiltered.

    Host/NumPy: locating each point on the main face is a discrete search. So the gap is differentiable
    in the DOF values but **not** in the mesh coordinates -- shape-optimising through a contact gap
    would need the projection re-derived in JAX. Called once at build time the pairing is **frozen**,
    which assumes **small sliding**; ``fem.solve(contact=...)`` calls it again per round from the
    deformed configuration, which is what lifts that assumption.
    """
    from .contact_search import project_points  # deferred: contact_search imports this module's shapes

    q = np.asarray(secondary_qp, dtype=float)
    lead = q.shape[:-1]
    ids, w, g0, _active = project_points(
        q.reshape(-1, q.shape[-1]),
        m_facets,
        points,
        np.asarray(secondary_normals, dtype=float).reshape(-1, q.shape[-1]),
        capture=capture,
        exclude_nodes=exclude_nodes,
        main_normals=main_normals,
    )
    return ids.reshape(*lead, -1), w.reshape(*lead, -1), g0.reshape(*lead)


def _periodic_facet_weights(
    t_query: np.ndarray,
    facet_node_ids: np.ndarray,
    loc: np.ndarray,
) -> List[Tuple[int, float]] | None:
    """Interpolation weights for a secondary at in-interface coord ``t_query`` on the
    main boundary facets (node-to-segment / mortar-lite identification).

    ``facet_node_ids`` is ``(n_facets, k)`` of global node ids; ``loc`` is the ``(n_nodes, dim-1)``
    projection of every node onto the interface tangent frame (:func:`_interface_frame`), so this
    routine never sees the across-interface coordinate. **2D** (``loc`` 1-D): facets are edges --
    columns 0,1 are the vertices, optional column 2 the midside node (``k == 3`` ⇒ P2). **3D**
    (``loc`` 2-D): facets are triangles -- columns 0,1,2 the vertices, optional columns 3,4,5 the
    edge midpoints (``k == 6`` ⇒ P2). Returns ``[(node_id, weight), ...]`` whose weights sum to 1
    (partition of unity ⇒ constants reproduced; linear/quadratic-on-the-facet reproduced exactly).
    """
    tq = np.atleast_1d(np.asarray(t_query, dtype=float))
    facet_node_ids = np.asarray(facet_node_ids, dtype=int)
    if facet_node_ids.ndim != 2 or facet_node_ids.shape[0] == 0:
        return None
    k = facet_node_ids.shape[1]
    # Only P1 and P2 facets have shape functions here. The branches below used to read `k < 3` /
    # `k < 6` and fall through to the P2 formulas for ANYTHING larger, so a P3 edge was interpolated
    # as if its node at 1/3 were the midpoint and its node at 2/3 did not exist. Weights still summed
    # to 1, so a constant transferred and nothing complained -- but a LINEAR field came out wrong by
    # 0.25-0.33 on a field of range 2. Refuse instead.
    _allowed = (2, 3) if tq.shape[0] == 1 else (3, 4, 6)  # edges | triangle P1, QUAD Q1, triangle P2
    if k not in _allowed:
        raise NotImplementedError(
            f"A non-matching periodic/tied interface supports {'P1/P2 edges' if tq.shape[0] == 1 else 'P1/P2 triangles and Q1 quadrilaterals'}; "
            f"this one has {k}-node facets. Use a conforming mesh for the tie, or drop the element order -- "
            "interpolating it with the formulas below would silently misplace the extra nodes."
        )

    if tq.shape[0] == 1:  # 2D: locate the main edge spanning the secondary's in-interface coord
        t = float(tq[0])
        a_ids, b_ids = facet_node_ids[:, 0], facet_node_ids[:, 1]
        ta, tb = loc[a_ids, 0], loc[b_ids, 0]
        lo, hi = np.minimum(ta, tb), np.maximum(ta, tb)
        span = hi - lo
        eps = 1.0e-9 * (float(np.max(span)) if span.size else 1.0)
        inside = (t >= lo - eps) & (t <= hi + eps)
        if inside.any():
            idx = int(np.argmax(inside))
        else:  # outside every edge (rounding at a face end) -> nearest edge
            idx = int(np.argmin(np.minimum(np.abs(t - lo), np.abs(t - hi))))
        a, b = int(a_ids[idx]), int(b_ids[idx])
        L = float(tb[idx] - ta[idx])
        xi = 0.0 if abs(L) < eps else (t - float(ta[idx])) / L  # local coord, a:0 -> b:1
        xi = min(1.0, max(0.0, xi))
        if k < 3:  # P1 edge: linear
            return [(a, 1.0 - xi), (b, xi)]
        m = int(facet_node_ids[idx, 2])  # P2 edge (a, b, mid): quadratic Lagrange at xi = 0, 1, 0.5
        return [(a, 2.0 * (xi - 0.5) * (xi - 1.0)), (b, 2.0 * xi * (xi - 0.5)), (m, -4.0 * xi * (xi - 1.0))]

    if tq.shape[0] == 2 and k == 4:  # 3D: a QUADRILATERAL facet (a hexahedron's face)
        # A triangle's map is affine, so its inverse is the closed-form barycentric solve below. A
        # quadrilateral's is BILINEAR and has no closed-form inverse, so the reference coordinates come
        # from Newton (:func:`fem_lagrange._invert_tensor_map`, the same inverse the quad solution
        # transfer uses). Reaching the branch below instead would interpolate the facet from three of
        # its four nodes -- silently, and wrong by O(1) on anything but a linear field.
        from .fem_lagrange import _invert_tensor_map

        V = loc[facet_node_ids]  # (F, 4, 2) facet corners in the interface frame, VTK cyclic order
        perm = [0, 1, 3, 2]  # VTK walks the perimeter; basix orders lexicographically
        xi, N = _invert_tensor_map(V[:, perm], np.broadcast_to(tq[None, :], (V.shape[0], 2)), "quadrilateral")
        # the containing facet (0 <= xi <= 1 on both axes); else the least-violating one, mirroring
        # the barycentric branch's handling of a shared edge or rounding at a face end
        viol = (np.maximum(0.0, -xi) + np.maximum(0.0, xi - 1.0)).sum(axis=1)
        idx = int(np.argmin(viol))
        ids = facet_node_ids[idx][perm]
        return [(int(i), float(wt)) for i, wt in zip(ids, N[idx])]

    if tq.shape[0] == 2:  # 3D: locate the main triangle containing the secondary, barycentric weights
        pa = loc[facet_node_ids[:, 0]]
        pb = loc[facet_node_ids[:, 1]]
        pc = loc[facet_node_ids[:, 2]]
        v0, v1, v2 = pb - pa, pc - pa, tq[None, :] - pa
        d00 = (v0 * v0).sum(1)
        d01 = (v0 * v1).sum(1)
        d11 = (v1 * v1).sum(1)
        d20 = (v2 * v0).sum(1)
        d21 = (v2 * v1).sum(1)
        denom = d00 * d11 - d01 * d01
        denom = np.where(np.abs(denom) < 1e-300, 1e-300, denom)
        l1 = (d11 * d20 - d01 * d21) / denom  # vertex b
        l2 = (d00 * d21 - d01 * d20) / denom  # vertex c
        l0 = 1.0 - l1 - l2  # vertex a
        # the containing triangle (all barycentrics >= 0); else the least-violating one (shared edge / rounding)
        viol = np.maximum(0.0, -l0) + np.maximum(0.0, -l1) + np.maximum(0.0, -l2)
        idx = int(np.argmin(viol))
        a, b, c = (int(facet_node_ids[idx, j]) for j in range(3))
        L0, L1, L2 = float(l0[idx]), float(l1[idx]), float(l2[idx])
        if k < 6:  # P1 triangle: barycentric
            return [(a, L0), (b, L1), (c, L2)]
        # P2 triangle (a, b, c, mab, mbc, mca): quadratic shape functions in barycentric coords
        mab, mbc, mca = (int(facet_node_ids[idx, j]) for j in range(3, 6))
        return [
            (a, L0 * (2.0 * L0 - 1.0)),
            (b, L1 * (2.0 * L1 - 1.0)),
            (c, L2 * (2.0 * L2 - 1.0)),
            (mab, 4.0 * L0 * L1),
            (mbc, 4.0 * L1 * L2),
            (mca, 4.0 * L2 * L0),
        ]
    return None


def _nearest_in_interface(s_loc, m_loc):
    """``(index, distance)`` of the nearest ``m_loc`` row for every ``s_loc`` row (in-interface coordinates).

    A k-d tree; with no main nodes the indices are 0 and the distances 0, as the caller expects. Equal
    distances are broken by the LOWEST main index, as the dense ``argmin`` this replaces did."""
    n_s = len(s_loc)
    if not len(m_loc) or not n_s:
        return np.zeros(n_s, dtype=int), np.zeros(n_s)
    if np.shape(s_loc)[1] == 0:  # a point interface (1-D): every node is at the origin of its frame
        return np.zeros(n_s, dtype=int), np.zeros(n_s)
    from scipy.spatial import cKDTree

    s_loc, m_loc = np.asarray(s_loc, dtype=float), np.asarray(m_loc, dtype=float)
    tree = cKDTree(m_loc)
    d0, _ = tree.query(s_loc, k=1)
    # Every main node within a hair of the nearest distance is a candidate; the dense formula then decides
    # among them, so the pick -- and its lowest-index tie break -- is exactly the dense argmin's.
    cands = tree.query_ball_point(s_loc, r=d0 * (1.0 + 1e-9) + 1e-300)
    idx = np.empty(n_s, dtype=int)
    dist = np.empty(n_s)
    for i, c in enumerate(cands):
        c = np.sort(np.asarray(c, dtype=int))
        d2 = np.sum((s_loc[i] - m_loc[c]) ** 2, axis=-1)
        j = int(np.argmin(d2))
        idx[i], dist[i] = c[j], np.sqrt(d2[j])
    return idx, dist


def _refuse_uncovered_secondary(m_facets, loc, s_loc, main_tag, secondary_tag):
    """Refuse a non-matching tie whose secondary face reaches well past the main face.

    Collocation clamps a secondary node outside the main face onto the nearest main facet, which is right for a
    face tagged from geometry that drops its corners (the two faces then differ by about one facet at each
    end). Where the faces differ by more than the longest main facet, they are not translations of each other
    -- the left and right faces of an L-shaped plan, which does not fill its bounding box -- and clamping would
    tie nodes that have no partner onto the end of the main face, silently."""
    m_facets = np.asarray(m_facets, dtype=int)
    m_facets = m_facets[:, : 2 if loc.shape[1] == 1 else 3]
    corners = loc[m_facets]  # (n_facets, vertices, dim-1)
    h = float((corners.max(axis=1) - corners.min(axis=1)).max())
    flat = corners.reshape(-1, loc.shape[1])
    lo, hi = flat.min(axis=0) - h * (1.0 + 1.0e-9), flat.max(axis=0) + h * (1.0 + 1.0e-9)
    away = np.any((s_loc < lo) | (s_loc > hi), axis=1)
    if away.any():
        raise ValueError(
            f"periodic tie ({main_tag!r}, {secondary_tag!r}): the faces do not cover the same extent. "
            f"{int(away.sum())} of {len(s_loc)} nodes of {secondary_tag!r} lie more than one facet ({h:.3g}) beyond "
            f"{main_tag!r}, so they have no partner to tie to. The faces of a periodic pair must be translations "
            "of each other: a plan that does not fill its bounding box (an L-shape) has none. Tie only the parts "
            "that match (a tag for each, e.g. with domain.tag(name, where=...)), or use a plan that fills its box."
        )


def build_periodic_prolongation(
    points: np.ndarray,
    pairs: Sequence[Tuple[str, str]],
    tag_indices: Dict[str, np.ndarray],
    *,
    vec: int = 1,
    tol: float | None = None,
    facets: Dict[str, np.ndarray] | None = None,
    phases: Sequence[complex] | None = None,
    exclude_dofs: Any = None,
) -> Dict[str, object]:
    """Build the node-level periodic prolongation matrix ``P``.

    Identifies each secondary-face node with the main face. When the two faces have
    the **same node layout** (structured / conforming) this is an exact 0/1
    node-to-node map. When they **don't** (unstructured / non-matching), a secondary
    that has no main node within ``tol`` is tied to the main face by one of two
    couplings, and the returned ``coupling`` key says which was used:

    * ``"mortar"`` — both faces carry facet connectivity and the main face covers
      the secondary face, so the integrated dual-mortar constraint applies:
      :func:`_mortar_rows_2d` in 2-D (edge facets, interval clipping) or
      :func:`_mortar_rows_3d` in 3-D (triangle facets, polygon clipping).
      Variationally consistent, momentum-balanced, and it passes the constant-stress
      patch test. Faces tagged by a ``domain.tag`` predicate include their corners and
      qualify; a face tagged from geometry that drops its corners does not — see
      :func:`_faces_span_the_same_extent` / :func:`_main_covers_secondary_3d`.
    * ``"collocated"`` — otherwise (native 1-D chains, a tag that selects nodes but
      no whole facet, or two faces that do not cover each other) the secondary is tied to
      the main *facet* it lands on by **node-to-segment interpolation** (linear for
      P1, quadratic for P2). Consistent (partition of unity) and exact for fields the
      main facet can represent, but collocated rather than integrated. See
      :func:`_periodic_facet_weights`.

    Both couplings pass the **linear patch test**: this is a main-secondary elimination,
    which reproduces a linear solution exactly whenever ``P`` does, and node-to-segment
    interpolation is linearly complete. What separates them is that mortar imposes the
    integral (L2) constraint, so it is more accurate for fields the main space cannot
    represent — measured at 4-40% lower RMS error on a non-matching 3-D interface.

    Args:
        points: ``(n_nodes, dim)`` array of FEM node coordinates (the assembly mesh).
        pairs: Ordered ``(main_tag, secondary_tag)`` boundary pairings, e.g. ``[("left", "right"),
            ("bottom", "top")]``.
        tag_indices: Mapping from boundary tag name to the global node ids on that tag.
        vec: Number of scalar components per node. ``vec > 1`` returns the node-major expansion
            ``kron(P_node, I_vec)``.
        tol: Coordinate-matching tolerance for the in-interface coordinates. When ``None`` it is derived
            from the bounding-box diagonal.
        facets: Optional ``{main_tag: (n_facets, k) node-id array}`` of the main boundary facets,
            required only for the non-matching (interpolatory) path.

    Returns:
        dict with keys: ``P``               : ``(n_full, n_red)`` dense jnp prolongation matrix.
            ``P_node``          : node-level prolongation (``vec == 1`` form). ``kept_nodes``      :
            sorted global ids of the retained (main/free) nodes. ``secondary_to_main`` : resolved
            secondary-node -> main-node mapping (exact ties). ``n_full``          : full node count.
            ``n_red``           : reduced node count. ``vec``             : component count used.
    """
    pts = np.asarray(points, dtype=np.float64)
    n_nodes = pts.shape[0]
    facets = facets or {}
    if phases is None:
        phases = [1.0] * len(pairs)
    # Bloch/quasi-periodic: a non-unit phase makes P complex; a plain periodic cell keeps P real 0/1
    # so the fast (selection) reduction path is untouched.
    is_bloch = any(abs(complex(p) - 1.0) > 1e-12 for p in phases)

    if tol is None:
        span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        tol = max(span, 1.0) * 1.0e-6

    # secondary -> main node (exact tie, weight = Bloch phase); secondary -> [(main node, weight)] (interp).
    secondary_to_main: Dict[int, int] = {}
    secondary_phase: Dict[int, complex] = {}
    secondary_interp: Dict[int, List[Tuple[int, float]]] = {}
    # How each secondary was tied -> reported in ``coupling``. `n_exact` counts the node-to-node branch,
    # which USED to go uncounted: an interface where most secondaries happen to coincide with a main node
    # then reported "mortar" while most of its rows were plain collocation. That is not cosmetic --
    # mixing weight-1 collocation rows into a dual-mortar operator destroys the biorthogonality the
    # method's consistency rests on, and the report is how a caller would ever find out.
    n_exact = n_mortar = n_collocated = 0

    for (main_tag, secondary_tag), ph in zip(pairs, phases):
        if main_tag not in tag_indices or secondary_tag not in tag_indices:
            raise KeyError(
                f"Periodic pair ({main_tag!r}, {secondary_tag!r}) refers to a tag "
                f"that is not present in the mesh. Known tags: {sorted(tag_indices)}."
            )

        m_ids = np.asarray(tag_indices[main_tag], dtype=int).reshape(-1)
        s_ids = np.asarray(tag_indices[secondary_tag], dtype=int).reshape(-1)
        if s_ids.size == 0:  # nothing to eliminate on this pair
            continue

        # THE SECONDARY MUST BE THE FINER SIDE. Its DOFs are eliminated in favour of an interpolation from
        # the main, so eliminating the fine side onto a coarse one is right, and the reverse discards
        # exactly the resolution the fine mesh was built for. Measured on a coating/substrate tie with
        # 81 nodes against 10: correct order gave the exact interface value, reversed was off by 10.62%
        # -- with no error, which is why this reorders rather than trusting the caller to know.
        # Only when the side that would BECOME the main carries facet connectivity: the main is
        # what a non-matching secondary interpolates from, so swapping without it just moves the
        # problem (and a caller that supplied one side's facets meant that side to be the main).
        _can_swap = (facets or {}).get(secondary_tag) is not None
        if _can_swap and s_ids.size < 0.9 * m_ids.size:
            if abs(complex(ph) - 1.0) > 1e-12:
                # A Bloch tie carries a phase e^{ik.L} that is direction-dependent: swapping the two
                # sides requires conjugating it. Rather than do that silently, say so and leave it.
                _log.warning(
                    f"periodic tie ({secondary_tag!r} -> {main_tag!r}): the eliminated (secondary) side has "
                    f"{s_ids.size} nodes against the main's {m_ids.size}, which discards the finer "
                    "side's interface resolution. This is a BLOCH tie, whose phase is direction-"
                    "dependent, so it was NOT reordered automatically -- swap the operands and "
                    "conjugate the phase to fix it."
                )
            else:
                _log.warning(
                    f"periodic tie ({secondary_tag!r} -> {main_tag!r}): the eliminated (secondary) side has "
                    f"{s_ids.size} nodes against the main's {m_ids.size}. The secondary must be the finer "
                    f"side, so the two were swapped -- write u({main_tag}) - u({secondary_tag}) to make "
                    "that explicit."
                )
                main_tag, secondary_tag = secondary_tag, main_tag
                m_ids, s_ids = s_ids, m_ids
        m_pts = pts[m_ids]
        s_pts = pts[s_ids]

        # Project every node onto the interface's own tangent plane. That removes the across-interface
        # coordinate whether the two faces are separated by a lattice vector (periodic) or coincident
        # (tied) -- the axis-dropping this replaces could only express the former. See _interface_frame.
        frame, origin = _interface_frame(m_pts, s_pts)
        loc = (pts - origin) @ frame.T  # (n_nodes, dim-1) in-interface coordinates

        # A CURVED 2-D interface is parametrised by ARC LENGTH along its own chain instead. Projecting
        # onto one fitted tangent plane is a coordinate only while the interface is flat: a corner
        # folds its two arms onto the same interval, so every secondary edge finds main edges on the
        # far arm and each is covered twice -- measured 2.00x on a beam standing in a channel, which is
        # why that interface had to be hand-decomposed into three flat ties. Arc length is monotone
        # along the interface by construction and cannot fold.
        #
        # Flat interfaces keep the projected coordinate BIT-FOR-BIT: the switch is gated on the main
        # facets' own normals disagreeing, so every existing conforming and periodic tie is untouched.
        _mfc0 = facets.get(main_tag)
        if loc.shape[1] == 1 and _mfc0 is not None and len(np.asarray(_mfc0)) > 1:
            _e = np.asarray(pts)[np.asarray(_mfc0, dtype=int)[:, 1]] - np.asarray(pts)[np.asarray(_mfc0, dtype=int)[:, 0]]
            _n = _e[:, ::-1] * np.array([1.0, -1.0])  # the 2-D normal of each edge
            _n = _n / np.maximum(np.linalg.norm(_n, axis=1, keepdims=True), 1e-300)
            _spread = float(np.abs(np.abs(_n @ _n.mean(axis=0)) / max(np.linalg.norm(_n.mean(axis=0)), 1e-300) - 1.0).max())
            if _spread > 1.0e-3:  # ~2.6 degrees of normal variation: not one tangent plane
                from .contact_search import arclength_of

                _s_all, _tot, _closed = arclength_of(np.asarray(pts), _mfc0, np.asarray(pts))
                if _closed:
                    raise NotImplementedError(
                        f"tie ({main_tag!r}, {secondary_tag!r}): the interface is a CLOSED loop (an "
                        "annular air gap, say). Its arc-length coordinate is periodic, and the "
                        "segmentation below clips in an open interval, so a facet straddling the seam "
                        "would be miscounted. Split the loop into two or more arcs and tie each -- "
                        "each arc may be curved, which is what this parametrisation buys."
                    )
                loc = _s_all[:, None]
        m_loc, s_loc = loc[m_ids], loc[s_ids]

        # Nearest in-interface main node for every secondary node -- by a k-d tree: the dense (n_s, n_m)
        # distance table grew with the SQUARE of the face (a 128^2-node face: 268M entries, 2 GB).
        nn, dist = _nearest_in_interface(s_loc, m_loc)
        # A conforming interface needs nothing else: every secondary has its main node, the tie is a 0/1
        # map, and the integrated mortar rows below would be computed only to be discarded (see `_mode`).
        # They cost 14 of a 34 s build on a 32^3 periodic box -- pure-Python polygon clipping per face.
        _all_match = bool(m_ids.size) and len(s_ids) > 0 and bool(np.all(dist <= tol))

        # Rim nodes carry no multiplier under the boundary-modified space, so they get no row and stay
        # KEPT. Computed once, here, and handed to the row builder so the two cannot drift.
        s_fc, m_fc = facets.get(secondary_tag), facets.get(main_tag)
        _rim: set = set()
        if s_fc is not None and loc.shape[1] in (1, 2):
            _rim = {int(n) for n in _facet_rim_nodes(s_fc, edges=(loc.shape[1] == 1))}
            # A topological rim is only a REAL one where the interface actually ends. On a periodic cell
            # it does not: a face's rim runs into the perpendicular periodic faces, and those nodes are
            # tied by the other pairs -- leaving them untied splits the cube corners into two groups
            # instead of identifying all eight. So drop any node another pair also owns.
            _elsewhere: set = set()
            for _pair in pairs:
                _mt, _st = str(_pair[0]), str(_pair[1])
                if (_mt, _st) == (main_tag, secondary_tag):
                    continue
                for _t in (_mt, _st):
                    _elsewhere.update(int(v) for v in np.asarray(tag_indices.get(_t, ())).reshape(-1))
            _rim -= _elsewhere

        # A non-matching secondary is tied by a MORTAR coupling when the interface is 2-D (edge facets) and
        # both faces carry facet connectivity -- an integrated constraint that passes the patch test.
        # Without secondary facets (native 1-D chains, a tag that selects nodes but no whole facet) there is
        # nothing to integrate over, so those nodes keep the collocated node-to-segment weights. Which
        # one each tie used is reported back in ``coupling`` rather than left to guesswork.
        mortar: Dict[int, List[Tuple[int, float]]] = {}
        if s_fc is not None and m_fc is not None and loc.shape[1] in (1, 2) and not _all_match:
            span = float(np.ptp(loc)) if loc.size else 1.0
            if loc.shape[1] == 1:  # 2-D interface: edge facets, clipping is an interval intersection
                if _faces_span_the_same_extent(s_fc, m_fc, loc, span=span):
                    mortar = _mortar_rows_2d(s_fc, m_fc, loc, span=span, rim_nodes=_rim)
            # 3-D: triangle facets, polygon clipping. P2 triangles have no dual basis of this form
            # (their vertex functions integrate to zero) -- see _tri_dual_available.
            elif _tri_dual_available(int(np.shape(s_fc)[1])):
                # Is the interface CURVED? Compare the main facets' own normals. A planar interface
                # keeps the global-frame path bit-for-bit; only a curved one takes the local frames.
                _mv3 = np.asarray(pts)[np.asarray(m_fc, dtype=int)[:, :3]]
                _n3 = np.cross(_mv3[:, 1] - _mv3[:, 0], _mv3[:, 2] - _mv3[:, 0])
                _n3 = _n3 / np.maximum(np.linalg.norm(_n3, axis=1, keepdims=True), 1e-300)
                _mu = _n3.mean(axis=0)
                _mu = _mu / max(float(np.linalg.norm(_mu)), 1e-300)
                _curved3 = bool((1.0 - np.abs(_n3 @ _mu)).max() > 1.0e-3)
                # The local path needs the two faces to be COINCIDENT, which a tie is and a PERIODIC
                # pair is not: periodic faces sit a lattice vector apart, and removing that offset is
                # exactly what `_interface_frame` is for. `_covers_local_3d` measures in space, so it
                # says no for a translated pair -- and the `and` here makes that a fall-through to the
                # global path rather than no mortar at all. Without the fall-through a triply-periodic
                # P2 cube lost its coupling entirely.
                if _curved3 and _covers_local_3d(s_fc, m_fc, np.asarray(pts)):
                    mortar = _mortar_rows_3d(s_fc, m_fc, loc, span=span, rim_nodes=_rim, pts3=np.asarray(pts))
                elif _main_covers_secondary_3d(s_fc, m_fc, loc):
                    mortar = _mortar_rows_3d(s_fc, m_fc, loc, span=span, rim_nodes=_rim)
            elif int(np.shape(s_fc)[1]) == 6:
                # A P2 TRIANGLE has no dual basis of this form and never will -- Lamichhane, thesis
                # 2006, Lemma 3.4 -- so this interface silently becomes collocated, which ties but does
                # NOT pass the patch test. Say so: the alternative is discovering it from a wrong answer.
                _log.warning(
                    f"tie ({main_tag!r}, {secondary_tag!r}): order-2 triangular facets have no "
                    "biorthogonal dual basis in 3-D (Lamichhane 2006, Lemma 3.4 -- the P2 vertex "
                    "functions integrate to zero), so this interface uses the COLLOCATED coupling, "
                    "which does not pass the constant-stress patch test. Use order-1 tetrahedra for a "
                    "variationally consistent 3-D tie."
                )

        # ONE formula for the whole interface, decided HERE and applied to every secondary below.
        # Choosing per node is what broke the patch test: a weight-1 collocation row sitting inside a
        # dual-mortar operator destroys the biorthogonality the method's consistency rests on. On a
        # stacked-block interface the two bodies share their outer edges, so most secondaries coincide
        # with a main node and took the shortcut -- measured 8 of 12 -- while the rest were integrated.
        #
        # The exact node-to-node path is NOT an optimisation and must not be dropped: it is the only
        # tie mechanism for a 1-D interface (the frame has zero columns, so there is nothing to
        # integrate over), for Morley's value block (delegated with no facets at all), for quad/hex
        # facets, and for 3-D P2 tets -- the last two have no dual basis of this form at all.
        _exact_ok = _all_match
        # Mortar only if every NON-RIM secondary has a row; a tag selecting nodes but not whole facets
        # leaves some without one, and filling those from collocation is the mixing this removes.
        _mortar_ok = bool(mortar) and all(int(sid) in mortar for sid in s_ids if int(sid) not in _rim)
        _mode = "conforming" if _exact_ok else ("mortar" if _mortar_ok else "collocated")

        if _mode == "collocated" and m_fc is not None:
            _refuse_uncovered_secondary(m_fc, loc, s_loc, main_tag, secondary_tag)

        for k, sid in enumerate(s_ids):
            if _mode == "mortar" and int(sid) in _rim:
                # An explicit branch, never an omission: a rim node that fell through would land in
                # collocation and reintroduce exactly the traction spreading the modification removes.
                continue
            if _mode == "conforming":
                secondary_to_main[int(sid)] = int(m_ids[nn[k]])
                secondary_phase[int(sid)] = complex(ph)
                n_exact += 1
                continue
            # non-matching: the interface's own coupling, applied to every node of it
            # (either way the weights are scaled by the Bloch phase)
            w = mortar.get(int(sid)) if _mode == "mortar" else None
            if w is not None:
                n_mortar += 1
            else:
                w = _periodic_facet_weights(s_loc[k], facets.get(main_tag), loc) if facets else None
                n_collocated += w is not None
            if w is None:
                raise ValueError(
                    f"Periodic matching for ({main_tag!r}, {secondary_tag!r}) failed at secondary node {int(sid)}: "
                    f"nearest main node is {float(dist[k]):.3e} away (tol {tol:.3e}) and no main facet "
                    "connectivity was supplied for interpolation. Pass `facets=` (unstructured) or use a "
                    "conforming mesh."
                )
            secondary_interp[int(sid)] = [(int(m), complex(ph) * wt) for (m, wt) in w]

    return prolongation_from_ties(
        n_nodes,
        secondary_to_main,
        secondary_interp,
        vec=vec,
        secondary_phase=secondary_phase,
        is_bloch=is_bloch,
        exclude_dofs=exclude_dofs,
        coupling=(
            "conforming"
            if not (n_mortar or n_collocated)
            else "mortar"
            if not n_collocated
            else "collocated"
            if not n_mortar
            else "mixed"
        ),
        tie_counts=(n_exact, n_mortar, n_collocated),
    )


def _prolongation_dof_level(n_nodes, vec, secondary_set, raw, exclude, *, is_bloch, coupling, tie_counts=None):
    """Per-DOF elimination, for when some prescribed DOFs must be kept out of a node-level tie.

    Returns the **DOF-level shape** (``vec = 1``, ``kept_nodes`` holding DOF indices) that
    :func:`build_slip_prolongation` already emits, so every downstream consumer works unchanged; a
    node/DOF hybrid would break ``restrict_state``, which gathers via ``kept_nodes * vec + arange(vec)``.
    The transitive resolution is redone per component, because a chain may be excluded at one component
    and live at another.
    """
    import jax.experimental.sparse as jsparse

    sec_dofs = {(s, c) for s in secondary_set for c in range(vec) if (s * vec + c) not in exclude}
    resolved: Dict[Any, Dict[Any, float]] = {}

    def _expand_dof(node: int, c: int, stack: frozenset) -> Dict[Any, float]:
        if (node, c) not in sec_dofs:
            return {(node, c): 1.0}
        if (node, c) in resolved:
            return resolved[(node, c)]
        if (node, c) in stack:
            raise ValueError(f"Periodic identification is cyclic at node {node} (component {c}).")
        down = stack | {(node, c)}
        out: Dict[Any, float] = {}
        for n2, w in raw[node]:
            for kd, wk in _expand_dof(n2, c, down).items():
                out[kd] = out.get(kd, 0.0) + w * wk
        resolved[(node, c)] = out
        return out

    kept_dofs = [i * vec + c for i in range(n_nodes) for c in range(vec) if (i, c) not in sec_dofs]
    red_index = {d: r for r, d in enumerate(kept_dofs)}
    rows: List[int] = []
    cols: List[int] = []
    data: List[complex] = []
    for i in range(n_nodes):
        for c in range(vec):
            dof = i * vec + c
            if (i, c) in sec_dofs:
                for (kn, kc), w in _expand_dof(i, c, frozenset()).items():
                    rows.append(dof)
                    cols.append(red_index[kn * vec + kc])
                    data.append(w if is_bloch else float(np.real(w)))
            else:
                rows.append(dof)
                cols.append(red_index[dof])
                data.append(1.0)

    n_full, n_red = int(n_nodes * vec), len(kept_dofs)
    P = jsparse.BCOO(
        (
            jnp.asarray(np.asarray(data, dtype=np.complex128 if is_bloch else np.float64)),
            jnp.asarray(np.stack([np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)], axis=1)),
        ),
        shape=(n_full, n_red),
    )
    return {
        "P": P,
        "P_node": P,
        "kept_nodes": np.asarray(kept_dofs, dtype=np.int64),  # DOF level, hence vec == 1
        "secondary_to_main": {},
        "n_full": n_full,
        "n_red": n_red,
        "vec": 1,
        "is_selection": _is_selection(P),
        "is_bloch": bool(is_bloch),
        "coupling": coupling,
        "tie_counts": tuple(int(c) for c in (tie_counts or (0, 0, 0))),
    }


def _prescribed_dofs_kept_out(prescribed, raw, secondary_interp, secondary_set, vec):
    """The prescribed DOFs to keep out of the tie elimination; the rest are left to the tie.

    **Kept out** — a prescribed DOF on the eliminated side whose tie partner is prescribed as well: where
    a tied face meets a constrained boundary (the corner of a periodic channel with no-slip walls, the rim
    of a mortar interface). Each side holds its own data, the tie adds nothing there, and non-periodic
    data could not satisfy it anyway, so the DOF keeps a row of its own for its value.

    **Left to the tie** — a prescribed DOF whose *exact* (weight-1) partner is FREE: a single node pinned
    on a tied face, such as ``p(corner) - 0`` on a periodic corner. The tie says the node and its images
    are ONE unknown, so the value has to hold at all of them. Keeping it out instead tore the tie at that
    node, silently: the node held its value, its images did not, and the field was no longer periodic
    there (measured: a 0.037 jump between a pinned corner and its three images on a doubly periodic
    Poisson problem, u ~ 1). The DOF is eliminated like any other secondary, and
    :func:`reduced_dirichlet_pairs` imposes its value on the reduced DOF it resolves to.

    A lone prescribed DOF on a *weighted* tie (mortar / collocated / Bloch phase) is refused: its value
    would be a multipoint constraint ``sum_j w_j x_j = g`` on the main side, which has no unit row to
    impose it into, and tearing the tie would be wrong without saying so.
    """
    if not prescribed:
        return prescribed
    out = set(prescribed)
    for d in prescribed:
        s, c = divmod(int(d), vec)
        if s not in secondary_set:
            continue
        partners = raw[s]
        if any((int(m) * vec + c) in prescribed for m, _w in partners):
            continue  # both sides prescribed: keep this DOF's own row
        exact = s not in secondary_interp and len(partners) == 1
        w = complex(partners[0][1]) if exact else None
        if exact and abs(w - 1.0) <= 1e-12:
            out.discard(d)  # left to the tie: the value is carried to the DOF this one resolves to
            continue
        kind = "Bloch-phase" if exact else "non-matching (mortar/collocated)"
        raise NotImplementedError(
            f"jno.fem: a value is prescribed on DOF {int(d)} (node {s}), which a {kind} tie eliminates, and "
            "none of the nodes it is tied to is prescribed. The tie makes its value a weighted combination of "
            "those nodes, so the prescription would be a multipoint constraint -- there is no row to impose "
            "it into, and keeping the node out of the tie would break the tie there without saying so. "
            "Prescribe the value on a node the tie keeps (the `B` side of `u(A) - u(B)`) or off the tied face; "
            "for a gauge, `p.pin()` already picks such a node."
        )
    return out


def prolongation_from_ties(
    n_nodes: int,
    secondary_to_main: Dict[int, int],
    secondary_interp: Dict[int, List[Tuple[int, complex]]],
    *,
    vec: int = 1,
    secondary_phase: Dict[int, complex] | None = None,
    is_bloch: bool = False,
    coupling: str = "conforming",
    exclude_dofs: Any = None,
    tie_counts: Any = None,
) -> Dict[str, object]:
    """Turn ``constrained node -> weights on other nodes`` into the prolongation ``P``.

    The half of :func:`build_periodic_prolongation` that is about the *constraint*, with nothing in it
    about periodicity: transitively resolve every constrained node to free ones, then assemble the
    sparse ``P``. Split out because a periodic tie, a non-matching (mortar/collocated) interface and a
    **hanging node** are the same relation ``u_constrained = sum_i w_i u_free`` and differ only in where
    the weights come from -- so they share one elimination, one ``B(P)`` fusion and one solve path
    rather than growing a second constraint mechanism beside the first.

    ``secondary_to_main`` are exact one-to-one ties (weight 1, or the Bloch phase from
    ``secondary_phase``); ``secondary_interp`` are weighted ones. Returns the dict documented on
    :func:`build_periodic_prolongation`, with ``coupling`` passed through by the caller, which is the
    only part that knows how the weights were obtained.
    """
    secondary_phase = secondary_phase or {}
    secondary_set = set(secondary_to_main) | set(secondary_interp)

    # Each secondary is a linear combination of other nodes (exact: one main, weight 1; interpolated:
    # facet shape-function weights). Those nodes may themselves be secondarys — a corner is a secondary in
    # several directions, and an interpolation can land on a main edge whose endpoint is itself a
    # secondary — so resolve every secondary **transitively** to kept (main) nodes. This handles any number
    # of periodic directions (e.g. a doubly-periodic cell) with a single general mechanism.
    raw: Dict[int, List[Tuple[int, complex]]] = {
        sid: [(m, secondary_phase.get(sid, 1.0))] for sid, m in secondary_to_main.items()
    }
    raw.update({sid: list(ws) for sid, ws in secondary_interp.items()})
    resolved: Dict[int, Dict[int, float]] = {}

    def _expand(node: int, stack: frozenset) -> Dict[int, float]:
        if node not in secondary_set:
            return {node: 1.0}
        if node in resolved:
            return resolved[node]
        if node in stack:
            raise ValueError(f"Periodic identification is cyclic at node {node}; check the tie directions.")
        down = stack | {node}
        out: Dict[int, float] = {}
        for n2, w in raw[node]:
            for kept_node, wk in _expand(n2, down).items():
                out[kept_node] = out.get(kept_node, 0.0) + w * wk
        resolved[node] = out
        return out

    # A DOF whose value is ALREADY PRESCRIBED must not be eliminated: it needs a row of its own for the
    # Dirichlet condition to be imposed into after the reduction (an eliminated one would need the
    # multipoint constraint `sum w_j x_j = g`, which is not a unit row). Decided per DOF, not per node,
    # because Dirichlet can be per-component -- a roller prescribes one component of a tied node.
    #
    # Done BEFORE the transitive resolution, not by post-processing P: a chain s1 -> s2 -> k bakes
    # `w(s1,s2)*w(s2,k)` into s1's row, and promoting s2 afterwards cannot un-bake it.
    #
    # Not every prescribed secondary is kept out, though: one whose exact tie partner is FREE is left to
    # the tie, so its value holds at every periodic image (see `_prescribed_dofs_kept_out`).
    _excl = _prescribed_dofs_kept_out({int(d) for d in (exclude_dofs or ())}, raw, secondary_interp, secondary_set, vec)
    if _excl and any((d // vec) in secondary_set for d in _excl):
        return _prolongation_dof_level(
            n_nodes, vec, secondary_set, raw, _excl, is_bloch=is_bloch, coupling=coupling, tie_counts=tie_counts
        )

    kept_nodes: List[int] = [i for i in range(n_nodes) if i not in secondary_set]
    reduced_index = {node: r for r, node in enumerate(kept_nodes)}
    n_red = len(kept_nodes)

    # The prolongation is a SELECTION matrix (0/1, plus interpolation weights for non-matching faces)
    # -- it must be SPARSE, never dense: O(n_full) nonzeros vs O(n_full * n_red) dense (GBs at large
    # N). Collect (row, col, weight) entries node-by-node, then a BCOO; a vector field expands each
    # node entry to ``vec`` component entries (a Kronecker of the node map with I_vec).
    import jax.experimental.sparse as jsparse

    rows: List[int] = []
    cols: List[int] = []
    data: List[complex] = []
    for i in range(n_nodes):
        if i in secondary_set:
            for kept_node, weight in _expand(i, frozenset()).items():
                rows.append(i)
                cols.append(reduced_index[kept_node])
                data.append(weight if is_bloch else float(np.real(weight)))
        else:
            rows.append(i)
            cols.append(reduced_index[i])
            data.append(1.0)

    # Informational exact-chain map (single kept main per exact secondary); interpolated secondarys omitted.
    final_main = {sid: next(iter(_expand(sid, frozenset()))) for sid in secondary_to_main}

    rows_a = np.asarray(rows, dtype=np.int64)
    cols_a = np.asarray(cols, dtype=np.int64)
    data_a = np.asarray(data, dtype=np.complex128 if is_bloch else np.float64)
    if vec > 1:  # kron(P_node, I_vec): each node entry -> vec component entries
        comp = np.arange(vec, dtype=np.int64)
        rows_a = (rows_a[:, None] * vec + comp[None, :]).reshape(-1)
        cols_a = (cols_a[:, None] * vec + comp[None, :]).reshape(-1)
        data_a = np.repeat(data_a, vec)
    n_full, n_red_full = int(n_nodes * vec), int(n_red * vec)
    P = jsparse.BCOO((jnp.asarray(data_a), jnp.asarray(np.stack([rows_a, cols_a], axis=1))), shape=(n_full, n_red_full))

    return {
        "P": P,
        "P_node": P,  # sparse; equals the node-level map when vec == 1
        "kept_nodes": np.asarray(kept_nodes, dtype=np.int64),
        "secondary_to_main": final_main,
        "n_full": n_full,
        "n_red": n_red_full,
        "vec": int(vec),
        # whether P is a one-main-per-secondary selection (conforming) -> the sparse remap reduction is
        # exact; computed once here (eager, concrete P) so the reduce path never inspects P under trace.
        "is_selection": _is_selection(P),
        # Bloch/quasi-periodic: P is complex, so the reduction is Hermitian (P^H A P) and the reduced
        # complex system can't be split into independent real/imag legs.
        "is_bloch": bool(is_bloch),
        # How the constrained nodes were tied: "conforming" (exact node-to-node), "mortar" (integrated,
        # passes the patch test), "collocated" (node-to-segment; no secondary facets to integrate over),
        # "mixed", or "hanging". Reported rather than inferred, so a caller never has to guess.
        "coupling": coupling,
        # (exact node-to-node, mortar, collocated) secondary counts. `coupling` names how the
        # NON-MATCHING secondaries were tied and says nothing about how many were exact -- and an
        # interface that is mostly exact with a few mortar rows does not inherit the mortar method's
        # consistency, because mixing weight-1 rows into a dual-mortar operator breaks the
        # biorthogonality that consistency rests on. Reported so a caller can tell; see
        # `tests/test_fem_tie_dirichlet_conflict.py` for a measured case where it matters.
        "tie_counts": tuple(int(c) for c in (tie_counts or (0, 0, 0))),
    }


def build_slip_prolongation(n_full: int, node_dofs, coeffs, *, tol: float = 1e-12, prescribed=None) -> Dict[str, object]:
    """Master–slave prolongation ``P`` for homogeneous linear constraints ``C·u_node = 0`` at nodes.

    One row of ``C`` per condition; the canonical case is a slip / no-penetration wall, where the row
    is the surface normal and ``n·u = 0`` says the material does not cross the boundary. Unlike a
    Cartesian pin, such a row **couples** a node's components, so it cannot be applied by replacing a
    single DOF row — but it is still an exact linear relation, so it can be *eliminated*: solve the
    ``m`` conditions at a node for ``m`` of its components in terms of the remaining ``d - m``, and
    carry that as a prolongation ``u = P ũ``. The reduced system ``PᵀAP ũ = Pᵀb`` is then solved on the
    constraint manifold, so the condition holds **exactly** — no penalty parameter, no added unknowns,
    and the operator keeps whatever definiteness it had (a Lagrange multiplier would not).

    ``node_dofs`` is ``(K, d)``: the global DOF ids of each constrained node's ``d`` components.
    ``coeffs`` is ``(K, m, d)`` (or ``(K, d)`` for the common single-condition case): the rows of ``C``.

    Which components are eliminated is chosen by **partial pivoting** on ``|C|`` — the largest-magnitude
    entry pivots — so the eliminated block is the best-conditioned choice available (for a single row
    this makes ``|C_pivot| >= 1/sqrt(d)``, bounding the amplification by ``sqrt(d)``). A near-singular
    pivot block means the conditions at that node are numerically parallel, which is a modelling error
    rather than something to work around, and raises.

    Returns the same dict shape the periodic reduction consumes (``reduce_matrix_periodic`` /
    ``prolong_periodic`` / ``restrict_state_periodic``), at **DOF level** (``vec = 1``, ``kept_nodes``
    holding retained DOF ids), so the whole reduce/solve/prolong path is reused unchanged.

    ``prescribed`` maps DOF ids that an essential condition already fixes to their value (``None`` when it
    is not a concrete number, e.g. time-varying). Such a DOF is never chosen as a pivot: it keeps its own
    row, so the Dirichlet value can still be imposed into it after the reduction, and it enters the
    eliminated components' rows like any other retained DOF -- exact for any value. A condition that
    involves ONLY prescribed components (a slip wall meeting a face that already fixes the normal
    component, e.g. ``n = e_y`` where ``u_y = 0``) has nothing left to eliminate; it is dropped when the
    prescribed values satisfy it, and raises when they contradict it or cannot be checked.

    Scope: homogeneous conditions only (``C·u = 0``). A non-homogeneous ``C·u = g`` needs an affine
    offset ``u = P ũ + u_0``, which this prolongation cannot carry — the caller must reject it.
    """
    prescribed = {} if prescribed is None else {int(k): v for k, v in dict(prescribed).items()}
    node_dofs = np.asarray(node_dofs, dtype=np.int64)
    if node_dofs.ndim != 2:
        raise ValueError(f"build_slip_prolongation: node_dofs must be (K, d); got {node_dofs.shape}.")
    K, d = node_dofs.shape
    # `coeffs` may be a dense (K, d) / (K, m, d) array, or a RAGGED sequence of (m_a, d) blocks — a
    # node on the edge between two slip surfaces carries two conditions where its neighbours carry one.
    if isinstance(coeffs, (list, tuple)):
        blocks_in = [np.atleast_2d(np.asarray(c, dtype=np.float64)) for c in coeffs]
    else:
        arr = np.asarray(coeffs, dtype=np.float64)
        if arr.ndim == 2:  # (K, d) -> one condition per node
            arr = arr[:, None, :]
        if arr.ndim != 3 or arr.shape[0] != K:
            raise ValueError(
                f"build_slip_prolongation: coeffs must be (K, d), (K, m, d) or a length-K sequence of "
                f"(m_a, d) blocks; got {arr.shape} against node_dofs {node_dofs.shape}."
            )
        blocks_in = [arr[a] for a in range(K)]
    if len(blocks_in) != K:
        raise ValueError(f"build_slip_prolongation: {len(blocks_in)} coefficient blocks for {K} nodes.")
    for a, C in enumerate(blocks_in):
        if C.shape[1] != d:
            raise ValueError(f"build_slip_prolongation: condition block {a} has {C.shape[1]} components, expected {d}.")

    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    eliminated: List[int] = []
    per_node: List[Tuple[np.ndarray, np.ndarray]] = []  # (pivot local ids, reduced coefficient block)
    dropped: List[Tuple[int, np.ndarray]] = []  # (node index, condition row) satisfied by prescribed values

    for a in range(K):
        C = blocks_in[a].copy()  # (m, d)
        scale = np.linalg.norm(C, axis=1)
        if np.any(scale <= tol * max(float(scale.max(initial=0.0)), 1.0)):
            raise ValueError(
                f"build_slip_prolongation: a constraint row at node index {a} (DOFs {node_dofs[a].tolist()}) "
                "is numerically zero. A slip condition needs a non-degenerate direction — a zero row "
                "usually means the coefficient expression collapsed, or the node has no incident facet "
                "to take a normal from."
            )
        C = C / scale[:, None]
        m = C.shape[0]
        if m > d:
            raise ValueError(
                f"build_slip_prolongation: {m} conditions on a node with only {d} components "
                f"(DOFs {node_dofs[a].tolist()}) — the node is over-constrained."
            )
        # Gaussian elimination with partial pivoting on the columns: choose which components to eliminate.
        R = C.copy()
        pivots: List[int] = []
        free = list(range(d))
        fixed = {j for j in range(d) if int(node_dofs[a, j]) in prescribed}
        live: List[int] = []  # rows that eliminate a component; a dropped row eliminates none
        for i in range(m):
            mag_any = max(abs(R[i, j]) for j in free)
            if mag_any <= 1e-8:
                raise ValueError(
                    f"build_slip_prolongation: the conditions at the node with DOFs {node_dofs[a].tolist()} "
                    f"are numerically parallel (pivot {mag_any:.3e} after eliminating {pivots}). Two slip "
                    "surfaces meeting at a near-tangent angle cannot both be imposed exactly; tag the "
                    "shared edge into one region, or impose one of them weakly."
                )
            cand = [(abs(R[i, j]), j) for j in free if j not in fixed]
            mag, j = max(cand) if cand else (0.0, -1)
            if mag <= 1e-8:
                # Only prescribed components are left in this condition: it is a statement about values
                # already fixed, so it constrains nothing new -- provided those values satisfy it.
                vals = [prescribed[int(node_dofs[a, k])] for k in free if abs(R[i, k]) > 1e-8]
                if any(v is None for v in vals):
                    raise ValueError(
                        f"build_slip_prolongation: the slip condition at the node with DOFs "
                        f"{node_dofs[a].tolist()} involves only components an essential condition prescribes, "
                        "with a value that is not a concrete number, so it cannot be checked against them. "
                        "Prescribe that component as a constant, or keep the slip region off this face."
                    )
                res = sum(R[i, k] * complex(prescribed[int(node_dofs[a, k])]).real for k in free if abs(R[i, k]) > 1e-8)
                ref = max([1.0] + [abs(complex(v)) for v in vals])
                if abs(res) > 1e-10 * ref:
                    raise ValueError(
                        f"build_slip_prolongation: the slip condition at the node with DOFs "
                        f"{node_dofs[a].tolist()} contradicts the values an essential condition prescribes "
                        f"there (n·u = {res:.3e} != 0 from the prescribed components alone)."
                    )
                dropped.append((a, R[i].copy()))
                continue
            pivots.append(j)
            free.remove(j)
            live.append(i)
            R[i] = R[i] / R[i, j]
            for i2 in range(m):
                if i2 != i:
                    R[i2] = R[i2] - R[i2, j] * R[i]
        # After full reduction: u_pivot[i] = -sum_j R[i, j] * u_free[j]
        per_node.append((np.array(pivots, dtype=np.int64), R[live]))
        eliminated.extend(int(node_dofs[a, j]) for j in pivots)

    if len(set(eliminated)) != len(eliminated):
        raise ValueError(
            "build_slip_prolongation: the same DOF was selected for elimination twice — the caller must "
            "merge all conditions acting on one node into a single coefficient block before calling."
        )
    keep_mask = np.ones(n_full, dtype=bool)
    keep_mask[np.asarray(eliminated, dtype=np.int64)] = False
    kept = np.flatnonzero(keep_mask)
    col_of = np.full(n_full, -1, dtype=np.int64)
    col_of[kept] = np.arange(kept.size, dtype=np.int64)

    rows.extend(kept.tolist())  # retained DOFs pass straight through
    cols.extend(range(kept.size))
    data.extend([1.0] * kept.size)
    for a in range(K):
        pivots, R = per_node[a]
        free = [j for j in range(d) if j not in set(pivots.tolist())]
        for i, p in enumerate(pivots.tolist()):
            r = int(node_dofs[a, p])
            for j in free:
                w = -float(R[i, j])
                if w == 0.0:
                    continue
                c = int(col_of[int(node_dofs[a, j])])
                if c < 0:  # the free component was itself eliminated: caller merged the node wrongly
                    raise ValueError(
                        "build_slip_prolongation: a component referenced as free was also eliminated at "
                        f"the node with DOFs {node_dofs[a].tolist()}."
                    )
                rows.append(r)
                cols.append(c)
                data.append(w)

    P = jsparse.BCOO(
        (
            jnp.asarray(np.asarray(data, dtype=np.float64)),
            jnp.asarray(np.stack([np.asarray(rows, np.int64), np.asarray(cols, np.int64)], axis=1)),
        ),
        shape=(int(n_full), int(kept.size)),
    )
    return {
        "P": P,
        "P_node": P,
        "kept_nodes": kept.astype(np.int64),  # DOF-level (vec == 1), so restrict_state gathers directly
        "secondary_to_main": {int(e): -1 for e in eliminated},  # eliminated DOFs have no single main
        "n_full": int(n_full),
        "n_red": int(kept.size),
        "vec": 1,
        "is_selection": False,  # an eliminated row is a weighted combination, never a plain selection
        "is_bloch": False,
        "coupling": "slip",
        # conditions dropped because the prescribed values alone satisfy them: (node index, row)
        "dropped": dropped,
    }


def build_periodic_prolongation_nonnodal(
    n_verts: int,
    n_edges: int,
    vertex_points: np.ndarray,
    edge_midpoints: np.ndarray,
    edge_normals: np.ndarray,
    vtags: Dict[str, np.ndarray],
    etags: Dict[str, np.ndarray],
    pairs: Sequence[Tuple[str, str]],
    *,
    tol: float | None = None,
) -> Dict[str, object]:
    """DOF-level periodic prolongation for a **Morley** (C¹ non-nodal) field.

    Morley DOFs: one *value* DOF per vertex at ids ``[0, n_verts)``; one *normal-derivative* DOF per
    global edge at ids ``[n_verts, n_verts + n_edges)``. The node-based ``build_periodic_prolongation``
    can't represent this (it assumes DOFs = points × components). Here the two DOF blocks are tied
    separately and block-diagonally combined:

    * **value DOFs** — tie by vertex coordinate, weight ``+1`` (delegated to the nodal builder on the
      vertex points, so corners / transitive chains are handled identically to Lagrange);
    * **edge normal-derivative DOFs** — tie boundary-edge → boundary-edge by *midpoint*, weight
      ``sign(n_secondary · n_main)`` where each edge's normal is its globally-oriented reference normal
      (``fem_nonnodal``: ``n = R90·(P[hi] − P[lo])``). For axis-aligned periodic boundaries this dot is
      ``±1`` — the tie **sign is derived from geometry, not assumed** (and gated by an MMS test).

    Non-conforming periodic boundaries (a secondary edge with no transverse-matching main edge) raise a
    clear error rather than silently mis-coupling (mortar interpolation of derivative DOFs is out of
    scope). Returns the same dict shape as :func:`build_periodic_prolongation`.
    """
    import jax.experimental.sparse as jsparse

    # --- value-DOF block: reuse the nodal builder on the vertex points (weight +1) ---
    vred = build_periodic_prolongation(np.asarray(vertex_points, dtype=np.float64), pairs, vtags, vec=1, tol=tol)
    Pv = vred["P"]
    n_vred = int(vred["n_red"])
    vkept = np.asarray(vred["kept_nodes"], dtype=np.int64)

    # --- edge-derivative block: signed boundary-edge ties by midpoint ---
    emid = np.asarray(edge_midpoints, dtype=np.float64).reshape(n_edges, -1)
    enrm = np.asarray(edge_normals, dtype=np.float64).reshape(n_edges, -1)
    span = float(np.linalg.norm(emid.max(0) - emid.min(0))) if n_edges else 1.0
    etol = tol if tol is not None else max(span, 1.0) * 1.0e-6
    e_secondary_main: Dict[int, Tuple[int, float]] = {}
    for mtag, stag in pairs:
        me = np.asarray(etags.get(mtag, []), dtype=int).reshape(-1)
        se = np.asarray(etags.get(stag, []), dtype=int).reshape(-1)
        if me.size == 0 or se.size == 0:
            continue
        mp, sp = emid[me], emid[se]
        axis = int(np.argmax(np.abs(mp.mean(0) - sp.mean(0))))
        trans = [d for d in range(mp.shape[1]) if d != axis]
        d2 = np.sum((sp[:, None, :][:, :, trans] - mp[None, :, :][:, :, trans]) ** 2, axis=-1)
        nn = d2.argmin(1)
        dist = np.sqrt(d2[np.arange(len(se)), nn])
        for kk, sid in enumerate(se):
            if dist[kk] > etol:
                raise ValueError(
                    f"jno.fem periodic (non-nodal C¹): secondary edge {int(sid)} on {stag!r} has no "
                    f"transverse-matching main edge on {mtag!r} (nearest {dist[kk]:.3e} > tol {etol:.3e}). "
                    "Periodic C¹ needs a conforming (matching) periodic boundary; non-matching edge "
                    "coupling (mortar interpolation of derivative DOFs) is not supported."
                )
            mid = int(me[nn[kk]])
            dot = float(np.dot(enrm[int(sid)], enrm[mid]))
            e_secondary_main[int(sid)] = (mid, 1.0 if dot >= 0.0 else -1.0)

    def _resolve_edge(e: int) -> Tuple[int, float]:
        seen: set = set()
        sign = 1.0
        while e in e_secondary_main:
            if e in seen:
                raise ValueError(f"jno.fem periodic (non-nodal C¹): cyclic edge tie at edge {e}.")
            seen.add(e)
            e, s = e_secondary_main[e]
            sign *= s
        return e, sign

    ekept = [e for e in range(n_edges) if e not in e_secondary_main]
    e_red_idx = {e: r for r, e in enumerate(ekept)}
    n_ered = len(ekept)

    # --- combined DOF-level BCOO  [[Pv, 0], [0, Pe]]  (edge rows/cols offset past the value block) ---
    Pv_idx = np.asarray(Pv.indices)
    Pv_dat = np.asarray(Pv.data)
    rows = list(Pv_idx[:, 0])
    cols = list(Pv_idx[:, 1])
    data = list(Pv_dat)
    for e in range(n_edges):
        m, sign = _resolve_edge(e)
        rows.append(n_verts + e)
        cols.append(n_vred + e_red_idx[m])
        data.append(sign)
    n_full = n_verts + n_edges
    n_red = n_vred + n_ered
    P = jsparse.BCOO(
        (
            jnp.asarray(np.asarray(data, dtype=np.float64)),
            jnp.asarray(np.stack([np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)], axis=1)),
        ),
        shape=(n_full, n_red),
    )
    kept = np.concatenate([vkept, n_verts + np.asarray(ekept, dtype=np.int64)]) if n_ered else vkept
    return {
        "P": P,
        "P_node": P,
        "kept_nodes": kept,
        "secondary_to_main": {},
        "n_full": n_full,
        "n_red": n_red,
        "vec": 1,
        # signed edge ties (weight −1) are not a 0/1 selection -> take the general PᵀAP reduce path.
        "is_selection": bool(np.all(np.abs(np.asarray(data)) == 1.0) and np.all(np.asarray(data) >= 0.0)),
    }


# ---------------------------------------------------------------------------
# Sparse (BCOO) Dirichlet row/column operations
#
# The native assembler returns the global matrix as a BCOO (``O(nnz)``, never the
# dense ``O(n^2)`` array). These keep the three dense Dirichlet primitives
# (``.at[d,:].set(0)``, ``.at[:,d].set(0)``, ``.at[d,d].set(1)``) sparse: a row/col
# is "zeroed" by masking the stored values (nse unchanged — zeroed entries stay as
# explicit-zero triplets, harmless to matvec); a unit diagonal is appended as
# ``(d, d, 1)`` triplets (BCOO sums duplicates on matvec / todense / sum_duplicates,
# so the zeroed original ``(d,d)`` plus the appended ``1`` is exactly ``1``). All are
# static-``nse``, ``jit``-safe and differentiable in the stored values.
# ---------------------------------------------------------------------------


def bcoo_zero_rows(A, dofs):
    """``A.at[dofs, :].set(0)`` for a BCOO ``A`` — mask out every stored entry on a ``dofs`` row."""
    isd = jnp.zeros(A.shape[0], A.data.dtype).at[dofs].set(1.0)
    keep = 1.0 - isd[A.indices[:, 0]]
    return jsparse.BCOO((A.data * keep, A.indices), shape=A.shape)


def bcoo_zero_rows_cols(A, dofs):
    """``A.at[dofs, :].set(0).at[:, dofs].set(0)`` for a BCOO ``A`` (symmetric elimination, no diagonal)."""
    isd = jnp.zeros(A.shape[0], A.data.dtype).at[dofs].set(1.0)
    keep = (1.0 - isd[A.indices[:, 0]]) * (1.0 - isd[A.indices[:, 1]])
    return jsparse.BCOO((A.data * keep, A.indices), shape=A.shape)


def bcoo_identity_rows(A, mask):
    """Replace the rows of a BCOO ``A`` selected by a **traced boolean mask** with identity rows.

    The index-array helpers above cannot serve here: a min-map's active set is a function of the current
    iterate, so it is a traced mask of static length, not a list of DOF numbers. Same two moves — scale
    the stored entries by the row's keep factor, then append a full diagonal carrying the mask as its
    value (0 on an inactive row, so those appended entries are exact no-ops and duplicate indices sum)."""
    m = jnp.asarray(mask).astype(A.data.dtype)
    n = A.shape[0]
    data = A.data * (1.0 - m[A.indices[:, 0]])
    diag = jnp.arange(n, dtype=A.indices.dtype)
    eye_idx = jnp.stack([diag, diag], axis=1)
    return jsparse.BCOO((jnp.concatenate([data, m]), jnp.concatenate([A.indices, eye_idx])), shape=A.shape)


def bcoo_set_unit_diag(A, dofs):
    """Append unit-diagonal triplets ``(d, d, 1)`` for ``d in dofs`` to a BCOO ``A`` (after the rows
    were zeroed, this makes ``A[d, d] == 1`` exactly — duplicate indices are summed)."""
    eye_idx = jnp.stack([dofs, dofs], axis=1).astype(A.indices.dtype)
    eye_dat = jnp.ones(jnp.asarray(dofs).shape[0], A.data.dtype)
    return jsparse.BCOO((jnp.concatenate([A.data, eye_dat]), jnp.concatenate([A.indices, eye_idx])), shape=A.shape)


#: Element-chunk policy for the assembly currently being built. Set by ``jno.fem(chunk=...)`` for the
#: duration of one assembly and captured (not read lazily) by :func:`assemble_fem_native`, because the
#: residual/jacobian closures are CALLED long afterwards -- at solve time, outside any context.
#: ``None`` = automatic (device-derived), ``False``/``0`` = no chunking, positive int = cells per chunk.
#: A list rather than a plain global so the context manager can restore the previous value on nesting.
_CHUNK_OVERRIDE = [None]
#: Whether the ``jno.fem`` call being assembled was GIVEN a ``quad_degree`` (set and restored by ``jno.fem``,
#: like ``_CHUNK_OVERRIDE``). Read by :func:`quad_floor`: a default is raised to what the field needs, a
#: request is honoured as written.
_QUAD_EXPLICIT = [False]
#: Floors already reported during the current ``jno.fem`` call, so one request is reported once.
_QUAD_REPORTED: set = set()
#: The quadrature RULE of the ``jno.fem`` call being assembled (``jno.fem(quadrature=...)``, set and restored like
#: ``_QUAD_EXPLICIT``): ``None`` the default Gauss rule, ``"gll"`` the Gauss-Lobatto-Legendre rule at the nodes of
#: a tensor-product element (read by :func:`jno.utils.solver.fem_lagrange.lagrange_on`).
_QUAD_RULE = [None]
# ``jno.fem(..., matrix_free=True)``: the steady linear operator is applied through the (sum-factorised) residual
# and never stored. Set and restored around one assembly, like the rule above.
_MATRIX_FREE = [False]


def quad_floor(quad_degree: int, minimum: int, what: str) -> int:
    """The quadrature degree to use where ``minimum`` integrates ``what`` exactly.

    Without an explicit ``jno.fem(quad_degree=...)`` the degree is raised to ``minimum`` -- the default
    then integrates a field's mass term exactly, which is what a form that cannot be inspected needs. An
    explicit degree is used AS ASKED, also below ``minimum``: a form with only gradients of a P1 field is
    exact at degree 0, and raising the request silently cost 4x the points. Below ``minimum`` it is
    reported once, naming what is then integrated inexactly."""
    q = int(quad_degree)
    if q >= minimum:
        return q
    if not _QUAD_EXPLICIT[0]:
        return int(minimum)
    if (q, minimum, what) not in _QUAD_REPORTED:
        _QUAD_REPORTED.add((q, minimum, what))
        _log.warning(
            f"jno.fem: quad_degree={q} is below {minimum}, the degree that integrates {what} exactly. "
            f"Using {q} as asked: exact for a form of degree <= {q} (only gradients of a P1 field: degree 0), "
            "inexact for such a term. Omit quad_degree for the default."
        )
    return q


#: Set when an assembly consumed the override, so ``jno.fem`` can refuse an explicit ``chunk=`` that
#: reached an assembler with no element loop instead of silently ignoring it.
_CHUNK_CONSUMED = [False]


def normalize_chunk(chunk):
    """Validate a user ``chunk=`` value. ``None`` -> automatic, ``False``/``0`` -> off, int -> cells."""
    if chunk is None:
        return None
    if chunk is False or (isinstance(chunk, int) and not isinstance(chunk, bool) and chunk == 0):
        return 0
    if chunk is True:
        return None  # "yes, chunk" == automatic
    if isinstance(chunk, (int, np.integer)) and int(chunk) > 0:
        return int(chunk)
    raise ValueError(
        f"jno.fem: chunk={chunk!r} is not a valid element-chunk size. Pass a positive int (cells per "
        "chunk), False to disable chunking, or None (the default) to size it from the device."
    )


# Sized in CELLS, capped by a fraction of the DEVICE's memory. GPU saturation depends on how many
# independent work items a chunk has, not on how many bytes it occupies, so a pure byte budget
# starves the device as soon as the per-cell block grows (P2/P3, vector fields).
#
# Swept on an RTX 3070 at 97824 cells, measuring the full solve rather than the assembly alone:
#
#   cells/chunk   2048    4096    8192   16384   32768   unchunked
#   solve peak   287.6   256.0   273.6   279.5   378.6     801.8 MiB
#   jacobian      6.08    4.51    3.81    3.69    3.50      3.24 ms
#
# Three things that sweep settles and reasoning would not: the cliff is between "chunked at all"
# and "not" (one chunk costs 802 MiB, any split more than halves it), so the exact size matters far
# less than whether it splits; the peak is NOT monotonic in chunk size (2048 is worse than 4096),
# so "smaller is safer" is the wrong instinct; and below ~8k cells the device runs dry and assembly
# nearly doubles, while above ~16k the extra memory buys almost no speed.
#
# The cap is expressed RELATIVE TO THE DEVICE so it is not tuned to one machine: a chunk may use
# ~0.15% of device memory, which reproduces the measured optimum here (0.15% of 5.7 GiB = 8.8 MiB
# = 17.9k P1 cells) and scales on its own to a larger card, which has both more memory to spend and
# more cores to feed.
#
# The saturation FLOOR is the one number that cannot be derived: JAX exposes device memory
# (`bytes_limit`) but not the SM/core count, so there is nothing portable to compute it from. It is
# therefore set conservatively LOW, where it binds only for large per-cell blocks -- and when it
# binds it deliberately overruns the memory cap, because the measured alternative is a ~2x
# slowdown. A bigger card would want a higher floor, but on a bigger card the memory-derived cap is
# already well above it, so the floor stops mattering exactly where it would have been wrong.
_CHUNK_MEMORY_FRACTION = 0.0015
_CHUNK_MIN_CELLS = 8192  # saturation floor; see above -- not derivable, so kept low on purpose
# The floor counts cells, and it was measured on small blocks: a P2 vector cell holds 30 x 30 x 30 entries against P1's
# 4 x 4 x 4, so 8192 of them overran the memory cap 50x. Assembly of 33 k cells of 3-D P2 elasticity, cells/chunk:
#
#   cells/chunk    16384    8192    4096    2048    1024     512     256
#   XLA peak MiB    1498    1323     920     744     596     538     526
#   assembly ms      176     174     173     174     212     216     217
#
# and P2 and P1 Laplacians are at their optimum at 8192 whatever is above. So the floor also bounds a chunk's bytes, here
# at the knee: where a chunk stops being free. Above this one a cell is so large that a few already fill the device.
_CHUNK_FLOOR_BYTES = 400 << 20
_CHUNK_FALLBACK_BYTES = 8 << 20  # CPU / unknown device: no saturation pressure, just bound memory


def _device_bytes_limit():
    """The default device's memory limit in bytes, ``None`` where it exposes none (a CPU backend)."""
    try:
        return jax.local_devices()[0].memory_stats().get("bytes_limit")
    except Exception:  # noqa: BLE001 -- CPU backends expose no memory stats
        return None


def chunk_budget_bytes():
    """Bytes one element chunk may occupy, taken from the device rather than tuned to one."""
    limit = _device_bytes_limit()
    if not limit:
        return _CHUNK_FALLBACK_BYTES
    return max(_CHUNK_FALLBACK_BYTES // 2, int(limit * _CHUNK_MEMORY_FRACTION))


#: Share of the device a residual pass with no element blocks (sum-factorised) may take in one piece.
_WHOLE_PASS_FRACTION = 0.25
_WHOLE_PASS_FALLBACK_BYTES = 1 << 30  # CPU / unknown device: host memory, 1 GiB


def whole_pass_budget_bytes():
    """Bytes a residual pass may use when it runs over every cell at once (see ``fem_native._residual_chunk``)."""
    limit = _device_bytes_limit()
    return _WHOLE_PASS_FALLBACK_BYTES if not limit else int(limit * _WHOLE_PASS_FRACTION)


def _balanced_chunk(n_items: int, chunk: int) -> int:
    """The smallest chunk that still splits ``n_items`` into the SAME number of pieces.

    ``lax.map(..., batch_size=c)`` compiles the element kernel **twice** when ``c`` does not divide
    the item count: once as the scan body, and once more, unrolled, for the leftover tail. That
    duplicate is invisible in the source and expensive in XLA -- on a Taylor-Hood Stokes assembly
    (21,138 cells, chunk 8,192, so two full chunks and a 4,754 tail) it was 4.9x the element-program
    compile time and **2.0x the whole build, 10.3 s -> 5.3 s**, for a bit-identical answer.

    Rebalancing is free in both directions that matter: the chunk COUNT is unchanged, so there is no
    extra scan step, and each chunk is no larger than the one asked for, so peak memory only ever
    falls. It cannot always divide evenly (100 items in 3 chunks is 34+34+32), and then this is
    simply a no-op -- the tail is at most one chunk either way.
    """
    k = -(-int(n_items) // int(chunk))  # pieces at the requested size, unchanged by the rebalance
    return max(1, -(-int(n_items) // k))


def cell_chunk(n_items: int, n_test: int, n_local: int, setting=None, *, per_bytes: int | None = None):
    """Cells per chunk, or ``None`` to keep the plain single `vmap`.

    The per-cell cost is the element block *including its AD tangent* (`n_test * n_local**2`), the
    jacobian's dominant intermediate. The residual's is smaller, so it gets chunked somewhat more
    finely than it strictly needs -- a deliberate simplification: one policy, one explanation, and
    the cost of an extra chunk is a scan step, not a re-computation.

    Whatever size that policy (or an explicit ``setting``) lands on is then rebalanced by
    :func:`_balanced_chunk` so the chunks come out even where they can. That is a compile-time
    concern, not a memory one, and it never raises either cost -- see there.

    ``per_bytes`` states the per-cell cost instead, for a pass that holds no element block: a sum-factorised
    residual keeps ``O(n_quad)`` numbers per cell, and sized as a block (``n_local**3``) a Q5 hexahedron got 5
    cells per scan step."""
    if setting == 0:
        return None  # explicitly disabled: one vmap over every cell
    if setting is not None:  # explicit cells/chunk: an upper bound, so rebalancing still honours it
        return None if n_items <= setting else _balanced_chunk(n_items, int(setting))
    per = max(1, int(n_test) * int(n_local) * int(n_local) * 8) if per_bytes is None else max(1, int(per_bytes))
    chunk = max(1, chunk_budget_bytes() // per)
    chunk = max(chunk, min(_CHUNK_MIN_CELLS, _CHUNK_FLOOR_BYTES // per))  # never starve the device to honour the byte cap
    if n_items <= chunk:
        return None  # one chunk anyway -- skip the scan overhead entirely
    return _balanced_chunk(n_items, chunk)


_ELEM_MAP_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
#: LRU bound. One assembled problem registers ~6 entries and a nonlinear solve ~4 more, so this holds
#: roughly twenty problems -- comfortably more than the repeated-solve case it exists for. It is not
#: unbounded because an entry pins the values baked into its compilation (see
#: :func:`_bake_fingerprint`), which for a discarded problem means keeping that mesh's arrays alive;
#: at 128 that is bounded by ~20 dead problems rather than by the whole session.
_ELEM_MAP_CACHE_MAX = 128

#: Duplicate-collapse plans, keyed on the CONTENT of the triplet pattern they were computed from.
#:
#: See :func:`compress_plan` for why content rather than identity (a remesh changes the content and
#: misses, so staleness is impossible) and for the measured hash-vs-work ratio.
#:
#: Bounded in BYTES first, count second. An entry pins DEVICE arrays sized by the MESH (the
#: ``inverse`` leg is one int32 per raw triplet), so a count-only bound means nothing: 4 entries of
#: a 1.3M-tet fused-block plan is ~4 GB, 4 entries of a toy is 4 kB. The byte bound keeps the
#: repeated-build win for small and medium problems and simply skips caching where the plan itself
#: is the memory problem -- a big mesh recomputes ``np.unique`` (~1-2 s at 22M triplets) on a
#: rebuild instead of pinning a gigabyte for the whole session. The count bound is a secondary
#: tidy-up for many tiny patterns; it is 12 because one COMPLEX build registers ~4 patterns (two
#: legs, the fused 2n block, the complex union) and at the historical bound of 4 a single such
#: build evicted its own entries before any rebuild could hit them.
_PLAN_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_PLAN_CACHE_MAX = 12
_PLAN_CACHE_MAX_BYTES = 256 * 2**20


#: Content digests of baked array leaves, keyed by object id. Each entry PINS the array it was
#: computed from -- numpy arrays are not weakref-able, and pinning is what keeps the id in the key
#: from being recycled onto a different array while the entry is live (the same pattern
#: ``_ELEM_MAP_CACHE`` documents for its baked leaves). Bounded: an entry is one array pin + a small
#: digest tuple, and one build touches ~20 array leaves.
_LEAF_DIGEST_CACHE: "OrderedDict[int, tuple]" = OrderedDict()
_LEAF_DIGEST_CACHE_MAX = 4096

#: The CONTENT-keyed twin of ``_ELEM_MAP_CACHE`` -- same values (``(jitted, pins)`` tuples), keyed on
#: what the compilation depends on *by value* rather than by object identity. This is what makes a
#: REBUILD of an identical problem (fresh mesh arrays, fresh closures, identical content) reuse the
#: compiled programs instead of paying trace + XLA compile again: measured on 3-D Poisson at 10k
#: nodes, the 8 recompiles were 1.25 s of a 1.56 s warm rebuild.
_ELEM_MAP_CONTENT: "OrderedDict[tuple, tuple]" = OrderedDict()
_ELEM_MAP_CONTENT_MAX = 128

#: Diagnostics for tests and for finding out WHY a rebuild failed to hit: hit/miss counters plus a
#: per-type tally of the leaves that defeated content keying (``content_bail``).
_ELEM_MAP_STATS: Dict[str, Any] = {"id_hits": 0, "content_hits": 0, "misses": 0, "content_bail": {}}

#: Arrays at least this large are LIFTED out of an element function's closure and passed to its
#: compiled program as arguments instead of being baked in as constants. See :func:`_lift_plan`.
_LIFT_MIN_BYTES = 1 << 16
#: ``JNO_ELEM_MAP_LIFT=0`` restores the baked path everywhere (A/B measurement).
import os as _os

from ..sets import unique_values

_LIFT_ENABLED = _os.environ.get("JNO_ELEM_MAP_LIFT", "1") != "0"
#: Compiled lifted programs, keyed by the lifted CONTENT key (big arrays by aval, the rest by value).
_ELEM_MAP_LIFTED: "OrderedDict[tuple, Any]" = OrderedDict()
_ELEM_MAP_LIFTED_MAX = 128


def _liftable(x):
    """A value that is lifted to a jit ARGUMENT: a concrete jax array of at least ``_LIFT_MIN_BYTES``.

    numpy arrays stay baked: passing one as an argument converts it to a device array on EVERY call,
    where a baked constant is converted once. Every array the element closures were measured to
    capture (connectivity, dof maps, edge signs, coordinates, masks) is already a jax array."""
    return isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer) and x.nbytes >= _LIFT_MIN_BYTES


def _computes_at_trace_time(f):
    """Does ``f`` deliberately compute CONCRETE values while being traced (``ensure_compile_time_eval``)?

    Such a function -- a lazily-filled geometry or pattern memo -- needs its captured arrays concrete:
    fed tracers, its memo would store a tracer and leak it into the next trace. It is left exactly as
    it is (original closure, arrays baked), which is what it was written for."""
    return "ensure_compile_time_eval" in f.__code__.co_names


def _graph_has_tracer(fn):
    """Is there a tracer anywhere in ``fn``'s closure graph (functions, tuples, lists, dicts)?"""
    import types as _types

    seen, stack = set(), [fn]
    while stack:
        x = stack.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        if isinstance(x, jax.core.Tracer):
            return True
        if isinstance(x, _types.FunctionType):
            for c in x.__closure__ or ():
                try:
                    stack.append(c.cell_contents)
                except ValueError:
                    return True  # unfilled cell: treat as not liftable
            stack.extend(x.__defaults__ or ())
        elif type(x) in (tuple, list):
            stack.extend(x)
        elif type(x) is dict:
            stack.extend(x.values())
    return False


def _lift_plan(fn):
    """Split ``fn``'s closure graph into a static SKELETON and the large arrays it captures.

    **Why.** ``jax.jit`` of a closure bakes every captured array into the program as a constant. For
    an assembly kernel those are the mesh: connectivity, dof maps, edge signs, coordinates, region
    masks. Each is then held once by the traced jaxpr, again by the lowered module and again by the
    compiled executable, and the kernel cache pins the closure itself. Measured on a 1.29M-tet
    Nedelec problem: 9.5 GB of the 13.9 GB resident after assembly was these copies (live arrays:
    3.1 GB); on 275k tets, 2.1 of 4.1 GB. Lifted, the program holds none of it, and depends on the
    arrays' shapes only -- so a same-sized mesh reuses it instead of recompiling.

    **What is rebuilt.** The walk follows what a trace reaches through the closure: nested functions
    (cells, defaults), tuples, lists and dicts. Only a node that CONTAINS a lifted array is rebuilt;
    everything else -- including every function, list and dict with nothing to lift -- is kept as the
    original object, so identity, mutation and bookkeeping behave exactly as before. A function that
    computes concrete values at trace time (:func:`_computes_at_trace_time`) is always kept as is.

    Returns ``(spec, lifted)``, or ``None`` when there is a tracer anywhere in the graph (an enclosing
    trace owns it), an unfilled cell, or nothing to lift -- the caller then uses the baked path.
    """
    import types as _types

    if _graph_has_tracer(fn):
        return None
    lifted, lift_ix, fns, cells, fnode, cnode = [], {}, {}, {}, {}, {}

    def walk(x):
        if _liftable(x):
            i = lift_ix.get(id(x))
            if i is None:
                i = lift_ix[id(x)] = len(lifted)
                lifted.append(x)
            return ("A", i)
        if isinstance(x, _types.FunctionType):
            if _computes_at_trace_time(x):
                return ("S", x)
            if id(x) in fnode:
                return fnode[id(x)]  # already walked, or in progress: recursion sees the original
            fnode[id(x)] = ("S", x)
            cl = []
            for c in x.__closure__ or ():
                if id(c) not in cnode:
                    cnode[id(c)] = ("S", c.cell_contents)  # provisional, for recursion through cells
                    cnode[id(c)] = walk(c.cell_contents)
                cl.append(id(c))
            dfl = tuple(walk(d) for d in (x.__defaults__ or ()))
            if any(cnode[cid][0] != "S" for cid in cl) or any(d[0] != "S" for d in dfl):
                for cid in cl:
                    cells[cid] = cnode[cid]
                # the function's ATTRIBUTES, never the function: it holds its original cells, and so
                # every array this plan exists to stop the cached program from pinning
                meta = (x.__code__, x.__globals__, x.__name__, x.__qualname__, x.__module__, x.__kwdefaults__)
                fns[id(x)] = (meta, tuple(cl), dfl)
                fnode[id(x)] = ("F", id(x))
            return fnode[id(x)]
        if type(x) in (tuple, list):
            ch = tuple(walk(y) for y in x)
            return ("S", x) if all(n[0] == "S" for n in ch) else ("T", type(x), ch)
        if type(x) is dict:
            ch = tuple((k, walk(v)) for k, v in x.items())
            return ("S", x) if all(n[0] == "S" for _, n in ch) else ("D", ch)
        return ("S", x)

    root = walk(fn)
    if not lifted or root[0] != "F":
        return None
    return (root, fns, cells), lifted


def _lift_rebuild(spec, values):
    """Rebuild the closure graph of :func:`_lift_plan` with ``values`` in place of the lifted arrays.
    Cells are rebuilt once each, so rebuilt sibling closures that shared a cell still share it."""
    import types as _types

    root, fns, cells = spec
    new_fns, new_cells = {}, {}

    def build(node):
        kind = node[0]
        if kind == "A":
            return values[node[1]]
        if kind == "S":
            return node[1]
        if kind == "T":
            return node[1](build(y) for y in node[2])
        if kind == "D":
            return {k: build(v) for k, v in node[1]}
        fid = node[1]
        g = new_fns.get(fid)
        if g is not None:
            return g
        (code, glb, name, qual, mod, kwd), cl, defaults = fns[fid]
        fresh = [cid for cid in cl if cid not in new_cells]
        for cid in fresh:
            new_cells[cid] = _types.CellType()
        g = _types.FunctionType(code, glb, name, None, tuple(new_cells[cid] for cid in cl) or None)
        g.__qualname__, g.__module__, g.__kwdefaults__ = qual, mod, kwd
        new_fns[fid] = g
        for cid in fresh:
            new_cells[cid].cell_contents = build(cells[cid])
        if defaults:
            g.__defaults__ = tuple(build(d) for d in defaults)
        return g

    return build(root)


class _LiftedAval:
    """Stand-in for a lifted array in the SHADOW graph a content key is computed from: it tokens as
    its aval, so exactly the arrays that are arguments -- and no others -- are keyed by shape."""

    __slots__ = ("token",)

    def __init__(self, a):
        self.token = ("lifted", tuple(a.shape), str(a.dtype), bool(getattr(a, "weak_type", False)))


def _elem_run(fn, chunk, scatter):
    """``(run, extra_arrays, key_chunk)`` -- the vmapped/chunked (and optionally scattering) program of
    :func:`elem_map` for element function ``fn``."""
    if scatter is not None:
        if chunk is None:
            run = lambda *a: a[-2].at[a[-1].reshape(-1)].add(jax.vmap(fn)(*a[:-2]).reshape(-1).astype(a[-2].dtype))  # noqa: E731
        else:
            c = int(chunk)
            run = lambda *a: _chunked_scatter(fn, a[:-2], c, a[-2], a[-1])  # noqa: E731
        return run, tuple(scatter), ("scatter", chunk)
    if chunk is None:
        return jax.vmap(fn), (), chunk
    c = int(chunk)
    return (lambda *a: jax.lax.map(jax.checkpoint(lambda z: fn(*z)), a, batch_size=c)), (), chunk


def _spec_key(spec, lifted):
    """Identity key of a lift skeleton: code objects and closure structure canonically numbered (so
    shared cells and recursion are part of the key), lifted arrays by aval, other leaves by ``id``."""
    root, fns, cells = spec
    fnum, cnum = {}, {}

    def tok(node):
        kind = node[0]
        if kind == "A":
            a = lifted[node[1]]
            return ("A", tuple(a.shape), str(a.dtype), bool(getattr(a, "weak_type", False)))
        if kind == "S":
            x = node[1]
            if isinstance(x, (bool, int, float, complex, str, bytes, type(None))):
                return ("V", type(x).__name__, x)
            return ("O", id(x))
        if kind == "T":
            return ("T", node[1].__name__, tuple(tok(y) for y in node[2]))
        if kind == "D":
            return ("D", tuple((k if isinstance(k, (int, str)) else ("O", id(k)), tok(v)) for k, v in node[1]))
        fid = node[1]
        if fid in fnum:
            return ("Fref", fnum[fid])
        fnum[fid] = len(fnum)
        meta, cl, defaults = fns[fid]
        ctoks = []
        for cid in cl:
            if cid in cnum:
                ctoks.append(("Cref", cnum[cid]))
            else:
                cnum[cid] = len(cnum)
                ctoks.append(("C", tok(cells[cid])))
        return ("F", id(meta[0]), tuple(ctoks), tuple(tok(d) for d in defaults))

    return tok(root)


def _elem_map_lifted(fn, xs, chunk, scatter):
    """The LIFTED path of :func:`elem_map`, or ``None`` to fall back to the baked one."""
    plan = _lift_plan(fn)
    if plan is None:
        _ELEM_MAP_STATS["lift_fallback"] = _ELEM_MAP_STATS.get("lift_fallback", 0) + 1
        return None
    spec, lifted = plan
    _, extra, kchunk = _elem_run(fn, chunk, scatter)
    ckey = _fn_content_key(_lift_rebuild(spec, [_LiftedAval(a) for a in lifted]), kchunk)
    if ckey is None:
        # The content tokenizer cannot key some leaf (tallied in ``content_bail``). Key on the lift
        # skeleton instead: lifted arrays by aval, every other leaf by IDENTITY. The compiled program
        # holds the skeleton, so those leaves cannot be collected and their ids cannot be recycled
        # while the entry lives. A rebuild of the problem then misses and recompiles, exactly as the
        # baked path's identity key does -- but still without pinning a single mesh array.
        _ELEM_MAP_STATS["lift_id_keyed"] = _ELEM_MAP_STATS.get("lift_id_keyed", 0) + 1
        key = ("lifted-id", _spec_key(spec, lifted), kchunk)
    else:
        key = ("lifted",) + ckey
    jf = _ELEM_MAP_LIFTED.get(key)
    if jf is None:
        _ELEM_MAP_STATS["misses"] += 1

        def program(big, *arrays, _spec=spec, _chunk=chunk, _sc=scatter is not None):
            g = _lift_rebuild(_spec, big)
            run, _, _ = _elem_run(g, _chunk, (None, None) if _sc else None)
            return run(*arrays)

        jf = _ELEM_MAP_LIFTED[key] = jax.jit(program)
        while len(_ELEM_MAP_LIFTED) > _ELEM_MAP_LIFTED_MAX:
            _ELEM_MAP_LIFTED.popitem(last=False)
    else:
        _ELEM_MAP_STATS["content_hits"] += 1
        _ELEM_MAP_LIFTED.move_to_end(key)
    return jf(tuple(lifted), *tuple(xs), *extra)


def _array_digest(leaf):
    """Content identity of a baked array leaf, memoized by object id (arrays are immutable).

    Includes dtype, shape and -- for JAX arrays -- ``weak_type`` and the sharding string, because each
    of those changes the program a jit would bake, not just the numbers in it. ``np.asarray`` on a
    device array is a host transfer; it happens once per array object (the memo), at build time, and
    only on the rebuild-miss path -- never per solve."""
    key = id(leaf)
    hit = _LEAF_DIGEST_CACHE.get(key)
    if hit is not None and hit[0] is leaf:
        _LEAF_DIGEST_CACHE.move_to_end(key)
        return hit[1]
    if isinstance(leaf, jax.core.Tracer):
        return None
    extra = ()
    if isinstance(leaf, jax.Array):
        extra = (bool(getattr(leaf, "weak_type", False)), str(getattr(leaf, "sharding", "")))
    arr = np.ascontiguousarray(np.asarray(leaf))
    # `memoryview(...).cast("B")` refuses a view with a zero in its shape, so an EMPTY array took
    # the whole `jno.fem(...)` build down with a TypeError raised from inside a CACHE KEY -- a
    # failure with no relation to what the user did. Empty arrays are ordinary here: a region
    # predicate that resolves to no nodes, an axis with no free coordinates, a design whose
    # non-design mask covers everything. Shape and dtype already identify such an array uniquely;
    # there are no bytes to hash, so hash none.
    _blob = b"" if arr.size == 0 else memoryview(arr).cast("B")
    digest = (
        "arr",
        arr.dtype.str,
        arr.shape,
        extra,
        _hashlib.blake2b(_blob, digest_size=16).digest(),
    )
    _LEAF_DIGEST_CACHE[key] = (leaf, digest)
    while len(_LEAF_DIGEST_CACHE) > _LEAF_DIGEST_CACHE_MAX:
        _LEAF_DIGEST_CACHE.popitem(last=False)
    return digest


def _callable_token(fn, seen):
    """Content token of a plain Python function: its code object plus the recursive tokens of its
    closure -- ``_fn_content_key`` without the treedef packaging. Bound methods and builtins hash by
    their qualified name (their behaviour is version-stable within a process)."""
    import types as _types

    if isinstance(fn, _types.FunctionType):
        sub = _fn_content_key(fn, None, seen)
        return None if sub is None else ("fn",) + sub
    qual = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None)
    mod = getattr(fn, "__module__", None)
    if qual and mod:
        return ("callable", mod, qual)
    return None


def _expr_digest(node, seen=None):
    """Structural content digest of a traced expression -- the coefficient trees the element
    functions bake in. **Allow-list, strict**: a node type this walker does not positively know how
    to fingerprint returns ``None``, which disables content keying for that closure (safe: a miss
    costs a recompile, a wrong hit would be a wrong operator). The bail is tallied by type in
    ``_ELEM_MAP_STATS["content_bail"]`` so coverage gaps are measurable, not guessed.

    Deliberately EXCLUDED from every token: per-build counters (``op_id``, ``frozen_id``,
    ``layer_id``) -- they differ across rebuilds without changing the compiled program, and any node
    whose counter DOES key runtime lookups (``FrozenField``'s gather table, ``ModelCall``) is not on
    the allow-list at all."""
    from ...trace import Placeholder as _Ph
    from ...trace import RegionMask as _RM
    from ...trace import TagMask as _TM

    if seen is None:
        seen = set()
    if id(node) in seen:
        return None  # a true back-edge (ancestor on the CURRENT path); a DAG is fine -- see below
    seen.add(id(node))

    def _val(v):
        if isinstance(v, (np.ndarray, jax.Array)):
            return _array_digest(v)
        if isinstance(v, (bool, int, float, complex, str, bytes, type(None), np.integer, np.floating)):
            return ("v", type(v).__name__, v)
        if isinstance(v, (tuple, list)):
            parts = tuple(_val(x) for x in v)
            return None if any(p is None for p in parts) else ("seq", parts)
        return None

    t = type(node).__name__
    if isinstance(node, Literal) or isinstance(node, Constant):
        head = _val(node.value)
    elif isinstance(node, _RM):
        head = ("region", node.region)
    elif isinstance(node, _TM):
        head = ("tag", node.tag)
    elif isinstance(node, Variable):
        head = _val((node.tag, tuple(np.atleast_1d(node.dim).tolist()), getattr(node, "axis", "spatial")))
    elif isinstance(node, (TrialFunction, TestFunction)):
        head = _val(
            (
                getattr(node, "name", ""),
                tuple(getattr(node, "value_shape", ()) or ()),
                int(getattr(node, "order", 1)),
                str(getattr(node, "space", "Lagrange")),
            )
        )
    elif isinstance(node, (Jacobian, Hessian)):
        head = ("d", str(getattr(node, "scheme", "")))
    elif isinstance(node, Cellwise):
        # Carries no data of its own — the projection is fully determined by its child, which
        # `child_digests` below already covers. Without this the digest would `content_bail` and every
        # B-bar form would silently lose the compiled-kernel cache.
        head = ("cellwise",)
    elif isinstance(node, BinaryOp):
        head = ("op", node.op)
    elif isinstance(node, FunctionCall):
        fn_tok = _callable_token(node.fn, seen)
        kw = _val(tuple(sorted((node.kwargs or {}).items()))) if getattr(node, "kwargs", None) else ()
        # POSITIONAL arguments that are not themselves nodes -- a constant traction vector, a
        # material coefficient -- never reach `iter_children`, which yields only `Placeholder`
        # children. Without them the head carried the callee and the kwargs but nothing of the
        # VALUES the call was made with, so `inner([0,3,0], phi)` and `inner([0,7,0], phi)` produced
        # the SAME digest. The content table then handed the second build the first build's
        # compiled program, and a traction of 3 assembled as 7 -- silently, with no error, on any
        # rebuild that reused a region name on an unchanged mesh.
        #
        # Node args stay a positional MARKER rather than a digest: they are already covered by the
        # child walk below, and the marker keeps their position, so a call cannot alias another that
        # merely permutes nodes and constants. A value `_val` cannot key returns None and bails the
        # whole closure -- a miss costs a recompile, a wrong hit is a wrong operator.
        pos = []
        for _a in getattr(node, "args", None) or ():
            if isinstance(_a, _Ph):
                pos.append(("#child",))
            else:
                _v = _val(_a)
                if _v is None:
                    pos = None
                    break
                pos.append(_v)
        if fn_tok is None or kw is None or pos is None:
            fn_tok = None
        head = None if fn_tok is None else ("call", node._name, fn_tok, getattr(node, "reduces_axis", None), kw, tuple(pos))
    else:
        head = None
    if head is None:
        _ELEM_MAP_STATS["content_bail"][t] = _ELEM_MAP_STATS["content_bail"].get(t, 0) + 1
        return None
    child_digests = []
    from .solver_helper import iter_children

    for child in iter_children(node) or ():
        d = _expr_digest(child, seen)
        if d is None:
            return None
        child_digests.append(d)
    # PATH-based guard, not visited-based: an expression is a DAG (`ui` appears once per term but is
    # ONE object), so a shared node must digest normally on every path -- only a genuine cycle, where
    # a node is its own ancestor, is refused. Hence the discard on exit.
    seen.discard(id(node))
    return (t, head, tuple(child_digests))


def _leaf_content_token(leaf, seen):
    """Content token of ONE baked closure leaf, or ``None`` when this leaf cannot be keyed by value.

    The probe over a real build's element functions found exactly these kinds: arrays, plain scalars,
    coefficient expression trees, nested functions, empty sets, an empty ``NeuralSlots``, and the
    owning ``domain``. Everything else bails -- tallied, so the next kind to support is measured."""
    import types as _types

    from ...trace import Placeholder as _Ph

    if isinstance(leaf, _LiftedAval):  # an ARGUMENT of the compiled program: only its aval enters it
        return leaf.token
    if isinstance(leaf, (np.ndarray, jax.Array)):
        return _array_digest(leaf)
    if isinstance(leaf, (bool, int, float, complex, str, bytes, type(None), np.integer, np.floating, np.bool_)):
        return ("v", type(leaf).__name__, leaf)
    if isinstance(leaf, (set, frozenset)):
        try:
            return ("set", frozenset(leaf))
        except TypeError:
            return None
    if isinstance(leaf, _types.FunctionType):
        sub = _fn_content_key(leaf, None, seen)
        return None if sub is None else ("fn",) + sub
    if isinstance(leaf, _Ph):
        d = _expr_digest(leaf)
        return None if d is None else ("expr", d)
    if isinstance(leaf, type):
        # a class held in a closure cell (one imported inside the assembler: `TensorFactors`), keyed by name as
        # a class read from the globals is (`_fn_content_key`); bailing here made every Q_k rebuild recompile
        return ("type", leaf.__module__, leaf.__qualname__)
    tname = type(leaf).__name__
    # MRO walk, not a name match on the leaf class: ``PolygonDomain(domain)`` and any other subclass
    # must token the same way -- matching only the base name made every shapely-built domain bail,
    # which the tally surfaced as ``{'PolygonDomain': 12}`` on the first multifield rebuild measured.
    if any(c.__name__ == "domain" and c.__module__.startswith("jno.") for c in type(leaf).__mro__):
        return _domain_content_token(leaf)
    if tname == "NeuralSlots" and not getattr(leaf, "models", None):
        return ("neural", tuple(getattr(leaf, "all_names", ())), tuple(getattr(leaf, "param_names", ())))
    _ELEM_MAP_STATS["content_bail"][tname] = _ELEM_MAP_STATS["content_bail"].get(tname, 0) + 1
    return None


def _domain_content_token(d):
    """Mesh-content identity of a ``jno.domain``: dimension, point and cell digests, and the tag
    names. Memoized on the instance (a domain's mesh is fixed after build; adaptivity REPLACES the
    domain object). Everything an element function reads from the domain at trace time is either
    covered here or reaches the closure as a separately-digested array (masks, facet ids, context
    tensors), so identical tokens imply identical compiled programs."""
    cached = d.__dict__.get("_elem_map_content_token")
    if cached is not None:
        return cached
    try:
        mesh = d.mesh
        parts = [("dim", int(d.dimension)), _array_digest(np.asarray(mesh.points))]
        for name in sorted(mesh.cells_dict):
            parts.append((name, _array_digest(np.asarray(mesh.cells_dict[name]))))
        parts.append(("tags", tuple(sorted(map(str, getattr(d, "avaiable_mesh_tags", ()) or ())))))
        token = ("domain", tuple(parts))
    except Exception:  # noqa: BLE001 -- no mesh (point cloud), exotic state: just do not key it
        return None
    d.__dict__["_elem_map_content_token"] = token
    return token


def _structure_token(obj, seen, renumber):
    """Canonical content token of one baked value -- container structure INCLUDED, walked by hand
    rather than through ``tree_flatten``, for one reason: **integer dict keys are per-build counters**.

    The assembler's closures carry tables keyed by ``field_key`` (= ``op_id``, a process-global
    counter), so two builds of the identical problem capture ``{1: ...}`` and ``{3: ...}`` -- same
    structure, different key -- and a treedef-based key can never match across builds. Those keys are
    pure within-problem lookup indices: the compiled program depends on WHICH entry a trace-time
    lookup resolved to, never on the integer's value. So they are alpha-renumbered by first
    appearance (De Bruijn-style), and an int LEAF equal to a renumbered key is renumbered with it (it
    is the same field key stored as a value, e.g. ``fields[i]['field_key']``). A literal int that
    merely collides with a field key makes the maps diverge and the lookup MISS -- the safe
    direction; a false hit would need two different programs with identical canonical forms, which
    the consistent renumbering excludes.

    String dict keys and everything else compare by value. Unknown container/leaf types fall through
    to :func:`_leaf_content_token`, whose bail disables keying for the whole closure."""
    if isinstance(obj, dict):
        # NUMERIC sort for int keys, in both the renumber assignment and the item order: counters
        # increase monotonically per build, so numeric order preserves the cross-build semantic
        # correspondence (1<->3, 10<->12), where a repr sort would flip it ("12" < "3").
        def _is_int(k):
            return isinstance(k, (int, np.integer)) and not isinstance(k, bool)

        for k in sorted(k for k in obj if _is_int(k)):
            renumber.setdefault(int(k), len(renumber))
        # A field key also travels as a VALUE under its own name (``fields[i]['field_key']``), where
        # no int dict key ever introduces it. The entry name identifies the semantics, so it joins
        # the same renumbering -- consistently with any table keyed by the same counter.
        for k in sorted(obj, key=lambda k: (0, int(k)) if _is_int(k) else (1, repr(k))):
            if k == "field_key" and _is_int(obj[k]):
                renumber.setdefault(int(obj[k]), len(renumber))
        items = []
        for k in sorted(obj, key=lambda k: (0, int(k)) if _is_int(k) else (1, repr(k))):
            kk = ("#", renumber[int(k)]) if _is_int(k) else k
            if k == "field_key" and _is_int(obj[k]):
                # Renumbered HERE, at the semantically-identified site -- never as a bare int leaf,
                # where a literal 1 colliding with field_key=1 would be renumbered in one build and
                # not the other, guaranteeing a miss for the commonest small-int literals.
                v = ("#", renumber[int(obj[k])])
            else:
                v = _structure_token(obj[k], seen, renumber)
            if v is None:
                return None
            items.append((kk, v))
        return ("dict", tuple(items))
    if isinstance(obj, (list, tuple)):
        parts = tuple(_structure_token(x, seen, renumber) for x in obj)
        return None if any(p is None for p in parts) else (type(obj).__name__, parts)
    import types as _types

    if isinstance(obj, _types.FunctionType):
        sub = _fn_content_key(obj, None, seen, renumber)
        return None if sub is None else ("fn",) + sub
    return _leaf_content_token(obj, seen)


def _fn_content_key(fn, chunk, seen=None, renumber=None, path=()):
    """The CONTENT twin of :func:`_bake_fingerprint`: everything a jit of ``fn`` would bake, keyed by
    value -- recursing through nested functions (fresh objects per build, identical code and captures
    across rebuilds), containers walked canonically (see :func:`_structure_token`). ``None`` disables
    content keying for this call; the reason is tallied in ``_ELEM_MAP_STATS['content_bail']``."""
    if seen is None:
        seen = set()
    if renumber is None:
        renumber = {}
    if id(fn) in seen:
        _ELEM_MAP_STATS["content_bail"]["<recursive-fn>"] = _ELEM_MAP_STATS["content_bail"].get("<recursive-fn>", 0) + 1
        return None
    seen.add(id(fn))
    try:
        captured = tuple(c.cell_contents for c in (fn.__closure__ or ()))
    except ValueError:
        _ELEM_MAP_STATS["content_bail"]["<unfilled-cell>"] = _ELEM_MAP_STATS["content_bail"].get("<unfilled-cell>", 0) + 1
        return None
    tok = _structure_token((captured, fn.__defaults__ or ()), seen, renumber)
    if tok is None:
        return None
    glob = _globals_token(fn, renumber, path + (id(fn),))
    if glob is None:
        return None
    return (fn.__code__, tok, glob, chunk)


def _global_names(code):
    """The module-level names ``code`` may read: its ``co_names`` and those of every code object nested
    in it (a lambda or comprehension inside the function reads the same globals). Attribute names are
    in ``co_names`` too; only the ones that are also keys of ``__globals__`` count, and a spurious one
    only makes the key stricter."""
    names, stack = set(), [code]
    while stack:
        c = stack.pop()
        names.update(c.co_names)
        stack.extend(k for k in c.co_consts if hasattr(k, "co_names"))
    return sorted(names)


_LIBRARY_ROOTS = frozenset({"jno", "jax", "jaxlib", "numpy", "scipy", "equinox", "optax", "lineax", "optimistix"})


def _is_library(obj):
    return (getattr(obj, "__module__", None) or "").split(".")[0] in _LIBRARY_ROOTS


def _globals_read(fn):
    """``(name, value)`` for every module-level name ``fn``'s code reads -- for USER code only. A
    function defined in jNO or a library it builds on is not redefined while a process runs, and its
    globals are that library's internals (caches, registries), so they are left out of the key."""
    if _is_library(fn):
        return []
    g = getattr(fn, "__globals__", None) or {}
    return [(n, g[n]) for n in _global_names(fn.__code__) if n in g]


def _globals_token(fn, renumber, path):
    """Content token of the module-level values ``fn`` reads, or ``None`` (no content key).

    A jit bakes a global's value at trace time exactly as it bakes a closure cell, so a sweep that
    changes ``P = 10.0`` or redefines ``def source(x)`` between two builds is a different program. Keying
    only the code, closure and defaults reused the first build's kernel for every later value: the
    same solution each time, without a warning. Modules, classes and library functions are keyed by
    name (stable within a process); a user function recurses into its own code, closure and globals.
    ``path`` holds the functions above this one along global edges: a global naming one of them (a
    recursive helper) is keyed by that position, its content is already in the key."""
    import types as _types

    parts = []
    for name, val in _globals_read(fn):
        if isinstance(val, _types.ModuleType):
            t = ("module", val.__name__)
        elif isinstance(val, type):
            t = ("type", val.__module__, val.__qualname__)
        elif isinstance(val, _types.FunctionType) and not _is_library(val):
            if id(val) in path:
                t = ("cycle", path.index(id(val)))
            else:
                sub = _fn_content_key(val, None, None, renumber, path)
                t = None if sub is None else ("fn",) + sub
        elif callable(val) and (_is_library(val) or getattr(val, "__module__", None) == "builtins"):
            # a user callable that is not a plain function (a jitted wrapper, an instance) is not keyed
            # by name: redefining it keeps the name, so it falls through and bails below
            qual = getattr(val, "__qualname__", None) or getattr(val, "__name__", None)
            mod = getattr(val, "__module__", None)
            t = None if not (qual and mod) else ("callable", mod, qual)
        else:
            t = _structure_token(val, set(), renumber)
        if t is None:
            return None
        parts.append((name, t))
    return tuple(parts)


def _baked_arrays(obj, seen=None):
    """Every leaf a compilation bakes from ``obj``, NESTED functions included: a function leaf contributes
    the leaves of its own closure cells and defaults, recursively -- as :func:`_fn_content_key` walks them.

    The donated-buffer check in :func:`elem_map` needs this depth. An element function passed as
    ``lambda c, la, _k=kernel: ...`` (the chunked tangent scatter does) has ONE top-level leaf, the
    ``kernel`` function; the runtime ``args`` it closes over sit one level down. The check saw no array,
    so a content-hit alias ran a compilation whose parameter buffer an optimizer step had donated:
    "Array has been deleted with shape=float64[1]" in the second of two crux recoveries of one form."""
    if seen is None:
        seen = set()
    out = []
    for leaf in jax.tree_util.tree_leaves(obj):
        if hasattr(leaf, "__code__") and id(leaf) not in seen:
            seen.add(id(leaf))
            try:
                cells = tuple(c.cell_contents for c in (leaf.__closure__ or ()))
            except ValueError:  # an unfilled cell: nothing baked through it yet
                cells = ()
            out.extend(_baked_arrays((cells, leaf.__defaults__ or ()), seen))
        else:
            out.append(leaf)
    return out


def _bake_fingerprint(fn, chunk):
    """Identity of everything a ``jit`` of ``fn`` would BAKE IN: its code object, and the *leaves* of
    its closure cells and default arguments.

    Two element functions with the same fingerprint produce the same jaxpr, so they can share one
    compilation. The leaves are compared **by identity**, which is sound because JAX arrays are
    immutable -- the same array object cannot have become different values. Flattening as a pytree
    rather than fingerprinting the containers is what makes a mutated-in-place ``args`` dict miss:
    its leaves are new objects, so it gets a new key instead of a stale compilation.

    Returns ``(key, pins)``, or ``None`` when the function must not be cached -- an empty cell, or a
    **tracer** among the captures. Tracers are excluded for two reasons: under an enclosing trace the
    inner ``jit`` is inlined and compiles nothing anyway, so caching buys zero; and pinning a tracer
    in a module-level dict would keep it alive past the trace that owns it.
    """
    try:
        captured = tuple(c.cell_contents for c in (fn.__closure__ or ()))
    except ValueError:  # a cell that is not filled yet (recursive closure)
        return None
    # the module-level values the code reads are baked too (see `_globals_token`); by identity here, so
    # a global rebound to a new value or a redefined function is a new key
    baked = (captured, fn.__defaults__ or (), tuple(v for _, v in _globals_read(fn)))
    leaves, treedef = jax.tree_util.tree_flatten(baked)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
        return None
    return (fn.__code__, treedef, tuple(id(leaf) for leaf in leaves), chunk), leaves


def _chunked_scatter(fn, xs, c, out, index):
    """``out.at[index].add(vmap(fn)(*xs))`` in chunks of ``c`` cells, WITHOUT materialising the per-cell
    result: each chunk scatter-adds straight into ``out``.

    When ``c`` does not divide the cell count the LAST chunk is slid back to end at the last cell, and the
    cells it shares with the previous chunk scatter to an out-of-range index that ``mode="drop"`` discards.
    Nothing is padded. Padding used to concatenate a filler tail onto every input -- a full copy of each,
    the index block included: on a 24^3 P1/P1 Navier-Stokes tangent that was 81 MiB of index copies (the
    one-int32-per-raw-triplet scatter map) in the compiled march, for 7 filler cells. The overlap costs at
    most one chunk of element work, which the filler tail cost too.

    Each chunk's element kernel is wrapped in ``jax.checkpoint``: under reverse mode a scan otherwise
    stacks every chunk's residuals, so chunking bounded the FORWARD intermediates but not the
    backward's. With the remat the backward holds one chunk's intermediates at a time."""
    n = xs[0].shape[0]
    nb = -(-n // c)
    if nb * c == n:
        blocks = tuple(x.reshape((nb, c) + x.shape[1:]) for x in xs) + (index.reshape((nb, c) + index.shape[1:]),)

        def body(acc, blk):
            r = jax.vmap(jax.checkpoint(fn))(*blk[:-1])
            return acc.at[blk[-1].reshape(-1)].add(r.reshape(-1).astype(acc.dtype), mode="drop"), None

        return jax.lax.scan(body, out, blocks)[0]

    def body_slid(acc, i):
        start = jnp.minimum(i * c, n - c)  # the last chunk ends at the last cell instead of running past it
        blk = [jax.lax.dynamic_slice_in_dim(x, start, c) for x in xs]
        idx = jax.lax.dynamic_slice_in_dim(index, start, c)
        fresh = (start + jnp.arange(c)) >= i * c  # cells the previous chunk has not already added
        idx = jnp.where(fresh.reshape((c,) + (1,) * (idx.ndim - 1)), idx, out.shape[0])
        r = jax.vmap(jax.checkpoint(fn))(*blk)
        return acc.at[idx.reshape(-1)].add(r.reshape(-1).astype(acc.dtype), mode="drop"), None

    return jax.lax.scan(body_slid, out, jnp.arange(nb))[0]


#: Primitives whose sub-program is analysed in place: ``jit``/``pjit``, ``closed_call``, ``remat``. Any other
#: primitive with a sub-program (a custom derivative rule, ``scan``, ``cond``, ``while``) is taken as a whole:
#: every output depends on every input, which may over-include but never misses a dependency.
_DEP_CALLS = {"jit", "pjit", "closed_call", "core_call", "remat", "checkpoint", "remat2"}


def _jaxpr_input_deps(jaxpr, in_deps):
    """Per output of ``jaxpr`` (a core ``Jaxpr``), the union of the ``in_deps`` sets its value can be reached from."""
    from jax.extend import core as _jc

    env = {}
    for v, d in zip(jaxpr.invars, in_deps):
        env[v] = d
    for v in jaxpr.constvars:
        env[v] = frozenset()

    def read(v):
        return frozenset() if isinstance(v, _jc.Literal) else env.get(v, frozenset())

    for eqn in jaxpr.eqns:
        ins = [read(v) for v in eqn.invars]
        name = eqn.primitive.name
        if name == "stop_gradient":  # no derivative flows through: the output is a constant to the tangent
            outs = [frozenset()] * len(eqn.outvars)
        else:
            sub = eqn.params.get("jaxpr", eqn.params.get("call_jaxpr")) if name in _DEP_CALLS else None
            sub = getattr(sub, "jaxpr", sub)  # a ClosedJaxpr's inner Jaxpr
            if sub is not None and len(sub.invars) == len(ins) and len(sub.outvars) == len(eqn.outvars):
                outs = _jaxpr_input_deps(sub, ins)
            else:
                u = frozenset().union(*ins) if ins else frozenset()
                outs = [u] * len(eqn.outvars)
        for v, d in zip(eqn.outvars, outs):
            env[v] = d
    return [read(v) for v in jaxpr.outvars]


def input_dependencies(fn, *args):
    """The positions of ``args`` the outputs of ``fn(*args)`` can DEPEND ON for a derivative, from a dataflow
    pass over its jaxpr.

    Structural, so it is sound: a position left out cannot change any output (its tangent is zero for every
    value of every input). It may over-include -- it follows variables, not array elements, and takes a
    custom derivative rule, a loop or a branch as depending on all of its inputs -- which costs columns, not
    correctness. ``stop_gradient`` cuts a dependency, as it cuts the derivative.

    The FEM assemblers use it to take an element block's tangent only against the fields its term reads
    (``fem_native._make_jacobian``, ``fem_nonnodal._make_sparse_assembler``): before, every cell block was
    differentiated against every field of the cell and stored their columns as zeros."""
    closed = jax.make_jaxpr(fn)(*args)
    flat = []
    for i, a in enumerate(args):  # one dependency label per argument, whatever its pytree
        flat += [frozenset({i})] * len(jax.tree_util.tree_leaves(a))
    outs = _jaxpr_input_deps(closed.jaxpr, flat)
    return sorted(frozenset().union(*outs)) if outs else []


def elem_map(fn, xs, chunk, *, scatter=None):
    """``vmap(fn)`` over the leading axis, in chunks of ``chunk`` when one is set -- COMPILED.

    ``jax.vmap`` batches, it does not compile. Without an enclosing ``jit`` every batched primitive
    inside ``fn`` executes eagerly and is compiled as its own single-primitive program: assembling
    one 2-D Poisson problem issued **187 such programs, 3.5 s**, of which 187 were under 60 MLIR
    lines. They are keyed on shapes, so a remesh pays the whole bill again -- which is what made an
    AFEM step cost ~4 s. (The chunked branch escaped this only by accident: ``lax.map`` lowers to
    ``scan``, a single primitive.)

    The reason this could not simply be ``jax.jit(jax.vmap(fn))`` is that callers build ``fn`` as a
    fresh lambda per evaluation. ``jax.jit`` keys its cache on the function object, so a fresh lambda
    is a fresh entry: measured, that turned a repeat nonlinear solve from 522 ms into 1233 ms with 9
    recompilations -- trading a 2.5x faster first solve for a 2.4x slower every-solve-after. Hence
    :func:`_bake_fingerprint`: the cache is keyed on what the compilation actually depends on -- the
    code object and the identities of the values baked into it -- so the freshly-built lambda that
    wraps identical captures reuses the identical compiled program.

    The cache is bounded and holds its baked leaves, which both caps memory and keeps the ``id``\\ s
    in the key from being recycled onto different objects while an entry is live.

    Measured cold, one variant per process (running both in one process lets whichever goes second
    inherit the other's warm XLA cache, which is how an earlier comparison flattered itself):

        cold build     4282 -> 2758 ms     remesh (the AFEM step)   4134 -> 2764 ms
        first solve    2745 -> 1739 ms     repeat solve              502 ->  355 ms

    **What this costs.** Rebuilding an identical problem from scratch allocates fresh mesh arrays, so
    the key legitimately misses and that path pays a trace plus a compile where the old eager route
    hit JAX's per-op cache (which keys on shapes): 283 -> 710 ms. shape-keying instead would be faster
    and WRONG -- it would hand a compilation baked with one mesh's coordinates to a different mesh of
    the same size. The honest fix for that case is to stop baking the geometry in at all and pass it
    as an argument, a restructure of how ``fem_native`` builds these closures. Until then the trade is
    net favourable: a build-then-remesh-twice-then-rebuild sequence goes 13.0 s -> 9.1 s.

    The regression the naive ``jax.jit(jax.vmap(fn))`` caused -- repeat solve 522 -> 1233 ms -- does
    not appear; repeats are faster than before the change, not slower.

    **Geometry is now LIFTED, not baked.** Every jax array of at least ``_LIFT_MIN_BYTES`` reachable
    through ``fn``'s closure graph (nested functions, tuples, lists, dicts) is passed to the compiled
    program as an argument (:func:`_lift_plan`), and the program is keyed on the arrays' avals, not
    their values. Baked, those arrays -- connectivity, dof maps, edge signs, coordinates, masks -- were
    held by the traced jaxpr, the lowered module and the executable, and pinned by this cache:
    measured on a 1.29M-tet Nedelec problem, the resident memory after assembly fell from 13.9 GB to
    5.0 GB and the whole run's peak from 22.1 GB to 9.5 GB, bit-identical operator. A same-sized mesh
    now reuses the compiled program. The baked path remains the fallback for a closure the lift cannot
    take (a tracer among the captures, an unfilled cell, nothing large to lift);
    ``JNO_ELEM_MAP_LIFT=0`` forces it everywhere.
    """
    if _LIFT_ENABLED:
        out_l = _elem_map_lifted(fn, xs, chunk, scatter)
        if out_l is not None:
            return out_l
    if scatter is not None:
        # ``scatter=(out, index)``: return ``out.at[index].add(per_cell)`` instead of the per-cell array.
        # Chunked, the per-cell array is never built: stacking it through ``lax.map`` cost one write of the
        # WHOLE (n_cell, n_local) buffer per chunk -- measured ~62 us a chunk, 1.8 ms of a 5.9 ms residual on
        # a 491k-cell mesh, and the reason chunking cost 1.7x over one vmap.
        out, index = scatter
        if chunk is None:
            run = lambda *a: a[-2].at[a[-1].reshape(-1)].add(jax.vmap(fn)(*a[:-2]).reshape(-1).astype(a[-2].dtype))  # noqa: E731
        else:
            c = int(chunk)
            run = lambda *a: _chunked_scatter(fn, a[:-2], c, a[-2], a[-1])  # noqa: E731
        arrays = tuple(xs) + (out, index)
        chunk = ("scatter", chunk)  # part of the compile-cache key: a different program
    elif chunk is None:
        run, arrays = jax.vmap(fn), xs
    else:
        c = int(chunk)
        run, arrays = (lambda *a: jax.lax.map(jax.checkpoint(lambda z: fn(*z)), a, batch_size=c)), xs

    fp = _bake_fingerprint(fn, chunk)
    if fp is None:  # traced or unpinnable: jit anyway (inlined under a trace), just do not cache
        return jax.jit(run)(*arrays)

    key, pins = fp

    # Cache entries are ``(jit_fn, pins, baked)``: ``pins`` guard THIS call's ids against recycling,
    # ``baked`` are the leaves of the build that COMPILED the function -- the arrays actually
    # captured in its closure. The two differ exactly for content-hit ALIASES, and the distinction
    # is what makes the donated-buffer check below possible.
    def _baked_dead(entry):
        return entry[2] is not entry[1] and any(
            isinstance(_l, jax.Array) and _l.is_deleted() for _l in _baked_arrays(entry[2])
        )

    hit = _ELEM_MAP_CACHE.get(key)
    if hit is not None and _baked_dead(hit):
        # An id-keyed ALIAS whose original baked device buffers were DONATED and deleted since (a
        # training loop's optimizer step donates the old parameter buffer). Executing the shared
        # compilation reads a corpse: measured "Array has been deleted with shape=float64[1]" out of
        # a kernel shared across tests. Recompile with this build's live leaves.
        _ELEM_MAP_CACHE.pop(key, None)
        hit = None
    if hit is None:
        # Identity miss. Before compiling, try the CONTENT key: a rebuild of an identical problem
        # bakes fresh objects with identical values, and identical values compile to the identical
        # program. On a hit the id key is inserted as an ALIAS, so every subsequent call from this
        # build fast-paths without touching a digest again. A ``None`` content key (a leaf the
        # tokenizer cannot key by value) falls through to compile -- a miss is safe, a wrong hit
        # would be a wrong operator.
        ckey = _fn_content_key(fn, chunk)
        chit = None
        if ckey is not None:
            chit = _ELEM_MAP_CONTENT.get(ckey)
            if chit is not None and any(isinstance(_l, jax.Array) and _l.is_deleted() for _l in _baked_arrays(chit[2])):
                # Same corpse check for the content table (its entries keep the ORIGINAL build's
                # leaves as ``baked``, which are exactly the compiled closure's buffers).
                del _ELEM_MAP_CONTENT[ckey]
                _ELEM_MAP_STATS["content_bail"]["<deleted-buffer>"] = (
                    _ELEM_MAP_STATS["content_bail"].get("<deleted-buffer>", 0) + 1
                )
                chit = None
        if chit is not None:
            _ELEM_MAP_STATS["content_hits"] += 1
            _ELEM_MAP_CONTENT.move_to_end(ckey)
            # Share the COMPILED program but pin THIS call's leaves: the id key contains this build's
            # object ids, and the entry's pins are what stop those ids from being recycled onto
            # different objects after a GC. ``baked`` stays the ORIGINAL build's leaves -- the
            # closure's actual buffers -- so the liveness checks above test the right arrays.
            hit = (chit[0], pins, chit[2])
        else:
            _ELEM_MAP_STATS["misses"] += 1
            hit = (jax.jit(run), pins, pins)
            if ckey is not None:
                _ELEM_MAP_CONTENT[ckey] = hit
                while len(_ELEM_MAP_CONTENT) > _ELEM_MAP_CONTENT_MAX:
                    _ELEM_MAP_CONTENT.popitem(last=False)
        _ELEM_MAP_CACHE[key] = hit
        if len(_ELEM_MAP_CACHE) > _ELEM_MAP_CACHE_MAX:
            _ELEM_MAP_CACHE.popitem(last=False)
    else:
        _ELEM_MAP_STATS["id_hits"] += 1
        _ELEM_MAP_CACHE.move_to_end(key)
    return hit[0](*arrays)


def sum_duplicate_triplets(A, nse: int | None = None):
    """Collapse duplicate ``(row, col)`` triplets in an assembled BCOO. Exact, and a large win.

    The assemblers append one triplet block **per additive weak-form term** and never pre-sum, and on
    top of that every interior DOF pair receives a contribution from each element sharing it — for P1
    tets that is ~20 elements. BCOO sums the duplicates lazily on every ``@``, so results were always
    correct; they just cost ~19x the work, invisibly, on every one of a Krylov solve's hundreds of
    matvecs.

    Measured on a real 3-D Poisson (P1 tets), stored vs unique triplets, and the redundancy GROWS
    with the mesh::

        h=0.30   21882 -> 1311  (16.7x)   0.33 -> 0.02 MiB   matvec 3.5x faster
        h=0.20   47176 -> 2567  (18.4x)   0.72 -> 0.04 MiB   matvec 5.6x faster
        h=0.16   96473 -> 4999  (19.3x)   1.47 -> 0.08 MiB   matvec 5.7x faster

    Operator unchanged to 2.2e-15. The one-time sort amortises immediately against the matvec count.

    **This changes the sparsity PATTERN, not only the storage.** ``BCOO.sum_duplicates`` defaults to
    ``remove_zeros=True``, and on a Dirichlet-constrained operator that is the larger of the two
    effects: symmetric elimination and mass row/column zeroing leave whole rows of numerically-zero
    triplets behind. On a 3-D transient heat block (341 dofs, h=0.16) the mass goes 18240 stored ->
    3841 unique-with-zeros -> **753** actually nonzero, and the operator 54992 -> 3841 -> 1025. So the
    output is the true nonzero pattern, not a re-indexed copy of the input one.

    That is safe for every current consumer, and was checked rather than assumed: ``matrix_diagonal``
    scatter-adds only on-diagonal triplets, so a *dropped* zero and a *stored* zero give the same
    diagonal; ``jacobi`` guards with ``where(|d| > 1e-30, d, 1.0)`` and documents leaving those rows
    unscaled; the AMG/AMS CSR conversions only see a sparser graph. Solutions were compared before and
    after across steady 3-D, forced 2-D transient with inhomogeneous Dirichlet, 1-D steady and 1-D
    transient: max relative change 1.4e-15. A consumer that needs the *structural* pattern (an entry
    that is zero now but nonzero at another parameter value) must not read it off a compressed
    operator.

    **Concrete operators only.** ``sum_duplicates`` needs a static ``nse`` under ``jit``, and the
    unique count is data-dependent, so a traced/parametric assembly is returned untouched (correct,
    just uncompressed). The sparsity pattern is fixed by mesh and terms, so threading a precomputed
    ``nse`` through the parametric path is a worthwhile follow-up rather than a limitation in
    principle. Note ``sparse_lu_solve`` already calls ``sum_duplicates(nse=A.nse)`` — that sorts but
    deliberately keeps the *unshrunk* count, so it gets none of this compression.
    """
    if not hasattr(A, "indices"):
        return A
    if nse is not None:
        return _sum_duplicates_static(A, nse=int(nse))
    try:
        return A.sum_duplicates(remove_zeros=False)  # nse inferred -> concrete indices; a stored 0 keeps its derivative
    except Exception:  # noqa: BLE001 — traced operator: leave it alone rather than fail the assembly
        return A


@partial(jax.jit, static_argnames=("nse",))
def _sum_duplicates_static(A, *, nse: int):
    """``sum_duplicates`` at a STATIC count, as one compiled program.

    ``BCOO.sum_duplicates`` is a sort plus segment work, and run uncompiled each of those primitives
    becomes its own XLA module. The non-nodal assembler calls this from inside its re-assembly, which
    is not itself jitted, so a Morley build spent **~1150 ms across 41 programs** here -- more than the
    element kernels it was compressing. The 2-D Lagrange path never showed it because that route uses
    :func:`compress_eager` instead.

    ``nse`` is static and the operator arrives as an argument, so ``jax.jit`` keys this on shapes
    natively -- no cache-key machinery, and under the parametric/per-step traces that call it, the jit
    simply inlines.

    ``remove_zeros=False`` is deliberate and load-bearing. With removal on, the surviving count is
    data-dependent, so ``sum_duplicates`` pads the result out to ``nse`` using OUT-OF-BOUND indices
    ``(shape[0], shape[1])``. BCOO's own matvec ignores those, but jNO hands operators to consumers
    that read the triplets directly -- the AMG/AMS CSR conversion would build a row ``n`` that does not
    exist. Off, the output is exactly the unique-pair set with every index in bounds: purely
    structural, data-independent, and identical for every parameter value the assembler is traced at.
    """
    return A.sum_duplicates(nse=nse, remove_zeros=False)


def unique_triplet_count(indices) -> int:
    """Host-side count of distinct ``(row, col)`` pairs -- the exact ``nse`` for the static path above.

    Exactness is a correctness requirement, not an optimisation: ``sum_duplicates`` *drops* entries
    when the requested ``nse`` is too small, which is a silently wrong operator rather than a slower
    one. Computed with ``np.unique`` over the concrete index array the assembler is about to close
    over, so the count and the pattern come from the same source and cannot drift apart.

    Raises on a traced index array rather than guessing. Every caller builds its pattern from
    host-static mesh connectivity, so a tracer here means that invariant broke, and the caller must
    fall back to the uncompressed path rather than ship a wrong count."""
    plan = compress_plan(indices)
    return 0 if plan is None else int(plan[2])


def _collapse_coo(arr):
    """Collapse duplicate ``(row, col)`` triplets host-side, returning ``(idx, inverse32, nse)``.

    Bit-identical to ``np.unique(rows * stride + cols, return_inverse=True)`` -- same ascending
    lexicographic order of the unique pairs, same inverse -- but with roughly a third of the peak
    scratch. ``np.unique`` allocates an ``intp`` argsort permutation, a sorted int64 copy AND an
    int64 inverse on top of the int64 key, and the caller's ``astype(np.int64)`` of both index
    columns adds two more full-length arrays before the key even exists; on a 3-D operator that is
    ~65 bytes of transient per RAW triplet to produce a 4-byte-per-triplet inverse. Here only the
    key, its permutation and the sorted copy are ever int64-sized, the ranks and the inverse are
    written as int32 directly, and the key is dropped as soon as the sorted copy exists.

    Pure host numpy on index metadata -- nothing here is traced or differentiated.
    """
    rows = arr[:, 0]
    cols = arr[:, 1]
    if cols.dtype.kind not in "iu":  # a non-integer pattern would break the in-place `key += cols`
        cols = cols.astype(np.int64)
    stride = int(cols.max()) + 1
    key = rows.astype(np.int64)
    key *= stride
    key += cols
    order = np.argsort(key, kind="stable")
    skey = key[order]
    del key
    n = skey.shape[0]
    flag = np.empty(n, bool)
    flag[0] = True
    np.not_equal(skey[1:], skey[:-1], out=flag[1:])
    ranks = np.cumsum(flag, dtype=np.int32)
    ranks -= 1
    uniq = skey[flag]
    del skey, flag
    inv32 = np.empty(n, np.int32)
    inv32[order] = ranks
    del order, ranks
    idx = np.empty((uniq.shape[0], 2), np.int32)
    idx[:, 0] = uniq // stride
    idx[:, 1] = uniq % stride
    return idx, inv32, int(uniq.shape[0])


def compress_plan(indices):
    """Host-side compression plan ``(unique_indices, inverse, nse)``, or ``None`` for an empty pattern.

    The pattern is fixed by mesh and terms, so the *same* duplicate-collapse happens on every call.
    Deciding it once host-side turns the in-trace work from a sort into a scatter-add:
    ``segment_sum(data, inverse)`` is ``O(nnz)`` where ``sum_duplicates`` is ``O(nnz log nnz)``, and it
    compiles to no sort at all. That matters because the traced assemblers re-run per Newton step, per
    timestep and per parameter value -- measured on an 18k-DOF 3-D nonlinear problem, paying the sort
    on every call cost more in assembly than the compression saved in matvecs.

    Keys are flattened to a single ``int64`` (``row * (max_col + 1) + col``) rather than sorted
    lexicographically as an ``(nnz, 2)`` array: ``np.unique(..., axis=0)`` builds a structured view and
    is ~2x slower on a 3M-triplet pattern.

    Raises on a traced index array rather than guessing. Every caller builds its pattern from
    host-static mesh connectivity, so a tracer here means that invariant broke, and the caller must
    fall back to the uncompressed path rather than ship a wrong count.

    **Memoized on the pattern's CONTENT** (:data:`_PLAN_CACHE`). The sentence at the top of this
    docstring -- the pattern is fixed by mesh and terms -- is also true *across builds*, and it was
    being ignored: rebuilding the same problem on the same mesh recomputed an identical plan. Measured
    on 3-D Poisson at 27,833 nodes, that was **0.68 s of a 1.5 s build, 45%**, and this path is
    entered two to three times per build (here, the Dirichlet-row wrapper, and again inside
    :func:`compress_eager` on the augmented pattern).

    Content-keyed rather than keyed on the identity of the arrays the pattern was derived from, which
    is the safer of the two: identical content provably yields an identical plan, and a **remeshed
    domain changes the content and simply misses**, so no staleness is possible. Identity-keying would
    have needed the mesh threaded into the key and a test to prove an adaptive remesh invalidates it.
    The hash is not free but it is not close to the cost either -- measured at the 9.5M-triplet size,
    ``blake2b`` 60 ms against the 800 ms ``np.unique`` it skips, i.e. **7.5%**."""
    arr = np.asarray(indices)  # raises on a tracer -- deliberately not caught
    if arr.size == 0 or arr.shape[0] == 0:
        return None
    digest = _hashlib.blake2b(memoryview(np.ascontiguousarray(arr)).cast("B"), digest_size=16).digest()
    key = (digest, arr.shape, arr.dtype.str)
    hit = _PLAN_CACHE.get(key)
    if hit is not None:
        _PLAN_CACHE.move_to_end(key)
        return hit
    # int32 inverse: it is one entry per RAW triplet, so on a large 3-D operator it is the biggest
    # array the plan holds -- halving it against numpy's int64 default is worth the cast, and
    # `_collapse_coo` writes it at that width instead of casting an int64 one down afterwards.
    # NUMPY, not jnp. This plan is pure host data -- it comes from mesh connectivity -- and it is kept
    # in a module-level cache. Building it with `jnp.asarray` while inside a trace produced trace-bound
    # arrays, cached them, and handed them back to a later trace: JAX raised UnexpectedTracerError from
    # a staggered sweep, which builds its Jacobian wrapper inside a `while_body`. `apply_compress_plan`
    # feeds these straight to `segment_sum` and the BCOO constructor, both of which take numpy, so
    # nothing downstream needs the conversion -- it only ever created the hazard.
    plan = _collapse_coo(arr)
    entry_bytes = plan[0].nbytes + plan[1].nbytes
    if entry_bytes <= _PLAN_CACHE_MAX_BYTES:  # an oversized plan is returned but never cached
        _PLAN_CACHE[key] = plan
        while len(_PLAN_CACHE) > _PLAN_CACHE_MAX or (
            len(_PLAN_CACHE) > 1 and sum(p[0].nbytes + p[1].nbytes for p in _PLAN_CACHE.values()) > _PLAN_CACHE_MAX_BYTES
        ):
            _PLAN_CACHE.popitem(last=False)
    return plan


#: Raw triplets per batch in :func:`compress_plan_blocks`: ~24 bytes each of transient (an int64 key, the
#: sort scratch of one batch), so ~200 MB whatever the mesh size.
_PLAN_BATCH = 8 << 20


def _block_len(blk) -> int:
    kind, r, c = blk
    return int(r.shape[0]) * int(r.shape[1]) * int(c.shape[1]) if kind == "outer" else int(r.shape[0])


def _block_keys(blk, stride: int, batch: int):
    """The int64 keys ``row * stride + col`` of one block, in its raw (flattened) order, ``batch`` at a time."""
    kind, r, c = blk
    if kind == "flat":
        for s in range(0, r.shape[0], batch):
            k = r[s : s + batch].astype(np.int64)
            k *= stride
            k += c[s : s + batch]
            yield k
        return
    per = max(1, int(r.shape[1]) * int(c.shape[1]))
    cells = max(1, batch // per)
    for s in range(0, r.shape[0], cells):
        k = r[s : s + cells, :, None].astype(np.int64) * stride + c[s : s + cells, None, :]
        yield k.reshape(-1)


def compress_plan_blocks(blocks):
    """:func:`compress_plan` of a pattern given as BLOCKS, without ever materialising the raw triplets.

    ``blocks`` lists, in raw order, ``("outer", rows, cols)`` -- per cell, every ``rows[e, a]`` against every
    ``cols[e, b]``, flattened in ``(e, a, b)`` order: an element block -- or ``("flat", rows, cols)``, plain
    triplets. Returns the same ``(idx, inverse32, nse)`` as ``compress_plan`` of the concatenated triplets,
    bit for bit: the sorted unique keys are built a batch at a time, and the inverse is a ``searchsorted``
    of each batch into them, written straight into the int32 array that is the plan's only per-triplet
    output. The raw pattern of a 3-D P1 vector problem is ~280 triplets per DOF, and building it whole --
    rows, columns, their stack, a host copy, an int64 key, its argsort and sorted copy -- was ~43 bytes
    each: 18 GB of host memory at 1.5M DOFs, the build's peak. Here the transient is one batch.

    Memoized like :func:`compress_plan`, on the blocks' content."""
    blocks = [(k, np.ascontiguousarray(r, dtype=np.int32), np.ascontiguousarray(c, dtype=np.int32)) for k, r, c in blocks]
    total = sum(_block_len(b) for b in blocks)
    if total == 0:
        return None
    h = _hashlib.blake2b(digest_size=16)
    for kind, r, c in blocks:
        h.update(kind.encode())
        h.update(np.asarray(r.shape + c.shape, np.int64).tobytes())
        h.update(memoryview(r).cast("B"))
        h.update(memoryview(c).cast("B"))
    key = ("blocks", h.digest(), total)
    hit = _PLAN_CACHE.get(key)
    if hit is not None:
        _PLAN_CACHE.move_to_end(key)
        return hit
    stride = max(int(c.max()) for _k, r, c in blocks if r.size and c.size) + 1
    uniq = np.zeros(0, np.int64)
    pending, n_pending = [], 0
    for b in blocks:
        for k in _block_keys(b, stride, _PLAN_BATCH):
            u = unique_values(k)
            pending.append(u)
            n_pending += u.shape[0]
            # merge when the pending uniques outgrow what is merged: amortised O(nse log nse), bounded memory
            if n_pending > max(_PLAN_BATCH, uniq.shape[0]):
                uniq = unique_values(np.concatenate([uniq, *pending]))
                pending, n_pending = [], 0
    if pending:
        uniq = unique_values(np.concatenate([uniq, *pending]))
    del pending
    inv32 = np.empty(total, np.int32)
    off = 0
    for b in blocks:
        for k in _block_keys(b, stride, _PLAN_BATCH):
            inv32[off : off + k.shape[0]] = np.searchsorted(uniq, k)
            off += k.shape[0]
    idx = np.empty((uniq.shape[0], 2), np.int32)
    idx[:, 0] = uniq // stride
    idx[:, 1] = uniq % stride
    plan = (idx, inv32, int(uniq.shape[0]))
    if plan[0].nbytes + plan[1].nbytes <= _PLAN_CACHE_MAX_BYTES:
        _PLAN_CACHE[key] = plan
        while len(_PLAN_CACHE) > _PLAN_CACHE_MAX or (
            len(_PLAN_CACHE) > 1 and sum(p[0].nbytes + p[1].nbytes for p in _PLAN_CACHE.values()) > _PLAN_CACHE_MAX_BYTES
        ):
            _PLAN_CACHE.popitem(last=False)
    return plan


def raw_pattern_from_blocks(blocks):
    """The raw ``(n, 2)`` int32 triplet array the blocks stand for -- the uncompressed fallback only.

    ``jnp``, so it also takes a TRACED block (a contact gap table inside a compiled march), which is exactly
    when the host plan cannot be built and this fallback runs."""
    rows, cols = [], []
    for kind, r, c in blocks:
        r, c = jnp.asarray(r).astype(jnp.int32), jnp.asarray(c).astype(jnp.int32)
        if kind == "outer":
            sh = (r.shape[0], r.shape[1], c.shape[1])
            rows.append(jnp.broadcast_to(r[:, :, None], sh).reshape(-1))
            cols.append(jnp.broadcast_to(c[:, None, :], sh).reshape(-1))
        else:
            rows.append(r.reshape(-1))
            cols.append(c.reshape(-1))
    return jnp.stack([jnp.concatenate(rows), jnp.concatenate(cols)], axis=1)


def compress_eager(A):
    """Collapse duplicates in a CONCRETE operator without an on-device sort.

    ``sum_duplicates`` sorts the triplet axis on the device, and on a large operator that workspace
    costs more than the compression saves. Measured on a 3-D transient heat block (18k DOFs, 6.27M raw
    triplets): the operator fell 95.6 -> 5.9 MiB but PEAK memory rose 500 -> 666 MiB. The stored
    operator got 16x smaller and the machine could fit a smaller problem -- the opposite of the point.

    The pattern is host data, so the collapse can be decided in numpy and applied on device as an
    ``O(nnz)`` ``segment_sum``: no device sort, no workspace spike. Explicit zeros are still dropped,
    but the check runs on the ALREADY-COMPRESSED values, which are ~16x smaller than the raw triplets,
    so it is a cheap transfer rather than a full round trip.

    An operator that arrives with ``unique_indices`` and ``indices_sorted`` both set skips the plan
    entirely -- the flags are set only by paths that guarantee them (the planned assemblers, and this
    function). Recomputing a plan for one is a no-op that the cache then PINS: measured on a 275k-tet
    complex build, ~70 MB of no-op inverse per leg. The explicit-zero drop still runs, because the
    planned path emits canonical patterns WITH zero slots (a term whose Re or Im leg vanishes keeps
    its pattern) -- on the same build the legs arrived 2.9M stored, 1.4M of them zero.

    Falls back to the sorting path for anything non-concrete -- correctness never depends on this."""
    if not hasattr(A, "indices"):
        return A
    if getattr(A, "unique_indices", False) and getattr(A, "indices_sorted", False):
        try:
            keep = np.asarray(jnp.abs(A.data) > 0.0)
            if bool(keep.all()):
                return A
            sel = jnp.asarray(np.flatnonzero(keep))
            return jsparse.BCOO((A.data[sel], A.indices[sel]), shape=A.shape, indices_sorted=True, unique_indices=True)
        except Exception:  # noqa: BLE001 -- traced data: keep the canonical operator as-is
            return A
    try:
        plan = compress_plan(A.indices)
    except Exception:  # noqa: BLE001 -- traced operator: no host plan available
        return sum_duplicate_triplets(A)
    if plan is None:
        return A
    idx, inverse, nse = plan
    data = jax.ops.segment_sum(A.data, inverse, num_segments=nse)
    keep = np.asarray(jnp.abs(data) > 0.0)  # concrete and already compressed -> cheap
    if not bool(keep.all()):
        sel = jnp.asarray(np.flatnonzero(keep))
        data, idx = data[sel], idx[sel]
    return jsparse.BCOO((data, idx), shape=A.shape, indices_sorted=True, unique_indices=True)


def apply_compress_plan(data, plan, shape):
    """Build the compressed BCOO from raw triplet ``data`` and a :func:`compress_plan`.

    Works under trace (no data-dependent shapes) and is exact: every raw triplet is added into its
    unique slot exactly once, which is the same accumulation ``sum_duplicates`` performs and the same
    one BCOO performs lazily on each matvec."""
    idx, inverse, nse = plan
    return jsparse.BCOO((jax.ops.segment_sum(data, inverse, num_segments=nse), idx), shape=shape)


def bcoo_set_dirichlet_rows(A, dofs):
    """``A.at[dofs, :].set(0).at[dofs, dofs].set(1)`` for a BCOO ``A`` — row-replacement (identity row,
    **columns kept**), the matrix-level analogue of a row-replacement residual.

    Retained only for the paths still on row replacement (the second-order-in-time augmented block and
    the transient stepper); everything on the steady residual path uses
    :func:`bcoo_eliminate_dirichlet`, which is symmetric. Keeping the two apart is deliberate: a
    residual and its tangent must agree on which convention they use, and mixing them silently breaks
    Newton rather than erroring."""
    return bcoo_set_unit_diag(bcoo_zero_rows(A, dofs), dofs)


def bcoo_eliminate_dirichlet(A, dofs):
    """Symmetric Dirichlet elimination of a BCOO tangent: zero the constrained rows **and columns**,
    then set a unit diagonal.

    The matrix-level companion of :func:`~jno.utils.solver.fem_1d._apply_dirichlet_projected` — that
    residual evaluates the free form at the projected point ``P(u)``, whose derivative is
    ``M·J·M + (I−M)``, and this is exactly that. It replaced a row-only version, which left the
    constrained columns populated and so made the tangent non-symmetric even for a symmetric operator:
    jNO tests symmetry *bitwise* (see ``linear._matrix_structure``), so every Dirichlet nonlinear
    problem was factored as a general LU instead of LDLᵀ.

    Both maskers keep the index array and only zero ``A.data``, so the sparsity pattern is unchanged —
    which is why the static ``compress_plan`` machinery around this needs no rework."""
    return bcoo_set_unit_diag(bcoo_zero_rows_cols(A, dofs), dofs)


# ---------------------------------------------------------------------------
# Operator / state reduction and prolongation
# ---------------------------------------------------------------------------


_log = get_logger()


def _is_selection(P):
    """True iff BCOO ``P`` has exactly one nonzero per full row — a periodic *selection* (each secondary
    DOF equals a single main), for which the remap-sum reduction is exact. A **nonconforming** tie
    builds an *interpolation* ``P`` (several weighted mains per secondary row), which needs a genuine
    ``P^T M P`` (the dense fallback). ``P.indices`` is static (built from connectivity), so this is a
    trace-time constant even when ``reduce_matrix`` runs inside a jitted ``operator_fn``."""
    if not hasattr(P, "indices"):
        return False
    rows = np.asarray(P.indices[:, 0])
    n = int(P.shape[0])
    return rows.shape[0] == n and int(np.bincount(rows, minlength=n).max()) == 1


def _selection_maps(P, dtype):
    """For a periodic selection ``P`` (BCOO, one nonzero per full row), return ``(main, pval)``:
    ``main[i]`` = the reduced DOF that full DOF ``i`` maps to; ``pval[i]`` = the tie coefficient
    (``1``, or ``-1`` for an antiperiodic tie)."""
    main = jnp.zeros(P.shape[0], P.indices.dtype).at[P.indices[:, 0]].set(P.indices[:, 1])
    pval = jnp.zeros(P.shape[0], dtype).at[P.indices[:, 0]].set(jnp.asarray(P.data, dtype))
    return main, pval


def _remap_bcoo(mat, m_row, p_row, m_col, p_col, shape):
    """Sparse Galerkin remap: send each BCOO triplet ``(r, c, v)`` of ``mat`` to
    ``(m_row[r], m_col[c], v·p_row[r]·p_col[c])`` and let BCOO sum duplicates. This is exactly
    ``P_row^T mat P_col`` for selection matrices, in ``O(nnz(mat))`` and **without** ever forming a
    dense ``n_full × n_full`` intermediate (``nnz`` is static = ``nnz(mat)`` → ``jit``-safe)."""
    r, c = mat.indices[:, 0], mat.indices[:, 1]
    ridx = jnp.stack([m_row[r], m_col[c]], axis=1)
    rdata = mat.data * p_row[r] * p_col[c]
    return jsparse.BCOO((rdata, ridx), shape=shape)


def _remap_bcoo_weighted(mat, P, conj=False):
    """Sparse Galerkin reduction ``P^T mat P`` (or ``P^H mat P`` when ``conj``) for an *interpolation*
    (nonconforming) periodic ``P``
    -- a few mains per secondary, weighted. Generalises :func:`_remap_bcoo` (one main, weight 1) by
    spreading each ``mat`` triplet ``(r, c, v)`` across the ``D x D`` main pairs of its row and
    column with the interpolation weights: ``v -> v · w_r[a] · w_c[b]`` at ``(main_r[a], main_c[b])``.
    Stays sparse (no dense ``n_full × n_full`` intermediate); ``D = max mains/secondary`` (small: the
    nodes of a main facet). Returns ``None`` if ``P``'s indices are not concrete (built under trace),
    so the caller falls back to the dense product -- the nonconforming reduction is built eagerly."""
    # Only P's PATTERN must be concrete: it decides the output pattern, host-side. Its VALUES enter as
    # gathered products, so they may be traced -- a slip P rebuilt per solve from runtime coordinates
    # (`slip_runtime`) has static indices and traced data, and must not fall back to the dense product.
    try:
        pidx = np.asarray(P.indices)  # concrete only; a tracer raises
    except Exception:
        return None
    pdat = jnp.asarray(P.data)
    n_full, n_red = int(mat.shape[0]), int(P.shape[1])
    rows, cols = pidx[:, 0], pidx[:, 1]
    order = np.argsort(rows, kind="stable")
    rows, cols = rows[order], cols[order]
    if len(rows) == 0:
        return jsparse.BCOO((jnp.zeros(0), jnp.zeros((0, 2), jnp.int32)), shape=(n_red, n_red))
    is_new = np.concatenate([[True], rows[1:] != rows[:-1]])
    slot = np.arange(len(rows)) - np.maximum.accumulate(np.where(is_new, np.arange(len(rows)), 0))
    D = int(slot.max()) + 1
    main = np.zeros((n_full, D), np.int64)
    main[rows, slot] = cols
    # position of each (row, slot) entry in P.data; the extra last slot of `pdat_z` is the zero weight
    epos = np.full((n_full, D), pdat.shape[0], np.int64)
    epos[rows, slot] = order
    pdat_z = jnp.concatenate([pdat, jnp.zeros((1,), pdat.dtype)])
    deg = np.bincount(rows, minlength=n_full)  # entries of P per full DOF (1 almost everywhere)

    # Expand each mat triplet (r, c, v) over the REAL (a, b) pairs of its row and column only.
    #
    # The dense form -- broadcasting every triplet to D x D and letting the zero-weight slots cancel --
    # allocates nnz * D^2 regardless of how sparse P actually is. For a near-selection P (a slip
    # elimination: one entry per row except at constrained nodes) that is ~9x more memory than the
    # result needs, and it is what put a 37k-DOF solve into RESOURCE_EXHAUSTED on an 8 GB card while
    # trying to allocate 1.05 GiB. P's pattern is host-static, so the real pair list is known here:
    # build it once on the host and keep the traced work to one gather and one multiply.
    try:
        r_h = np.asarray(mat.indices[:, 0])
        c_h = np.asarray(mat.indices[:, 1])
    except Exception:  # noqa: BLE001 -- the assembler could not hoist this pattern, so it is a tracer.
        # Fall back to the dense D x D broadcast, which needs no concrete indices. It costs nnz*D^2
        # (the memory this branch exists to avoid), but it is correct, and duplicates are left in place
        # exactly as `_remap_bcoo` leaves them -- fine for a matvec, and the only option under trace.
        mj, wj = jnp.asarray(main), pdat_z[jnp.asarray(epos)]
        r, c, v = mat.indices[:, 0], mat.indices[:, 1], mat.data
        mr, wr, mc, wc = mj[r], wj[r], mj[c], wj[c]
        if conj:
            wr = jnp.conj(wr)
        nnz = r.shape[0]
        a = jnp.broadcast_to(mr[:, :, None], (nnz, D, D)).reshape(-1)
        b = jnp.broadcast_to(mc[:, None, :], (nnz, D, D)).reshape(-1)
        dd = (v[:, None, None] * wr[:, :, None] * wc[:, None, :]).reshape(-1)
        return jsparse.BCOO((dd, jnp.stack([a, b], axis=1).astype(mat.indices.dtype)), shape=(n_red, n_red))
    dr, dc = deg[r_h], deg[c_h]
    counts = dr * dc
    total = int(counts.sum())
    src = np.repeat(np.arange(len(r_h), dtype=np.int64), counts)  # which triplet each output came from
    off = np.concatenate([[0], np.cumsum(counts)[:-1]])
    pos = np.arange(total, dtype=np.int64) - np.repeat(off, counts)  # index within this triplet's block
    ai = pos // np.repeat(dc, counts)  # slot in the row's P entries
    bi = pos % np.repeat(dc, counts)  # slot in the column's P entries
    out_r = main[r_h[src], ai]
    out_c = main[c_h[src], bi]
    w_row = pdat_z[jnp.asarray(epos[r_h[src], ai])]
    if conj:  # P^H mat P conjugates the row (left) weights
        w_row = jnp.conj(w_row)
    w_prod = w_row * pdat_z[jnp.asarray(epos[c_h[src], bi])]

    data = mat.data[jnp.asarray(src)] * w_prod
    idx = jnp.asarray(np.stack([out_r, out_c], axis=1)).astype(mat.indices.dtype)
    # `sum_duplicates()` decides `nse` from the DATA, so under trace it has no concrete count and the
    # result poisons anything downstream that needs one -- `sparse_lu_solve` raised
    # ConcretizationTypeError on the reduced tangent inside a jitted Newton. The output pattern is a
    # pure function of `mat`'s pattern and `P`'s, both host-static, so compress it host-side instead.
    plan = compress_plan(np.stack([out_r, out_c], axis=1))
    if plan is None:
        return jsparse.BCOO((data, idx), shape=(n_red, n_red))
    return apply_compress_plan(data, plan, (n_red, n_red))


def reduce_matrix(P, mat, is_selection=None, conj=False):
    """Galerkin reduction ``P^T mat P`` (or the Hermitian ``P^H mat P`` when ``conj`` — for a complex
    Bloch/quasi-periodic ``P``, where the left factor must be conjugated).

    When ``mat`` is BCOO and ``P`` is a BCOO *selection* (conforming/structured tie, one main per
    secondary — e.g. the doubly-periodic PEB) the reduction remaps ``mat``'s triplets to their main
    indices: it stays sparse and never materialises the dense ``n_full × n_full`` matrix (``O(nnz)``;
    the reduction is otherwise the dominant memory peak of a periodic solve). An *interpolation* ``P``
    (nonconforming tie) or a dense ``P``/``mat`` (1D path) falls back to the exact dense ``P^T mat P``.

    ``is_selection`` (whether ``P`` is a one-main-per-secondary selection) is passed precomputed by the
    periodic builders so the reduction never inspects ``P.indices`` at run time — that matters because
    a parametric ``operator_fn`` reduces inside a jitted ``scan`` where ``P.indices`` is a tracer. When
    ``None`` (a direct/eager call) it is computed once here."""
    if is_selection is None:
        is_selection = _is_selection(P)

    def _dt(x):
        # Read the dtype OFF the object. ``np.asarray(x).dtype`` would materialise it, which throws
        # TracerArrayConversionError when ``P`` is traced -- and ``P`` IS traced whenever the basis is
        # differentiated through (``jax.grad`` w.r.t. a Galerkin/POD basis, the learned-basis case).
        # numpy, jnp, BCOO and tracers all carry ``.dtype`` directly, so no sniffing is needed. NB a
        # ``hasattr(x, "data")`` test does NOT identify a BCOO: a numpy array has ``.data`` too (a
        # memoryview, which has no ``.dtype``), so that route crashed on a plain numpy ``P``.
        return x.dtype if hasattr(x, "dtype") else np.asarray(x).dtype

    pdtype = np.result_type(_dt(P), _dt(mat))
    if hasattr(mat, "indices") and is_selection:
        main, pval = _selection_maps(P, pdtype)
        prow = jnp.conj(pval) if conj else pval  # P^H remap conjugates the row (left) factor
        return _remap_bcoo(mat, main, prow, main, pval, (int(P.shape[1]), int(P.shape[1])))
    if hasattr(mat, "indices") and hasattr(P, "indices"):
        # nonconforming (interpolation) tie: weighted triplet-remap, stays sparse (falls back to the
        # dense product below only if P was built under trace, which the nonconforming path never is)
        remapped = _remap_bcoo_weighted(mat, P, conj=conj)
        if remapped is not None:
            return remapped
    mat = mat.todense() if hasattr(mat, "todense") else mat
    Pd = jnp.asarray(P.todense() if hasattr(P, "todense") else P, pdtype)
    left = jnp.conj(Pd).T if conj else Pd.T
    return left @ jnp.asarray(mat, pdtype) @ Pd


def reduce_vector(P, vec, conj=False):
    """Reduce a full-space load/bias vector via ``P^T vec`` (or ``P^H vec`` when ``conj``)."""
    Pd = P if hasattr(P, "todense") else jnp.asarray(P)
    left = (jnp.conj(Pd).T if conj else Pd.T) if not hasattr(Pd, "indices") else None
    if left is not None:
        return left @ jnp.asarray(vec, Pd.dtype).reshape(-1)
    Pc = jsparse.BCOO((jnp.conj(Pd.data), Pd.indices), shape=Pd.shape) if conj else Pd
    return Pc.T @ jnp.asarray(vec, Pc.dtype).reshape(-1)


def restrict_state(P, state_full, kept_nodes, vec: int = 1):
    """Restrict a full initial state to the reduced main DOFs.

    For a consistent periodic initial condition (matching values on opposite
    faces) gathering the kept-node entries is exact and avoids the doubling
    that ``P^T`` would introduce on main nodes.

    ``kept_nodes=None`` means ``P`` is a **Galerkin basis** (``fem.solve(basis=...)``) rather than a
    main/secondary selection: its columns are not a subset of the full DOFs, so there is nothing to
    gather and the restriction is the projection ``P^T state``. For an orthonormal ``P`` that is the
    best approximation of the state within the span, which is exactly what the reduced solve wants.
    """
    state_full = jnp.asarray(state_full).reshape(-1)
    if kept_nodes is None:
        Pd = P if hasattr(P, "todense") else jnp.asarray(P)
        return Pd.T @ jnp.asarray(state_full, Pd.dtype)
    kept = np.asarray(kept_nodes, dtype=int)
    if vec == 1:
        return state_full[jnp.asarray(kept)]
    dof = (kept[:, None] * vec + np.arange(vec)[None, :]).reshape(-1)
    return state_full[jnp.asarray(dof)]


def prolong(P, reduced):
    """Map reduced DOFs back to the full space: ``u_full = P @ u_red``.

    Accepts a single ``(n_red,)`` vector or a batched ``(..., n_red)`` array
    (e.g. a Diffrax ``solution.ys`` trajectory of shape ``(T, n_red)``).
    """
    P = P if hasattr(P, "todense") else jnp.asarray(P)  # keep a BCOO P sparse
    reduced = jnp.asarray(reduced, P.dtype)
    if reduced.ndim == 1:
        return P @ reduced
    # (..., n_red) @ (n_red, n_full) -> (..., n_full)
    return reduced @ P.T


# ---------------------------------------------------------------------------
# Periodic reduction over a (possibly multifield) block.  A `periodic` dict is
# either single-field (legacy `{"P", "kept_nodes", "vec"}`) or multifield
# (`{"blocks": [{"P", "kept", "vec"}, ...], "off_full": [...], "off_red": [...]}`).
# The Galerkin reduction of a blocked operator decomposes per field-pair,
# `reduced[i,j] = P_i^T M[i,j] P_j`, so we NEVER materialise a block-diagonal P
# (which would be O(F^2) dense and force one global vec/order); each field keeps
# its own P_i / kept / vec and only one P_i is held at a time.
# ---------------------------------------------------------------------------


def _periodic_blocks(periodic):
    """Normalise a periodic dict to ``(blocks, off_full, off_red)``; a legacy single-field
    dict is wrapped as a single block (so the multifield path is the general case)."""
    if "blocks" in periodic:
        return periodic["blocks"], np.asarray(periodic["off_full"]), np.asarray(periodic["off_red"])
    P = periodic["P"]
    nf, nr = int(P.shape[0]), int(P.shape[1])
    block = [
        {
            "P": P,
            "kept": periodic["kept_nodes"],
            "vec": periodic.get("vec", 1),
            "is_selection": periodic.get("is_selection"),
        }
    ]
    return block, np.array([0, nf]), np.array([0, nr])


def build_periodic_prolongation_n1e(n_edges, edge_midpoints, edge_dirs, etags, pairs, phases=None, tol=None):
    """DOF-level periodic (Floquet/Bloch) prolongation for a lowest-order Nédélec (N1E) edge field.

    Each edge carries one tangential-moment DOF. A secondary-face edge ties to the main-face edge at the same
    transverse position; the tie weight is the Bloch phase times an orientation **sign** (+1 if the two
    edges point the same way along their lo→hi canonical direction, −1 if opposed — the tangential moment
    flips with the edge orientation). Corner edges shared by two periodic faces are tied twice; the chain is
    resolved to a single retained main DOF. Returns a legacy single-field prolongation dict whose ``P`` is
    a sparse signed selection (BCOO, one entry per row)."""
    from scipy.spatial import cKDTree

    mid = np.asarray(edge_midpoints, dtype=np.float64)
    dirs = np.asarray(edge_dirs, dtype=np.float64)
    if phases is None:
        phases = [1.0] * len(pairs)
    is_bloch = any(abs(complex(p) - 1.0) > 1e-12 for p in phases)
    if tol is None:
        span = float(np.linalg.norm(mid.max(axis=0) - mid.min(axis=0)))
        tol = max(span, 1.0) * 1.0e-6

    s2m: Dict[int, int] = {}  # secondary edge -> main edge
    weight: Dict[int, complex] = {}  # secondary edge -> tie weight (orientation sign × Bloch phase)
    for (mtag, stag), ph in zip(pairs, phases):
        me, se = np.asarray(etags[mtag], dtype=int), np.asarray(etags[stag], dtype=int)
        if me.size == 0 or se.size == 0:
            raise ValueError(f"periodic N1E: boundary tag {mtag!r}/{stag!r} has no edges to tie.")
        mm, sm = mid[me], mid[se]
        axis = int(np.argmax(np.abs(mm.mean(axis=0) - sm.mean(axis=0))))  # periodic axis = largest mean gap
        tr = [d for d in range(mid.shape[1]) if d != axis]
        # nearest main edge per secondary edge in the transverse plane: a KD-tree, O(n log n) (a dense
        # secondary x main distance matrix is O(n_face^2) memory)
        dist, nn = cKDTree(mm[:, tr]).query(sm[:, tr])
        for k, s in enumerate(se):
            if dist[k] > tol:
                raise ValueError(
                    f"periodic N1E: secondary edge {int(s)} has no transverse main match "
                    f"(nearest {dist[k]:.2e} > tol {tol:.2e}); a conforming periodic mesh is required."
                )
            m = int(me[nn[k]])
            sign = 1.0 if float(dirs[int(s)] @ dirs[m]) >= 0.0 else -1.0
            s2m[int(s)], weight[int(s)] = m, sign * complex(ph)

    secondarys = set(s2m)
    is_sec = np.zeros(n_edges, dtype=bool)
    is_sec[list(secondarys)] = True
    kept = np.flatnonzero(~is_sec)
    col = {int(e): j for j, e in enumerate(kept)}
    # ONE entry per row -- the kept identity, or the chained weight to the kept main -- so P is a sparse
    # signed selection: the reductions remap A's triplets in O(nnz) with the weight on each (and its
    # conjugate on the left for P^H A P). A dense P made every reduced operator dense.
    main = np.empty(n_edges, dtype=np.int64)
    w_all = np.ones(n_edges, dtype=np.complex128)
    main[kept] = np.arange(len(kept))
    for s in secondarys:  # resolve a possibly-chained tie (corner edge tied via two faces) to a kept main
        m, w = s2m[s], weight[s]
        while m in s2m:
            w *= weight[m]
            m = s2m[m]
        main[s], w_all[s] = col[m], w
    rows = np.arange(n_edges, dtype=np.int64)
    data = w_all if is_bloch else w_all.real  # non-Bloch weight is a real ±1 sign
    P = jsparse.BCOO((jnp.asarray(data), jnp.asarray(np.stack([rows, main], axis=1))), shape=(n_edges, len(kept)))
    return {
        "P": P,
        "kept_nodes": kept,
        "vec": 1,
        "is_selection": True,  # one entry per row; the ±1 sign / Bloch phase rides in the remap weight
        "is_bloch": is_bloch,
        "n_full": int(n_edges),
        "n_red": int(len(kept)),
    }


def _blockdiag_bcoo(Ps, off_f, off_r):
    """Concatenate per-field prolongations into one block-diagonal BCOO (index arithmetic only).

    Returns ``None`` if any block's indices are not concrete (built under trace), so the caller can
    fall back — the reductions that need this are all built eagerly.
    """
    rows, cols, data = [], [], []
    for i, P in enumerate(Ps):
        try:
            idx = np.asarray(P.indices)
            dat = np.asarray(P.data)
        except Exception:
            return None
        rows.append(idx[:, 0] + int(off_f[i]))
        cols.append(idx[:, 1] + int(off_r[i]))
        data.append(dat)
    if not rows:
        return None
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    v = np.concatenate(data)
    return jsparse.BCOO(
        (jnp.asarray(v), jnp.asarray(np.stack([r, c], axis=1))),
        shape=(int(off_f[-1]), int(off_r[-1])),
    )


def impose_reduced_dirichlet(periodic, A, b, *, mass=None):
    """Re-impose, in the REDUCED space, the prescribed rows the congruence ``P^T A P`` destroyed.

    Dirichlet is imposed at assembly, before the tie reduction, and ``P^T`` sums an eliminated DOF's
    equation into every row it ties to -- so a prescribed DOF that is a tie *target* loses the unit row
    holding its value, and ``P^T b`` loses ``b[d] = g`` with it. :func:`reduced_dirichlet_pairs` decides
    which rows those are (stored on the dict as ``dirichlet_reduced``); this puts them back.

    Every reduced-space solve site goes through here, so the repair cannot drift between paths -- the
    complex and transient paths were each silently wrong for exactly as long as they had their own copy
    of this logic, or none (measured on the mortar patch test: 5.8e-04 complex, 4.2e-04 transient,
    against 7e-18 conforming).

    ``mass`` present selects the semidiscrete form ``M u' + A u = b`` and returns ``(M, A, b)``: ``A``/``b``
    get the same symmetric elimination, and ``M``'s constrained rows and columns are zeroed so the DOF
    carries no time derivative. Absent, the steady form ``A u = b`` returns ``(A, b)``.

    Re-imposing symmetrically is not a double lift: the full-space pass already zeroed column ``d``, so
    the only coupling reaching the reduced row runs through eliminated DOFs, which that pass never saw.
    Restoring the row alone would leave the reduced column populated -- an O(1) asymmetry that silently
    downgrades LDL^T to general LU and puts cg/minres out of reach.
    """
    pairs = (periodic or {}).get("dirichlet_reduced")
    if not pairs:
        return (A, b) if mass is None else (mass, A, b)
    from .fem_1d import _apply_dirichlet_symmetric, _apply_dirichlet_transient

    if mass is None:
        return _apply_dirichlet_symmetric(A, b, pairs)
    return _apply_dirichlet_transient(mass, A, b, pairs)


def wrap_reduced_dirichlet(periodic, residual_fn=None, jacobian_fn=None):
    """``(residual_fn, jacobian_fn)`` carrying the reduced-space Dirichlet rows, for a RESIDUAL form.

    The matrix-form companion of :func:`impose_reduced_dirichlet`, for the paths that never assemble a
    reduced ``(A, b)`` -- steady nonlinear and the continuation march. Same pairs, same reason; the
    projected form is used rather than row replacement because ``_apply_dirichlet_projected`` substitutes
    the prescribed value into the iterate before evaluating, which is what keeps ``P^T J P`` symmetric.

    Either callable may be ``None`` (a matrix-free Newton has no tangent to wrap; the continuation march
    wraps its two closures separately, because each binds the load parameter per call).
    """
    pairs = (periodic or {}).get("dirichlet_reduced")
    if not pairs:
        return residual_fn, jacobian_fn
    import jax.numpy as _jnp

    from .fem_1d import _apply_dirichlet_projected

    dofs = _jnp.asarray([int(d) for d, _v in pairs], dtype=_jnp.int32)
    r_bc = None if residual_fn is None else _apply_dirichlet_projected(residual_fn, pairs)
    if jacobian_fn is None:
        return r_bc, None

    def _jac_bc(*a, **k):
        return bcoo_eliminate_dirichlet(jacobian_fn(*a, **k), dofs)

    return r_bc, _jac_bc


def wrap_reduced_dirichlet_transient(
    periodic, mass_fn, residual_fn, jacobian_fn=None, mass_residual_fn=None, mass_residual_jac_fn=None
):
    """``(mass, residual, jacobian, mass_residual, mass_residual_jac)`` of a reduced NONLINEAR time block,
    carrying the reduced-space Dirichlet rows. ``mass`` is ``None`` for a state-dependent mass, whose action
    is ``mass_residual(u, t, args)`` instead; its prescribed rows are emptied the same way.

    The time-block companion of :func:`wrap_reduced_dirichlet`, with the block's signatures:
    ``mass(t, args)``, ``residual(u, t, args)``, ``jacobian(u, t, args)``. Handing the residual to
    :func:`wrap_reduced_dirichlet` directly failed on the first step (its projected residual takes the
    state alone), so a nonlinear transient with a prescribed value on a tie target -- a pressure pinned on
    the retained corner of a periodic box -- could not march at all. The mass gets the treatment the linear
    march gives it (:func:`impose_reduced_dirichlet` with ``mass=``): ``P^T M P`` refills the prescribed
    row, and it has to be empty again, or the step equation ``M(u+ - u)/dt + r(u+) = 0`` no longer reduces
    to ``u+[d] = g`` on that row.
    """
    pairs = (periodic or {}).get("dirichlet_reduced")
    if not pairs:
        return mass_fn, residual_fn, jacobian_fn, mass_residual_fn, mass_residual_jac_fn
    from .fem_1d import _apply_dirichlet_projected

    dofs = jnp.asarray([int(d) for d, _v in pairs], dtype=jnp.int32)

    def _zero_rows_cols(M):
        if hasattr(M, "indices"):
            return bcoo_zero_rows_cols(M, dofs)
        return jnp.asarray(M).at[dofs, :].set(0.0).at[:, dofs].set(0.0)

    mass_bc = None
    if mass_fn is not None:

        def mass_bc(t, args=None):
            return _zero_rows_cols(mass_fn(t, args))

    mres_bc = None
    if mass_residual_fn is not None:

        def mres_bc(u, t, args=None):
            return jnp.asarray(mass_residual_fn(u, t, args)).reshape(-1).at[dofs].set(0.0)

    mjac_bc = None
    if mass_residual_jac_fn is not None:

        def mjac_bc(u, t, args=None):
            return _zero_rows_cols(mass_residual_jac_fn(u, t, args))

    def residual_bc(u, t, args=None):
        return _apply_dirichlet_projected(lambda uu: residual_fn(uu, t, args), pairs)(u)

    jac_bc = None
    if jacobian_fn is not None:

        def jac_bc(u, t, args=None):
            J = jacobian_fn(u, t, args)
            if hasattr(J, "indices"):
                return bcoo_eliminate_dirichlet(J, dofs)
            return jnp.asarray(J).at[dofs, :].set(0.0).at[:, dofs].set(0.0).at[dofs, dofs].set(1.0)

    return mass_bc, residual_bc, jac_bc, mres_bc, mjac_bc


def reduced_dirichlet_pairs(periodic, dirichlet_pairs, *, all_rows: bool = False):
    """``[(reduced_dof, value)]`` for the prescribed DOFs whose reduced row the congruence pollutes.

    A tie is imposed as ``u = P x`` and the system reduced as ``P^T A P``. ``P^T`` SUMS each eliminated
    DOF's equation into the rows it ties to, so a prescribed DOF that is a tie *target* loses the unit
    row holding its value -- and ``reduce_vector`` does the same to ``b[d] = g``. Those rows have to be
    re-imposed in the reduced space; this returns which ones, and at what value.

    ``all_rows=True`` returns EVERY prescribed DOF, for the deferred path where the assembler handed back
    the free system and the reduced space is where Dirichlet gets imposed for the first time. Left False,
    only genuinely polluted rows are returned (a reduced column carrying more than its own identity
    entry), so a tie with no Dirichlet overlap yields ``[]``.

    A prescribed DOF is normally KEPT (``prolongation_from_ties(exclude_dofs=...)``). The exception is one
    the tie was left to carry -- a single prescribed node whose exact partner is free, see
    :func:`_prescribed_dofs_kept_out`. Its ``P`` row is a single weight-1 entry, and its value is imposed
    on that reduced DOF, i.e. at the node and every periodic image of it. Two different values landing on
    one reduced DOF that way are refused, as is an eliminated DOF with a weighted row: there is no single
    row to impose either into, and picking one would lose a boundary condition in silence.
    """
    if not dirichlet_pairs:
        return []
    blocks, off_full, off_red = _periodic_blocks(periodic)

    # reduced columns carrying more than their own identity entry == the rows P^T pollutes
    polluted = set()
    full_to_red = {}
    entries = []  # per block: (P row ids, P col ids, P weights), to resolve an eliminated DOF
    for bi, blk in enumerate(blocks):
        P = blk["P"]
        vec = int(blk.get("vec", 1) or 1)
        kept = blk.get("kept")
        if kept is None:  # a Galerkin basis (fem.solve(basis=...)), not a main/secondary selection
            return []
        kept = np.asarray(kept, dtype=np.int64)
        idx = np.asarray(P.indices) if hasattr(P, "indices") else None
        if idx is None:
            return []
        entries.append((idx[:, 0], idx[:, 1], np.asarray(P.data)))
        counts = np.bincount(idx[:, 1], minlength=int(P.shape[1]))
        for r in np.flatnonzero(counts > 1):
            polluted.add(int(off_red[bi]) + int(r))
        rank = {int(n): r for r, n in enumerate(kept)}
        for n, r in rank.items():
            for c in range(vec):
                full_to_red[int(off_full[bi]) + n * vec + c] = int(off_red[bi]) + r * vec + c

    def _carried(d):
        """The reduced DOF an eliminated ``d`` resolves to with weight 1, or ``None``."""
        bi = int(np.searchsorted(off_full, d, side="right")) - 1
        if not 0 <= bi < len(entries):
            return None
        rows, cols, data = entries[bi]
        sel = np.flatnonzero(rows == d - int(off_full[bi]))
        if sel.size != 1 or abs(complex(data[sel[0]]) - 1.0) > 1e-12:
            return None
        return int(off_red[bi]) + int(cols[sel[0]])

    def _concrete(g):
        try:
            return complex(np.asarray(g).reshape(()))
        except Exception:  # noqa: BLE001 - a traced / array-valued value: nothing to compare eagerly
            return None

    out, held = [], {}
    for d, g in dirichlet_pairs:
        r = full_to_red.get(int(d))
        if r is None:
            r = _carried(int(d))
            if r is None:
                raise RuntimeError(
                    f"jno.fem: prescribed DOF {int(d)} was eliminated by a weighted tie, so it has no reduced "
                    "row to impose its value into. It should have been excluded from the elimination "
                    "(`prolongation_from_ties(exclude_dofs=...)`); dropping it here would lose a boundary "
                    "condition in silence."
                )
        if not (all_rows or r in polluted):
            continue
        if r in held and held[r][0] != int(d):
            # Two prescribed NODES the tie identifies: one unknown, so one value -- or a contradiction.
            a, b = _concrete(held[r][1]), _concrete(g)
            if a is not None and b is not None and abs(a - b) > 1e-12 * max(1.0, abs(a), abs(b)):
                raise ValueError(
                    f"jno.fem: two different values ({a.real if a.imag == 0 else a} and "
                    f"{b.real if b.imag == 0 else b}) are prescribed on DOFs {held[r][0]} and {int(d)}, which a "
                    "tie identifies as one unknown. Prescribe one value there, or prescribe both sides of the "
                    "tie so each keeps its own row."
                )
            continue
        held.setdefault(r, (int(d), g))
        out.append((r, g))
    return out


def reduce_matrix_periodic(periodic, mat, conj=False):
    """``P^T mat P`` (or Hermitian ``P^H mat P`` when ``conj``) for a single- or multi-field reduction.

    When ``mat`` and every field's ``P_i`` are BCOO, the whole blocked reduction
    ``reduced[i,j] = P_i^T mat[i,j] P_j`` is one global triplet-remap (the per-field offsets are
    folded into a single full→reduced main map), so it stays sparse and never densifies — the fix
    for the ``O(n^2)`` reduction peak at large ``N``. A dense ``mat`` falls back to the per-block
    dense reduction (no block-diagonal ``P`` is ever materialised)."""
    blocks, off_f, off_r = _periodic_blocks(periodic)

    def _sel(b):  # prefer the precomputed flag (built eagerly); compute only when called eagerly
        return b["is_selection"] if b.get("is_selection") is not None else _is_selection(b["P"])

    if len(blocks) == 1:
        return reduce_matrix(blocks[0]["P"], mat, is_selection=_sel(blocks[0]), conj=conj)  # single-field
    if hasattr(mat, "indices") and all(_sel(b) for b in blocks):
        n_full, n_red = int(off_f[-1]), int(off_r[-1])
        pdtype = np.result_type(*[b["P"].data.dtype for b in blocks], mat.data.dtype)
        gmain = jnp.zeros(n_full, mat.indices.dtype)
        gpval = jnp.zeros(n_full, pdtype)
        for i, b in enumerate(blocks):
            Pi = b["P"]
            full_local = Pi.indices[:, 0]  # field-i local full DOF
            gmain = gmain.at[int(off_f[i]) + full_local].set((int(off_r[i]) + Pi.indices[:, 1]).astype(mat.indices.dtype))
            gpval = gpval.at[int(off_f[i]) + full_local].set(jnp.asarray(Pi.data, pdtype))
        prow = jnp.conj(gpval) if conj else gpval
        return _remap_bcoo(mat, gmain, prow, gmain, gpval, (n_red, n_red))
    if hasattr(mat, "indices") and all(hasattr(b["P"], "indices") for b in blocks):
        # MIXED blocks (e.g. a slip elimination on the velocity field beside an identity on the
        # pressure): not a selection, so the remap above does not apply — but each row still has a
        # bounded fan-out, so the weighted remap does. Assemble the block-diagonal P once (index
        # arithmetic only, no densification) and reduce in one pass. Without this a Taylor-Hood slip
        # solve would fall through to the dense branch below and materialise n_full x n_full.
        # Prefer the block-diagonal P the builder cached EAGERLY. Rebuilding it here would happen
        # inside the traced Newton body, where its arrays are no longer concrete -- `_remap_bcoo_weighted`
        # then bails to None and the whole reduction silently falls through to the dense branch.
        Pg = periodic.get("P_blockdiag") if isinstance(periodic, dict) else None
        if Pg is None:
            Pg = _blockdiag_bcoo([b["P"] for b in blocks], off_f, off_r)
        if Pg is not None:
            remapped = _remap_bcoo_weighted(mat, Pg, conj=conj)
            if remapped is not None:
                return remapped
    mat = jnp.asarray(mat.todense()) if hasattr(mat, "todense") else jnp.asarray(mat)
    # Read the dtype OFF each P. `np.asarray(P.todense())` would materialise an n_full x n_red dense
    # block purely to look at `.dtype` -- and throw TracerArrayConversionError the moment P is traced.
    # (`reduce_matrix` already documents this trap for its own `_dt`; the multifield path missed it.)
    pdtype = np.result_type(
        *[(b["P"].dtype if hasattr(b["P"], "dtype") else np.asarray(b["P"]).dtype) for b in blocks], mat.dtype
    )
    out = jnp.zeros((int(off_r[-1]), int(off_r[-1])), pdtype)
    _sp = lambda P: P if hasattr(P, "todense") else jnp.asarray(P, pdtype)  # keep BCOO sparse  # noqa: E731
    for i, bi in enumerate(blocks):
        Pi = _sp(bi["P"])
        left = (jnp.conj(Pi).T if conj else Pi.T) if not hasattr(Pi, "indices") else Pi.T
        for j, bj in enumerate(blocks):
            Pj = _sp(bj["P"])
            blk = jnp.asarray(mat[off_f[i] : off_f[i + 1], off_f[j] : off_f[j + 1]], pdtype)
            out = out.at[off_r[i] : off_r[i + 1], off_r[j] : off_r[j + 1]].set(left @ blk @ Pj)
    return out


def reduce_vector_periodic(periodic, vec, conj=False):
    """``P^T vec`` (or ``P^H vec`` when ``conj``) for a single- or multi-field reduction (per-field block)."""
    blocks, off_f, _ = _periodic_blocks(periodic)
    if len(blocks) == 1:
        return reduce_vector(blocks[0]["P"], vec, conj=conj)
    vec = jnp.asarray(vec).reshape(-1)
    _sp = lambda P: P if hasattr(P, "todense") else jnp.asarray(P, vec.dtype)  # keep BCOO sparse  # noqa: E731
    out = []
    for i, b in enumerate(blocks):
        Pi = _sp(b["P"])
        Pc = jsparse.BCOO((jnp.conj(Pi.data), Pi.indices), shape=Pi.shape) if (conj and hasattr(Pi, "indices")) else Pi
        out.append(Pc.T @ vec[off_f[i] : off_f[i + 1]])
    return jnp.concatenate(out)


def restrict_state_periodic(periodic, state):
    """Restrict a full state to the reduced main DOFs (per-field block)."""
    blocks, off_f, _ = _periodic_blocks(periodic)
    if len(blocks) == 1:
        return restrict_state(blocks[0]["P"], state, blocks[0]["kept"], blocks[0]["vec"])
    state = jnp.asarray(state).reshape(-1)
    return jnp.concatenate(
        [restrict_state(b["P"], state[off_f[i] : off_f[i + 1]], b["kept"], b["vec"]) for i, b in enumerate(blocks)]
    )


def prolong_periodic(periodic, reduced):
    """Prolong reduced DOFs to the full space (per-field block); supports a batched leading axis."""
    blocks, _, off_r = _periodic_blocks(periodic)
    if len(blocks) == 1:
        return prolong(blocks[0]["P"], reduced)
    reduced = jnp.asarray(reduced)
    parts = [prolong(b["P"], reduced[..., off_r[i] : off_r[i + 1]]) for i, b in enumerate(blocks)]
    return jnp.concatenate(parts, axis=-1)
