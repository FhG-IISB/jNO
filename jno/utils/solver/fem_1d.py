"""Native 1D (segment) FEM assembly for ``jno.fem`` — ``LINE2`` (P1) and ``LINE3`` (P2).

Small native assembler for a 1D ``jno.domain.line(...)`` problem that reuses
jNO's weak-form integrand evaluator (:func:`_eval_integrand`) — it adds the
1D geometry (Lagrange shape functions + Gauss quadrature), an element loop with
a global scatter, and native boundary handling. Same matrices-only contract as
the 2D/3D path: it returns the assembled system, never a solve.

Assembly strategy (how an element matrix is formed):
- build a global residual ``R(u)`` by evaluating each weak term at the 1D
  quadrature points and scattering element contributions;
- boundary (Neumann/Robin) terms ride the *same* residual path as a degenerate
  one-node "element" (so a Robin ``a*u`` lands in the matrix and ``-g`` in the
  load by construction — no ad-hoc load patching);
- Dirichlet rows are replaced by ``u[d] - g`` so the tangent row is the identity
  and the load entry is ``g``;
- the operator is scattered from **per-element** Jacobians into a **BCOO**: a LINE2
  element couples only its own ``2*vec`` dofs, so differentiating the element
  residual w.r.t. that element's dofs gives the element matrix directly
  (``sparse_jacobian``). ``b = -R(0)``; nonlinear keeps ``R``/``jac`` as callables;
  transient separates the mass term.

Assembly is ``O(nnz)``, not ``O(N²)``. It previously recovered the global operator as
``jacfwd(R)(0)`` over the whole residual, whose ``(n_elem, n_dof, ...)`` intermediate
exhausted GPU memory at ~10k nodes — so 1D, the *cheapest* dimension, had the library's
lowest DOF ceiling while 2D/3D scattered sparsely. 50k nodes now assemble in ~2 s.

P2 (``order=2``) adds one dof per element **midpoint**, laid out after all vertices so a vertex dof
keeps its mesh-node index — which is why the boundary/Dirichlet lookup needs no P2 awareness (a 1D
boundary is an endpoint, hence always a vertex). Geometry stays LINE2: a straight element with a
centred midpoint has a constant Jacobian, so the linear map is exact, not an approximation.

Runtime parameters (``jno.np.parameter``, scalar or nodal field) thread through the element kernels
via ``local["volume_vars"]``, the same channel the 2D/3D and non-nodal assemblers use, so a **steady
linear** 1D form is parametric and differentiable in the parameter — a 1D inverse problem runs through
``crux.solve`` like any other. A **neural** (``jno.nn.wrap``) coefficient rides the same steady-linear
path by a different route: a weight pytree is cell-independent, so a network never enters
``volume_vars`` — the kernel re-evaluates it at the quad points from ``local["neural_coefficients"]``
while its weights arrive in ``args`` as a ``ModelWeights`` slot, which is what makes ∂solve/∂weights
flow. Both work on the **transient** path too (the operator and load re-form per step, so a 1D
time-series inverse trains), with one rule enforced: the transient MASS must be parameter-free, since
it is assembled once and a parameter there would be silently frozen. A **nonlinear** form is parametric
too: the residual re-evaluates its coefficients from ``args`` and ``FemResidualOperator`` takes
``R(u, args)``, so Newton runs on ``R(·, θ)`` and implicit differentiation supplies ∂u/∂θ. Not wired:
anything parametric on a **coupled** system (that block builder threads no parameters — it fails loud
rather than dropping the value, which is what it used to do).

Scope: scalar unknown (``vec == 1``), order 1 or 2, single field (the coupled block assembler is
P1 only). Boundary terms must
be value/Robin terms (``g*phi`` / ``(a*u - g)*phi``) — they carry no spatial
derivative, since a 0D facet has no element to differentiate over.
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import Any, Dict, List, NamedTuple, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import sparse as jsp
from jax.flatten_util import ravel_pytree

from ..sets import unique_values
from .fem_utils import (
    _eval_integrand,
    _is_cpu_array,
    bcoo_eliminate_dirichlet,
    bcoo_set_dirichlet_rows,
    bcoo_zero_rows,
    bcoo_zero_rows_cols,
    compress_eager,
)

_COMPONENT_NAMES = {"x": 0, "y": 1, "z": 2}


# --------------------------------------------------------------------------
# 1D reference element (LINE2) + quadrature
# --------------------------------------------------------------------------
def _line_quadrature(quad_degree: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Gauss-Legendre points/weights on the reference interval [0, 1]."""
    n = max(1, quad_degree // 2 + 1)
    x, w = np.polynomial.legendre.leggauss(n)  # on [-1, 1]
    gp = 0.5 * (x + 1.0)
    gw = 0.5 * w
    return jnp.asarray(gp), jnp.asarray(gw)


def _line_shape(gp: jnp.ndarray, order: int = 1) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Lagrange shape values ``N`` and reference gradients ``dN/dxi`` at ``gp`` on [0, 1].

    ``order=1`` (LINE2): nodes at ``0, 1`` — ``N = [1-xi, xi]``.
    ``order=2`` (LINE3): nodes at ``0, 1, 1/2`` — the endpoints FIRST, then the midpoint, so a
    global DOF layout of "all vertices, then all element midpoints" keeps every vertex dof at its
    mesh-node index (which is what lets the boundary/Dirichlet node lookup stay unchanged)::

        N_0 = (1-xi)(1-2xi),  N_1 = xi(2xi-1),  N_2 = 4 xi (1-xi)

    ``order >= 3`` is tabulated by **basix** on the reference interval, through the very builder the
    2D/3D path uses (``_lagrange_basix``, equispaced variant) — so a P{k} line and a P{k} triangle
    agree on what "degree k Lagrange" means, and there is no second hand-written basis to drift.
    basix's interval DOF order is vertices-then-interior, which is exactly the layout above.

    Returns ``N`` and ``dN_dxi``, each ``(n_quad, order+1)``."""
    one = jnp.ones_like(gp)
    if int(order) == 1:
        return jnp.stack([1.0 - gp, gp], axis=-1), jnp.stack([-one, one], axis=-1)
    if int(order) == 2:
        N = jnp.stack([(1.0 - gp) * (1.0 - 2.0 * gp), gp * (2.0 * gp - 1.0), 4.0 * gp * (1.0 - gp)], axis=-1)
        dN_dxi = jnp.stack([4.0 * gp - 3.0, 4.0 * gp - 1.0, 4.0 - 8.0 * gp], axis=-1)
        return N, dN_dxi
    if int(order) < 1:
        raise NotImplementedError(f"jno.fem: a 1D Lagrange element needs order >= 1; got {order}.")
    tab = _line_tabulate(tuple(np.asarray(gp).reshape(-1).tolist()), int(order))
    return jnp.asarray(tab[0]), jnp.asarray(tab[1])


@lru_cache(maxsize=32)
def _line_tabulate(gp: Tuple[float, ...], order: int):
    """``(N, dN_dxi)`` for a degree-``order`` Lagrange interval at the (hashable) quadrature points.

    Cached because a single assembly re-enters ``_line_shape`` once per field and once per residual
    builder with the same rule, and basix tabulation is a Python round trip."""
    from basix import CellType

    from .fem_lagrange import _lagrange_basix

    pts = np.asarray(gp, dtype=float).reshape(-1, 1)
    tab = np.asarray(_lagrange_basix(CellType.interval, int(order)).tabulate(1, pts))
    return tab[0, :, :, 0], tab[1, :, :, 0]  # values, d/dxi -> each (n_quad, n_dof)


def line_dof_nodes(order: int) -> np.ndarray:
    """Reference dof coordinates of a degree-``order`` Lagrange interval, in the element's dof order
    (the two endpoints, then the interior nodes). Used to place the global interior dofs."""
    if int(order) <= 2:
        return np.array([0.0, 1.0, 0.5])[: int(order) + 1]
    from basix import CellType

    from .fem_lagrange import _lagrange_basix

    return np.asarray(_lagrange_basix(CellType.interval, int(order)).points).reshape(-1)


# --------------------------------------------------------------------------
# boundary node lookup
# --------------------------------------------------------------------------
def _region_node_ids(domain: Any, region: str) -> List[int]:
    """Mesh node ids whose coordinates satisfy ``region``'s location predicate.

    Resolution goes through ``domain.tag_node_mask``, which evaluates a ``domain.tag`` predicate in
    numpy float64. Reading the mesh points into a JAX array here instead truncated them to float32
    (x64 off), so a tag tolerance finer than float32 eps matched no node and its essential condition
    was dropped in silence -- see that method for the worked case.
    """
    mask = domain.tag_node_mask(region, np.asarray(domain.mesh.points))
    if mask is not None:
        return list(np.where(mask)[0])
    # No predicate: a `shape.regions` BODY, which is defined by which cells it owns rather than by a
    # location function. That is the only kind of region `domain.tag(..., region=...)` names on a
    # multi-body mesh, so refusing here made a Dirichlet on such a tag impossible -- `u(top) - g` on
    # `tag("top", ..., region="cyl")` raised "has no location function". Ownership by cell topology is
    # the same answer `_face_nodes` and the tag's own facet selection use.
    from ...domain.mesh_utils import p1_cells_dict
    from .fem_utils import _cell_region_mask

    mesh = getattr(domain, "mesh", None)
    cd = p1_cells_dict(mesh) if mesh is not None and getattr(mesh, "cells_dict", None) else {}
    vol = next((cd[k] for k in ("tetra", "hexahedron", "triangle", "quad", "line") if k in cd), None)
    if vol is not None:
        m = np.asarray(_cell_region_mask(domain, region)).reshape(-1)
        if m.shape[0] == np.asarray(vol).shape[0]:
            return list(unique_values(np.asarray(vol)[m > 0]))
    raise ValueError(
        f"jno.fem: region {region!r} has neither a location predicate nor cells on this mesh, so its "
        "nodes cannot be determined. Name a `domain.tag` region or a `shape.regions` body."
    )


def hermite_dirichlet_dofs(domain: Any, dirichlet_values: Dict[str, Any], rotation_bcs: Any) -> List[Tuple[int, float]]:
    """``(global_dof, value)`` pairs for a 1D Hermite (beam) space.

    Each vertex carries two dofs, ``2*nid`` (the deflection ``w``) and ``2*nid + 1`` (the slope
    ``dw/dx``), so the two classical beam supports are two *different* conditions on the same node:

    * ``u(region) - g``      pins the deflection only  -> **simply supported** (a pinned end)
    * plus ``u.dn(region) - s`` pins the slope too     -> **clamped** (an encastré end)
    * neither                                          -> **free**
    * slope only                                       -> **guided** (sliding)

    The slope condition arrives through the same ``u.dn`` essential-rotation channel the 2D C¹ plate
    families use, so a beam and a plate are clamped by the same notation. In 1D the outward normal at
    an endpoint is ``-1`` at the left and ``+1`` at the right, so a prescribed ``du/dn`` is signed;
    ``s = 0`` (the overwhelmingly common case) is unaffected."""
    from ..._fem import _eval_value_node_at

    pts = np.asarray(domain.mesh.points)
    xs = pts[:, 0]
    pairs: List[Tuple[int, float]] = []
    for region, value in dirichlet_values.items():
        for nid in _essential_node_ids(domain, region):
            g = float(value(pts[nid])) if callable(value) else float(value)
            pairs.append((2 * int(nid), g))
    x_lo, x_hi = float(np.min(xs)), float(np.max(xs))
    for _field_key, region, value_node in rotation_bcs or []:
        for nid in _essential_node_ids(domain, region):
            raw = _eval_value_node_at(value_node, np.asarray(pts[nid]).reshape(1, -1))
            s = float(np.asarray(raw).reshape(-1)[0])
            # du/dn -> du/dx: the outward normal is -1 at the left end, +1 at the right
            x = float(xs[nid])
            n_out = -1.0 if abs(x - x_lo) <= abs(x - x_hi) else 1.0
            pairs.append((2 * int(nid) + 1, n_out * s))
    return pairs


def complex_dirichlet_regions(domain: Any, dirichlet_values: Dict[str, Any]) -> List[str]:
    """Regions whose essential value has a non-zero imaginary part.

    A complex form assembles as two real legs that share one Dirichlet row set. That is correct for a
    **real** ``g``: the fused block imposes ``x_r - x_i = g`` and ``x_r + x_i = g``, i.e. ``Re u = g``,
    ``Im u = 0``. It is *not* expressible for a complex ``g`` — pinning ``Im u = g_i`` needs the
    imaginary leg's Dirichlet rows zeroed rather than set to identity, which the shared elimination
    cannot do. Callers use this to refuse such a value instead of imposing a silently wrong one.
    """
    pts = np.asarray(domain.mesh.points)
    out: List[str] = []
    for region, value in dirichlet_values.items():
        nids = _region_node_ids(domain, region)
        p = pts[nids[0]] if nids else pts[0]
        vals = value.values() if isinstance(value, dict) else [value]
        for v in vals:
            raw = v(p) if callable(v) else v
            if abs(complex(np.asarray(raw).reshape(-1)[0]).imag) > 0.0:
                out.append(region)
                break
    return out


def _refuse_pin_off_the_boundary(domain: Any, region: str, what: str) -> None:
    """Refuse an essential condition on a ``domain.tag`` whose predicate also holds at nodes OFF the boundary.

    A pin on a point-set tag reaches every node its predicate selects (boundary and interior) on the native
    Lagrange assembler. ``what`` names a field kind that resolves a tag through the boundary only, where those
    interior nodes would stay free without a word: say so instead, and say how to write the pin.
    """
    pred = (getattr(domain, "_tag_predicates", {}) or {}).get(region)
    if (
        pred is None
        or region == "boundary"
        or region in (getattr(domain, "_tag_regions", {}) or {})
        or region in (getattr(domain, "_interior_face_tags", ()) or ())
    ):
        return
    pts = np.asarray(domain.mesh.points, dtype=np.float64)
    dim = int(domain.dimension)
    sel = np.flatnonzero(np.asarray(pred(*(pts[:, i] for i in range(dim)))).reshape(-1).astype(bool))
    if sel.size == 0:
        return
    on_boundary = domain.tag_node_mask("boundary", pts[sel])
    if on_boundary is None:
        return
    n_off = int((~np.asarray(on_boundary, dtype=bool).reshape(-1)).sum())
    if n_off:
        raise NotImplementedError(
            f"jno.fem ({what}): the essential condition on tag {region!r} selects {n_off} node(s) off the boundary, "
            f"and {what} fields pin boundary nodes only, so they would stay free. Pinning interior nodes is "
            "supported on the native Lagrange assembler. Here, tag the boundary part alone (a predicate that "
            "holds on the boundary only)."
        )


def _essential_node_ids(domain: Any, region: str) -> List[int]:
    """``_region_node_ids`` for a region carrying an ESSENTIAL condition -- empty is an error.

    An essential condition that resolves to no node is not a no-op, it is a *different problem*:
    the row is never pinned, the solve succeeds, and the answer is quietly missing a boundary
    condition. Refusing here is what makes a mis-specified tag cost a traceback instead of a
    plausible wrong field.
    """
    _refuse_pin_off_the_boundary(domain, region, "1D")
    nids = _region_node_ids(domain, region)
    if not nids:
        known = sorted(getattr(domain, "_boundary_regions", {}) or {})
        raise ValueError(
            f"jno.fem (1D): the essential condition on region {region!r} matched no mesh node, so it "
            f"would be dropped and the problem solved without it. Known regions: {known}. "
            "If this is a domain.tag(...) predicate, check its tolerance against the node "
            "coordinates -- `d.variable(region)` samples a pool and can be non-empty where the "
            "predicate still selects no mesh node."
        )
    return nids


def _essential_dofs(dirichlet_pairs):
    """The DOFs carrying an essential condition, as a nonlinear operator declares them (``op.dirichlet_dofs``,
    ``None`` when there are none). ``jno.solve.staggered(over_relax != 1)`` reads it to leave them alone:
    without it, one over-relaxed sweep put a prescribed ``g = 2`` at ``3.0`` (omega = 1.5), and every other
    field was solved against that wrong boundary value until the overshoot decayed as ``|1 - omega|^k``."""
    if not dirichlet_pairs:
        return None
    return np.asarray([int(d) for d, _g in dirichlet_pairs], dtype=np.int64)


def _dirichlet_dofs(domain: Any, dirichlet_values: Dict[str, Any], vec: int) -> List[Tuple[int, float]]:
    """Resolve ``{region: value}`` into a list of ``(global_dof, value)`` pairs."""
    pts = np.asarray(domain.mesh.points)
    pairs: List[Tuple[int, float]] = []
    for region, value in dirichlet_values.items():
        for nid in _essential_node_ids(domain, region):
            p = pts[nid]
            if isinstance(value, dict):
                for key, v in value.items():
                    comp = _COMPONENT_NAMES[key] if isinstance(key, str) else int(key)
                    g = float(v(p)) if callable(v) else float(v)
                    pairs.append((nid * vec + comp, g))
            else:
                g = float(value(p)) if callable(value) else float(value)
                for comp in range(vec):
                    pairs.append((nid * vec + comp, g))
    return pairs


# --------------------------------------------------------------------------
# per-term local evaluation (reuses the jNO integrand evaluator)
# --------------------------------------------------------------------------
def _integrate_term(domain: Any, expr: Any, local: dict, weights: jnp.ndarray) -> jnp.ndarray:
    """Evaluate one weak term on one element and integrate over its quad points.

    Mirrors ``_eval_volume_integrand``: ``sum_q val(q) * weight(q)`` flattened to
    the element's local DOF layout (node-major)."""
    val = _eval_integrand(domain, expr, local)
    wshape = (weights.shape[0],) + (1,) * (val.ndim - 1)
    return ravel_pytree(jnp.sum(val * weights.reshape(wshape), axis=0))[0]


def _param_context(volume_terms, boundary_terms):
    """``(tags, field_names, neural_slots, operator_exprs)`` for a 1D form.

    One collector for the steady and transient paths, using the same helpers as the 2D/3D and
    non-nodal assemblers so a parameter behaves identically across dimensions. ``operator_exprs`` is
    what the resulting ``FemLinearSystem`` / ``SemidiscreteTimeBlock`` carries: the scalar/field
    parameters plus any network's ``ModelWeights`` slot. Networks stay OUT of ``tags`` — a weight
    pytree is cell-independent, so it never enters the per-cell ``volume_vars``."""
    from .parametric_helpers import (
        _collect_runtime_parameter_exprs,
        _is_fem_field_parameter,
        collect_neural_slots,
        neural_operator_exprs,
    )

    exprs: Dict[str, Any] = {}
    for bare in list(volume_terms) + [t for ts in (boundary_terms or {}).values() for t in ts]:
        _collect_runtime_parameter_exprs(bare, exprs)
    tags: Tuple[str, ...] = tuple(sorted(exprs))
    fields = frozenset(n for n, e in exprs.items() if _is_fem_field_parameter(e))
    from .parametric_helpers import refuse_space_field_parameters

    refuse_space_field_parameters(exprs, "1-D")
    slots = collect_neural_slots(volume_terms, boundary_terms, runtime_parameter_tags=tags)
    return tags, fields, slots, neural_operator_exprs(exprs, slots)


def dof_layout_1d(domain: Any, order: int, space: str = "Lagrange"):
    """``(n_dof_nodes, dof_coords)`` for a 1D space.

    ``space="Hermite"`` carries two dofs per vertex, ``(w, dw/dx)``, so its dof coordinates are the
    vertex coordinates *repeated* — both dofs of a node live at that node, and ``fem.points`` must
    line up entry-for-entry with the solution vector.

    P1 dofs are the mesh vertices. A degree-``k`` space adds ``k-1`` **interior** dofs per element,
    laid out after all vertices and element-major, so a vertex dof keeps its mesh-node index — which
    is what lets the boundary/Dirichlet node lookup stay order-agnostic (a 1D boundary is an endpoint,
    hence always a vertex). ``dof_coords`` is what ``fem.points`` must report: the solution vector
    lives on these, not on the linear mesh the domain keeps."""
    verts = np.asarray(domain.mesh.points)[:, 0]
    if space == "Hermite":
        return 2 * int(verts.shape[0]), np.repeat(verts, 2).reshape(-1, 1)
    k = int(order)
    if k == 1:
        return int(verts.shape[0]), verts.reshape(-1, 1)
    cells = np.asarray(domain.mesh.cells_dict["line"])
    x0, x1 = verts[cells[:, 0]], verts[cells[:, 1]]
    # interior reference nodes in the element's own dof order, mapped through each element's geometry
    xi_int = line_dof_nodes(k)[2:]  # (k-1,)
    inner = (x0[:, None] + (x1 - x0)[:, None] * xi_int[None, :]).reshape(-1)  # element-major
    return int(verts.shape[0] + inner.shape[0]), np.concatenate([verts, inner]).reshape(-1, 1)


def _elem_dof_nodes_1d_np(domain: Any, order: int) -> np.ndarray:
    """Host copy of the element -> dof-node map, for the records the cross-remesh transfer reads."""
    cells = np.asarray(domain.mesh.cells_dict["line"], dtype=np.int64)
    k = int(order)
    if k == 1:
        return cells
    n_vert = int(np.asarray(domain.mesh.points).shape[0])
    n_elem = int(cells.shape[0])
    inner = n_vert + np.arange(n_elem * (k - 1), dtype=np.int64).reshape(n_elem, k - 1)
    return np.concatenate([cells, inner], axis=1)


def _publish_field_records_1d(domain: Any, dof_coords, orders, cells_all) -> None:
    """Publish the per-field ``_fem_native_*`` records the adaptive transient transfer consumes.

    Same three records the 2D/3D native assembler writes (``_fem_native_dof_points_all`` /
    ``_field_orders`` / ``_assembly_cells_all``). They are what ``fem_adapt._field_layout`` reads to
    drive the basis-aware cross-remesh transfer, so publishing them here is the whole of what a 1D
    transient needed to ride the adaptive remesher."""
    domain._fem_native_dof_points_all = [np.asarray(p) for p in dof_coords]
    domain._fem_native_field_orders = [int(o) for o in orders]
    domain._fem_native_assembly_cells_all = [np.asarray(c) for c in cells_all]


def _elem_dof_nodes_1d(cells: jnp.ndarray, n_vert: int, order: int) -> jnp.ndarray:
    """Element -> global dof-node map for a degree-``k`` line: the two vertices, then this element's
    ``k-1`` interior dofs, which live at ``n_vert + e*(k-1) + j`` (the element-major block
    :func:`dof_layout_1d` lays out)."""
    k = int(order)
    if k == 1:
        return cells
    n_elem = int(cells.shape[0])
    inner = n_vert + jnp.arange(n_elem * (k - 1), dtype=jnp.int32).reshape(n_elem, k - 1)
    return jnp.concatenate([cells, inner], axis=1)


def _pack_param_values(node_ids, args, dtype, tags, field_names, width_default: int = 1):
    """This element's runtime-parameter values, in ``tags`` order — ``local["volume_vars"]``.

    The evaluator reads them out of ``volume_vars`` at ``[temporal..., runtime_param...]``: a length-1
    entry is a **scalar** coefficient (broadcast to the quad points), a length-``n_local`` entry is a
    nodal **field** coefficient which it interpolates with this element's own ``shape_vals``. A tag the
    current assembly does not supply gets a zero placeholder of the right width — it is only ever read
    back when the term actually contains that node, in which case ``args`` carries it.

    Shared by the single-field and coupled 1D residual builders: the packing rule is a property of the
    *parameter*, not of the field layout, so it must not be duplicated per builder.
    """
    a = args or {}
    out = []
    for name in tags:
        is_field = name in field_names
        if name not in a:
            out.append(jnp.zeros((node_ids.shape[0] if is_field else width_default,), dtype))
            continue
        flat = jnp.reshape(jnp.asarray(a[name], dtype=dtype), (-1,))
        out.append(flat[node_ids] if is_field else flat[:1])
    return tuple(out)


def _neural_local_table(neural_slots, args):
    """``local['neural_coefficients']`` for this call: the ``{name: module}`` table the evaluator
    re-evaluates each network from at the quad points. Unlike a scalar/field parameter a network never
    enters ``volume_vars`` (a weight pytree is cell-independent) — trainable weights arrive through
    ``args``, a frozen net falls back to its stored module."""
    if neural_slots is None:
        return None
    from .parametric_helpers import neural_local_table

    return neural_local_table(neural_slots, args)


class _LineElement(NamedTuple):
    """What the 1D residual builder needs to know about an element family.

    ``elem_nodes`` maps each element to its global dof-node ids; ``n_dof_nodes`` sizes the space;
    ``shape_at(h)`` returns ``(N, dN_dx, d2N_dx2)`` for an element of length ``h``, each
    ``(n_quad, nen)``, with ``d2N_dx2`` ``None`` for a family that tabulates no second derivative.

    Lagrange and Hermite differ only in these three things, so they share one scatter and one element
    Jacobian rather than each carrying its own copy — the drift this codebase keeps rediscovering.
    ``shape_at`` takes ``h`` because a Hermite slope DOF is *physical* (``dw/dx``), so its basis
    function carries the element length; for Lagrange only the gradient scales.
    """

    elem_nodes: Any
    n_dof_nodes: int
    shape_at: Any


def _lagrange_element_1d(cells, n_vert: int, n_elem: int, gp, order: int) -> _LineElement:
    """The degree-``order`` Lagrange line element (P1, P2, P3, ...)."""
    N, dN_dxi = _line_shape(gp, order)
    return _LineElement(
        elem_nodes=_elem_dof_nodes_1d(cells, n_vert, order),
        n_dof_nodes=n_vert + n_elem * (order - 1),
        shape_at=lambda h: (N, dN_dxi / h, None),
    )


def _hermite_element_1d(cells, n_vert: int, gp) -> _LineElement:
    r"""The C¹ cubic **Hermite** line element — the classical Euler-Bernoulli beam element.

    Two DOFs per vertex, ``(w, dw/dx)``, laid out node-major as ``dof = 2*node + {0: value,
    1: slope}``. Sharing the slope DOF between neighbouring elements is what makes the space C¹, so a
    fourth-order operator (``EI w'''' = q``) has a well-defined ``\int w'' v''`` weak form on it —
    the 1D counterpart of Argyris/Morley on triangles.

    shape functions on ``xi in [0,1]`` with ``x = x0 + h*xi`` (Hermite 1877; standard beam element,
    e.g. Hughes, *The Finite Element Method*, §1.16)::

        N1 = 1 - 3xi^2 + 2xi^3        N2 = h (xi - 2xi^2 + xi^3)
        N3 = 3xi^2 - 2xi^3            N4 = h (xi^3 - xi^2)

    ``N2``/``N4`` carry ``h`` because their DOF is the physical slope, not ``dw/dxi``.
    """
    xi = gp
    one = jnp.ones_like(xi)

    def shape_at(h):
        N = jnp.stack(
            [
                1.0 - 3.0 * xi**2 + 2.0 * xi**3,
                h * (xi - 2.0 * xi**2 + xi**3),
                3.0 * xi**2 - 2.0 * xi**3,
                h * (xi**3 - xi**2),
            ],
            axis=-1,
        )
        dN = jnp.stack(  # d/dx = (1/h) d/dxi
            [
                (-6.0 * xi + 6.0 * xi**2) / h,
                one - 4.0 * xi + 3.0 * xi**2,
                (6.0 * xi - 6.0 * xi**2) / h,
                3.0 * xi**2 - 2.0 * xi,
            ],
            axis=-1,
        )
        d2N = jnp.stack(  # d2/dx2 = (1/h^2) d2/dxi2
            [
                (-6.0 + 12.0 * xi) / h**2,
                (-4.0 + 6.0 * xi) / h,
                (6.0 - 12.0 * xi) / h**2,
                (6.0 * xi - 2.0) / h,
            ],
            axis=-1,
        )
        return N, dN, d2N

    # element -> its 4 global dofs: [w0, theta0, w1, theta1]
    elem_nodes = jnp.stack([2 * cells[:, 0], 2 * cells[:, 0] + 1, 2 * cells[:, 1], 2 * cells[:, 1] + 1], axis=1).astype(
        jnp.int32
    )
    return _LineElement(elem_nodes=elem_nodes, n_dof_nodes=2 * n_vert, shape_at=shape_at)


def _make_residual(
    domain: Any,
    volume_terms: List[Any],
    boundary_terms: Dict[str, List[Any]],
    *,
    n_nodes: int,
    vec: int,
    quad_degree: int,
    order: int = 1,
    space: str = "Lagrange",
    runtime_parameter_tags: Tuple[str, ...] = (),
    field_param_names: Any = frozenset(),
    neural_slots: Any = None,
) -> Any:
    """Build the *free* global residual ``R(u_flat) -> (n_dof*vec,)``.

    Covers the volume + boundary (Neumann/Robin) weak terms; Dirichlet is applied
    by the caller (symmetric elimination for the linear ``(A, b)``, row-replacement
    for the nonlinear residual).

    ``order`` selects the Lagrange degree; ``space="Hermite"`` selects the C¹ cubic beam element
    instead. ``n_nodes`` is the caller's *vertex* count; the residual is sized by the element's own
    dof count (see :class:`_LineElement`)."""
    verts = jnp.asarray(domain.mesh.points)[:, 0]
    cells = jnp.asarray(domain.mesh.cells_dict["line"], dtype=jnp.int32)  # (n_elem, 2) — the GEOMETRY
    n_vert, n_elem = int(verts.shape[0]), int(cells.shape[0])
    order = int(order)
    gp, gw = _line_quadrature(quad_degree)
    N_geom, _ = _line_shape(gp, 1)  # geometry stays LINE2: a straight element with a centred
    # midpoint has a constant Jacobian h, so the linear map is EXACT — subparametric, not an
    # approximation, and it keeps `h` a scalar per element.
    ctx = getattr(domain, "context", {}) or {}
    comp_offsets = jnp.arange(vec)

    # A degree-k Lagrange space adds k-1 interior dofs per element (layout: ALL vertices, then the
    # interior dofs element-major, so a vertex dof keeps its mesh-node index and the
    # boundary/Dirichlet node lookup needs no order awareness — a 1D boundary is an endpoint, hence
    # always a vertex). Hermite instead carries two dofs per vertex.
    element = (
        _hermite_element_1d(cells, n_vert, gp)
        if space == "Hermite"
        else _lagrange_element_1d(cells, n_vert, n_elem, gp, order)
    )
    elem_nodes = element.elem_nodes
    n_nodes = element.n_dof_nodes  # the residual is sized by DOF nodes, not mesh vertices

    # element-local -> global DOF map, node-major: dof = node*vec + comp
    cell_dofs = (elem_nodes[:, :, None] * vec + comp_offsets[None, None, :]).reshape(n_elem, -1)  # (n_elem, nen*vec)

    # precompute boundary (region, term, node_id) triples
    boundary_apps: List[Tuple[Any, int]] = []
    for region, terms in boundary_terms.items():
        nids = _region_node_ids(domain, region)
        for term in terms:
            for nid in nids:
                boundary_apps.append((term, int(nid)))

    def _pack_params(node_ids, args, dtype, width_default=1):
        return _pack_param_values(node_ids, args, dtype, runtime_parameter_tags, field_param_names, width_default)

    def _neural_table(args):
        return _neural_local_table(neural_slots, args)

    def _volume_local(geom_cell, u_local, expr, pvals=(), ntable=None):
        """Element residual ``(2*vec,)`` from the element's OWN dofs ``u_local`` ``(2, vec)``.

        Taking the local dofs rather than indexing a global vector is what makes the element
        Jacobian available: differentiating this w.r.t. ``u_local`` gives the ``(2*vec, 2*vec)``
        element matrix directly, so the global operator can be scattered sparsely instead of
        recovered by an ``O(N²)`` ``jacfwd`` of the global residual (see :func:`_sparse_jacobian`)."""
        xc = verts[geom_cell]  # (2,) — the element's endpoints carry the geometry
        h = xc[1] - xc[0]
        phys = (N_geom @ xc)[:, None]  # (n_quad, 1)
        N, dN_dx, d2N_dx2 = element.shape_at(h)
        local = {
            "physical_quad_points": phys,
            "shape_vals": N,
            "shape_grads": dN_dx[:, :, None],  # (n_quad, nen, 1)
            "cell_sol": u_local,  # (nen, vec)
            "tag": "fem_gauss",
            "surface": False,
            "domain_context": ctx,
            "trial_value_shape": (),
            "trial_vec": vec,
            "temporal_tags": (),
            "runtime_parameter_tags": runtime_parameter_tags,
            "volume_vars": pvals,
            "neural_coefficients": ntable,
        }
        if d2N_dx2 is not None:
            # (n_quad, nen, dim, dim) with dim=1 — what the evaluator's Hessian branch reads, so a
            # fourth-order form (a beam) has second derivatives of BOTH the trial and the test.
            local["shape_hess"] = d2N_dx2[:, :, None, None]
        return _integrate_term(domain, expr, local, gw * h)  # (nen*vec,)

    def residual(u_flat, args=None):
        u = u_flat.reshape(n_nodes, vec)
        _nt = _neural_table(args)
        R = jnp.zeros(n_nodes * vec, dtype=u_flat.dtype)

        # --- volume terms: vmap over the element INDEX (not the dof-node row) — a Hermite element's
        #     dof ids are not vertex ids, so the geometry must be gathered from `cells` separately ---
        for expr in volume_terms:
            elem_res = jax.vmap(
                lambda el, e=expr: _volume_local(
                    cells[el], u[elem_nodes[el]], e, _pack_params(cells[el], args, u_flat.dtype), _nt
                )
            )(jnp.arange(n_elem, dtype=jnp.int32))  # (n_elem, nen*vec)
            R = R.at[cell_dofs.reshape(-1)].add(elem_res.reshape(-1))

        # --- boundary terms: degenerate one-node "element" (shape val 1, weight 1) ---
        for expr, nid in boundary_apps:
            _bp = _pack_params(jnp.asarray([nid]), args, u_flat.dtype)
            contrib = _boundary_local(nid, u[nid : nid + 1], expr, u_flat.dtype, _bp, _nt)  # (vec,)
            R = R.at[nid * vec + comp_offsets].add(contrib.reshape(vec))

        return R

    def _boundary_local(nid, u_local, expr, dtype, pvals=(), ntable=None):
        """Boundary contribution ``(vec,)`` at node ``nid`` from its own dof ``u_local`` ``(1, vec)``."""
        local = {
            "physical_quad_points": jnp.asarray([[verts[nid]]]),
            "shape_vals": jnp.ones((1, 1), dtype=dtype),
            "shape_grads": jnp.zeros((1, 1, 1), dtype=dtype),
            "cell_sol": u_local,  # (1, vec)
            "tag": "fem_gauss",
            "surface": True,
            "domain_context": ctx,
            "trial_value_shape": (),
            "trial_vec": vec,
            "temporal_tags": (),
            "runtime_parameter_tags": runtime_parameter_tags,
            "volume_vars": pvals,
            "neural_coefficients": ntable,
        }
        return _integrate_term(domain, expr, local, jnp.ones((1,), dtype=dtype))  # (vec,)

    def sparse_jacobian(u_flat, args=None):
        """``dR/du`` as a **BCOO**, scattered from per-element blocks — never an ``O(N²)`` dense array.

        Each LINE2 element couples only its own ``2*vec`` dofs, so its Jacobian is a ``(2*vec, 2*vec)``
        block obtained by differentiating :func:`_volume_local` w.r.t. that element's dofs (vmapped over
        elements); a boundary term couples one node to itself, a ``(vec, vec)`` block. Emitting those
        blocks as triplets is the same element-scatter the 2D/3D native assembler does, and it is what
        lets a 1D problem scale past the few-thousand-node ceiling that a global ``jacfwd`` imposed
        (its ``(n_elem, n_dof, ...)`` intermediate exhausted GPU memory at ~10k nodes).
        """
        from jax.experimental import sparse as jsp

        u = u_flat.reshape(n_nodes, vec)
        _nt = _neural_table(args)
        idx, dat = [], []

        for expr in volume_terms:
            # (n_elem, nen*vec, nen, vec) -> (n_elem, nen*vec, nen*vec): the element matrices
            Ke = jax.vmap(
                lambda el, e=expr: jax.jacfwd(
                    lambda ul: _volume_local(cells[el], ul, e, _pack_params(cells[el], args, u_flat.dtype), _nt)
                )(u[elem_nodes[el]])
            )(jnp.arange(n_elem, dtype=jnp.int32))
            nen = elem_nodes.shape[1]
            Ke = Ke.reshape(n_elem, nen * vec, nen * vec)
            rows = jnp.broadcast_to(cell_dofs[:, :, None], Ke.shape)
            cols = jnp.broadcast_to(cell_dofs[:, None, :], Ke.shape)
            idx.append(jnp.stack([rows.reshape(-1), cols.reshape(-1)], axis=1))
            dat.append(Ke.reshape(-1))

        for expr, nid in boundary_apps:
            _bp = _pack_params(jnp.asarray([nid]), args, u_flat.dtype)
            Kb = jax.jacfwd(lambda ul: _boundary_local(nid, ul, expr, u_flat.dtype, _bp, _nt))(u[nid : nid + 1])
            Kb = Kb.reshape(vec, vec)
            dofs = nid * vec + comp_offsets
            rows = jnp.broadcast_to(dofs[:, None], (vec, vec))
            cols = jnp.broadcast_to(dofs[None, :], (vec, vec))
            idx.append(jnp.stack([rows.reshape(-1), cols.reshape(-1)], axis=1))
            dat.append(Kb.reshape(-1))

        nd = n_nodes * vec
        if not idx:
            return jsp.BCOO((jnp.zeros((0,), u_flat.dtype), jnp.zeros((0, 2), jnp.int32)), shape=(nd, nd))
        # duplicate (i, j) entries from shared nodes are summed by BCOO on matvec / todense
        return jsp.BCOO((jnp.concatenate(dat), jnp.concatenate(idx).astype(jnp.int32)), shape=(nd, nd))

    residual.sparse_jacobian = sparse_jacobian
    return residual


@partial(jax.jit, static_argnames=("shape", "in_place"))
def _dirichlet_bcoo_core(data, indices, b, dofs, vals, *, shape: Tuple[int, int], in_place: bool):
    """Fused symmetric Dirichlet elimination on BCOO arrays.

    Computes ``b - A @ e``, local diagonal scales ``s``, zeroes constrained rows/cols, and — when
    ``in_place`` (the incoming ``A`` already has ``unique_indices=True``) — updates existing
    constrained diagonal entries in place so sortedness/uniqueness are preserved without appending
    duplicates."""
    n = shape[0]
    A_in = jsp.BCOO((data, indices), shape=shape)
    e = jnp.zeros(n, b.dtype).at[dofs].set(vals)
    b_out = b - A_in @ e
    ii, jj = indices[:, 0], indices[:, 1]
    is_diag = ii == jj
    abs_data = jnp.abs(data)
    diag0 = jnp.zeros(n, abs_data.dtype).at[ii].add(jnp.where(is_diag, abs_data, 0.0))
    fallback = jnp.mean(abs_data) if data.shape[0] else jnp.asarray(1.0, abs_data.dtype)
    s_dofs = jnp.where(diag0[dofs] > 0.0, diag0[dofs], fallback)
    isd = jnp.zeros(n, dtype=bool).at[dofs].set(True)
    keep = (~isd[ii]) & (~isd[jj])
    zeroed = jnp.where(keep, data, jnp.zeros_like(data))
    b_out = b_out.at[dofs].set(vals * s_dofs.astype(b.dtype))
    if not in_place:
        return zeroed, b_out, s_dofs, None
    s_all = jnp.ones(n, diag0.dtype).at[dofs].set(s_dofs)
    out_data = jnp.where(is_diag & isd[ii], s_all[ii].astype(data.dtype), zeroed)
    has_diag = jnp.zeros(n, dtype=bool).at[ii].max(is_diag)
    return out_data, b_out, s_dofs, ~has_diag[dofs]


@jax.jit
def _append_diag_bcoo(data, indices, dofs, diag_vals):
    """Append ``(dofs, dofs, diag_vals)`` entries to BCOO buffers in one compiled kernel."""
    eye_idx = jnp.stack([dofs, dofs], axis=1).astype(indices.dtype)
    return jnp.concatenate([data, diag_vals.astype(data.dtype)]), jnp.concatenate([indices, eye_idx])


@jax.jit
def _append_indexed_diag_bcoo(data, indices, dofs, s_dofs, miss_idx):
    """Select missing ``(dofs[miss_idx], s_dofs[miss_idx])`` and append in one compiled kernel."""
    md = dofs[miss_idx]
    eye_idx = jnp.stack([md, md], axis=1).astype(indices.dtype)
    return jnp.concatenate([data, s_dofs[miss_idx].astype(data.dtype)]), jnp.concatenate([indices, eye_idx])


def _apply_dirichlet_symmetric(A, b, dirichlet_pairs: List[Tuple[int, float]]):
    """Symmetric Dirichlet elimination on a linear system ``A u = b``.

    Moves known columns to the RHS, then zeros the constrained rows *and* columns and pins the
    diagonal — so ``A`` stays symmetric (as in the 2D/3D path), unlike a row-only replacement.

    **The pinned row is SCALED to the local diagonal magnitude, not set to one.** On the sparse
    (BCOO) path the constrained equation is written ``s·u_i = s·g`` with ``s = |A_ii|`` before
    elimination (the mean ``|A|`` where that diagonal vanished), rather than the ``1·u_i = g`` a
    row replacement would give. The two are algebraically identical and the solution is unchanged
    -- but they are not equivalent numerically:

    a unit row sitting among rows of magnitude 1e5 is a badly scaled matrix, and the condition
    number it produces is felt directly by every iterative solver and preconditioner downstream.
    That is why this exists at all: the H(curl) / AMS stack cannot afford it. Keeping the pinned
    row at the local scale leaves the operator uniformly scaled.

    Two consequences worth knowing before "fixing" this back:

    * ``A[i, i]`` on a pinned row is **not 1.0**. A test that identifies pinned rows by that value
      is reading a convention, not a property -- identify them by structure instead (every
      off-diagonal zero, diagonal non-zero), which is what "this row pins exactly this DOF" means.
    * ``b[i]`` carries ``s·g``, not ``g``. Read the imposed value off the SOLUTION, never off the
      load vector.

    The dense fallback below still uses a unit diagonal: it exists for small systems that go to a
    direct solve, where scaling buys nothing."""
    if not dirichlet_pairs:
        return A, b
    dedup = {int(p[0]): p[1] for p in dirichlet_pairs}
    dofs_np = np.fromiter(dedup.keys(), dtype=np.int32, count=len(dedup))
    b_arr = jnp.asarray(b)
    if hasattr(A, "indices"):  # BCOO (native 2D/3D assembler) — keep it sparse, never densify
        dofs = jnp.asarray(dofs_np, dtype=jnp.int32)
        vals = jnp.asarray(list(dedup.values()), dtype=b_arr.dtype)
        in_place = bool(getattr(A, "unique_indices", False))
        out_data, b_out, s_dofs, missing = _dirichlet_bcoo_core(
            A.data,
            A.indices,
            b_arr,
            dofs,
            vals,
            shape=tuple(int(s) for s in A.shape),
            in_place=in_place,
        )
        if in_place:
            if not isinstance(missing, jax.core.Tracer):
                miss_np = np.asarray(missing)
                if not bool(miss_np.any()):
                    return (
                        jsp.BCOO(
                            (out_data, A.indices),
                            shape=A.shape,
                            indices_sorted=bool(getattr(A, "indices_sorted", False)),
                            unique_indices=True,
                        ),
                        b_out,
                    )
                if bool(getattr(A, "indices_sorted", False)) and _is_cpu_array(out_data) and _is_cpu_array(A.indices):
                    miss_d = dofs_np[miss_np]
                    miss_s_np = np.asarray(s_dofs, dtype=out_data.dtype)[miss_np]
                    order = np.argsort(miss_d)
                    miss_d = miss_d[order]
                    miss_s_np = miss_s_np[order]
                    idx_np = np.asarray(A.indices)
                    stride = int(A.shape[1])
                    keys = idx_np[:, 0].astype(np.int64) * stride + idx_np[:, 1]
                    mkeys = miss_d.astype(np.int64) * stride + miss_d
                    pos = np.searchsorted(keys, mkeys)
                    new_dat = jnp.asarray(np.insert(np.asarray(out_data), pos, miss_s_np))
                    new_idx = jnp.asarray(np.insert(idx_np, pos, np.stack([miss_d, miss_d], axis=1), axis=0))
                    return jsp.BCOO((new_dat, new_idx), shape=A.shape, indices_sorted=True, unique_indices=True), b_out
                miss_idx = jnp.asarray(np.flatnonzero(miss_np), dtype=jnp.int32)
                new_data, new_idx = _append_indexed_diag_bcoo(out_data, A.indices, dofs, s_dofs, miss_idx)
                return jsp.BCOO((new_data, new_idx), shape=A.shape), b_out
            new_data, new_idx = _append_diag_bcoo(
                out_data,
                A.indices,
                dofs,
                jnp.where(missing, s_dofs.astype(out_data.dtype), jnp.zeros_like(s_dofs, dtype=out_data.dtype)),
            )
            return jsp.BCOO((new_data, new_idx), shape=A.shape), b_out
        new_data, new_idx = _append_diag_bcoo(out_data, A.indices, dofs, s_dofs)
        return jsp.BCOO((new_data, new_idx), shape=A.shape), b_out
    dofs = jnp.asarray(dofs_np, dtype=jnp.int32)
    vals = jnp.asarray(list(dedup.values()), dtype=b_arr.dtype)
    b_arr = b_arr - A[:, dofs] @ vals  # carry the known columns to the load
    A = A.at[dofs, :].set(0.0).at[:, dofs].set(0.0).at[dofs, dofs].set(1.0)
    b_arr = b_arr.at[dofs].set(vals)
    return A, b_arr


def dirichlet_projection(dirichlet_pairs: List[Tuple[int, float]]):
    """``(dofs, vals, project)`` for symmetric Dirichlet elimination on a residual path.

    ``project(u)`` is ``P(u) = M·u + (I−M)·g`` — the projection onto the constraint set, with ``M``
    the mask that is 0 on constrained DOFs. Evaluating the free residual at ``P(u)`` rather than at
    ``u`` is what zeroes the constrained *columns* of the tangent; see
    :func:`_apply_dirichlet_projected`."""
    dofs = jnp.asarray([p[0] for p in dirichlet_pairs], dtype=jnp.int32)
    vals = jnp.asarray([p[1] for p in dirichlet_pairs])

    def project(u_flat):
        u_flat = jnp.asarray(u_flat)
        return u_flat.at[dofs].set(vals.astype(u_flat.dtype))

    return dofs, vals, project


def dirichlet_lift_start(residual_free, jacobian_free, project, dofs, diagonal_free=None):
    """The starting step for Newton on a Dirichlet-eliminated residual: ``u0 -> (res, jac, gap)``.

    The eliminated residual evaluates the free one at ``P(u)``, so Newton from a ``u0`` that violates the
    prescribed values starts at ``P(u0)``: the boundary DOFs jump to ``g`` while their neighbours stay where
    they were. For a large prescribed displacement on a finite-strain material that inverts the cells next
    to the boundary (``ln J`` -> NaN) before the first step. Row-replacement codes do not have this
    problem: their first step is the linearisation at ``u0`` itself, which carries the boundary increment
    ``g - u0`` into the interior through the coupling block.

    This builds that step without giving up the symmetric elimination: the affine model
    ``R_hat(v) = R_free(u0) + J_free(u0) (v - u0)``, eliminated the same way (evaluated at ``P(u)``, tangent
    ``M J(u0) M + (I - M)``). Being affine, one step of any Newton driver solves it exactly; its root is the
    linearised response to the boundary increment, which then starts the real solve. ``gap`` is
    ``max |P(u0) - u0|``: zero when the start already satisfies the prescribed values (a diagnostic; the
    caller decides statically whether to take the step).

    ``residual_free(u)``, ``jacobian_free(u)`` (an assembled BCOO) and ``project(u)`` take the state alone
    (close over any runtime args); ``dofs`` are the constrained DOFs.

    ``diagonal_free(u)`` (the free tangent's diagonal) makes the step matrix-free (``jno.fem(matrix_free=True)``):
    nothing is assembled, and the tangent handed on is a handle flagged ``matrix_free`` that carries the
    eliminated diagonal as ``.diag``, which a default Newton preconditions its JVPs with."""
    from .fem_utils import bcoo_eliminate_dirichlet

    def start(u0):
        u0 = jnp.asarray(u0)
        target = project(u0)
        r0, lin = jax.linearize(residual_free, u0)

        def res(u):
            u = jnp.asarray(u)
            return (r0 + lin(project(u) - u0)).at[dofs].set(u[dofs] - target[dofs])

        if diagonal_free is not None:
            d0 = jnp.asarray(diagonal_free(u0)).reshape(-1).at[dofs].set(1.0)

            def jac(u):
                raise NotImplementedError("a matrix-free lift step assembles no tangent")  # pragma: no cover

            jac.matrix_free, jac.diag = True, (lambda u: d0)
            return res, jac, jnp.max(jnp.abs(target - u0))
        j0 = bcoo_eliminate_dirichlet(jacobian_free(u0), dofs)
        return res, (lambda u: j0), jnp.max(jnp.abs(target - u0))

    return start


def _apply_dirichlet_projected(residual_free, dirichlet_pairs: List[Tuple[int, float]]):
    """Wrap a free residual so the constrained system is eliminated **symmetrically**:

        R(u) = M · R_free(P(u))  +  (I − M) · (u − g)

    The constrained rows still read ``u[d] − g``, so the root is exactly the one row-replacement
    finds. The difference is the *columns*: evaluating ``R_free`` at the projected point makes
    ``∂R/∂u = M · J(P(u)) · M + (I − M)`` — **symmetric** whenever the free operator is, where plain
    row replacement leaves the constrained columns populated and hands every direct backend a matrix
    that fails its (deliberately bitwise) symmetry test, so an SPD problem is factored as a general
    LU. It also puts ``cg``/``minres`` back in reach.

    No requirement on the starting iterate: the projection *is* the lift that
    :func:`_apply_dirichlet_symmetric` performs with ``b − A@e`` on the linear path, so an ``x0`` that
    violates the boundary values is handled exactly. If anything the iteration is better conditioned —
    ``R_free`` is now always sampled at a point that satisfies the BC.

    ``residual_free`` takes the state ALONE. That single-argument contract is deliberate: this helper
    is shared with the non-nodal and native assemblers, whose free residuals have *different* trailing
    signatures (``R(u, args)`` in one, ``R(u, t=0.0, args=None)`` in the other) — so a wrapper that
    forwarded a second positional would bind it to ``t`` in the native case and silently evaluate the
    form at the wrong time rather than fail. A caller that needs runtime args closes over them and
    wraps per call, ``_apply_dirichlet_projected(lambda uu: free(uu, args), pins)(u)``, which is what
    the parametric paths here and in ``fem_nonnodal`` do."""
    if not dirichlet_pairs:
        return residual_free
    dofs, vals, project = dirichlet_projection(dirichlet_pairs)

    def residual(u_flat):
        u_flat = jnp.asarray(u_flat)
        R = residual_free(project(u_flat))
        return R.at[dofs].set(u_flat[dofs] - vals.astype(u_flat.dtype))

    return residual


def _sparse_dirichlet_jacobian(residual_obj, dirichlet_pairs: List[Tuple[int, float]]):
    """``(u, args) -> BCOO``: the assembled tangent of the Dirichlet-eliminated residual.

    The matrix-level companion of :func:`_apply_dirichlet_projected` — the free tangent comes from the
    residual's own element scatter (``sparse_jacobian``), evaluated at the PROJECTED state, with the
    pinned rows *and columns* eliminated. That is exactly what differentiating
    ``M·R_free(P(u)) + (I−M)(u−g)`` gives, and it keeps the tangent symmetric when the form is.

    ``newton_direct`` documents its tangent as an **assembled BCOO**. 1-D handed it a global
    ``jax.jacfwd`` instead, which is ``O(N^2)`` on the one dimension where node counts are meant to be
    large, and — inside the Newton ``lax.while_loop`` — fatal: ``sparse_lu_solve`` then reaches
    ``BCOO.fromdense`` on a tracer, whose ``nse`` cannot be concrete, so every
    ``newton(direct=True)`` solve died with a ``ConcretizationTypeError``.
    """
    if not dirichlet_pairs:

        def jacobian_free(u, args=None):
            return residual_obj.sparse_jacobian(jnp.asarray(u), args)

        return jacobian_free
    dofs, _vals, project = dirichlet_projection(dirichlet_pairs)

    def jacobian(u, args=None):
        # At the PROJECTED state, to match where `_apply_dirichlet_projected` samples the free form.
        A = residual_obj.sparse_jacobian(project(u), args)
        return bcoo_eliminate_dirichlet(A, dofs)

    return jacobian


# --------------------------------------------------------------------------
# public entry: assemble a 1D problem into (op, mode) for the FEM container
# --------------------------------------------------------------------------
def assemble_fem_1d(
    domain: Any,
    volume_terms: List[Any],
    boundary_terms: Dict[str, List[Any]],
    dirichlet_values: Dict[str, Any],
    ic_residuals: List[Any],
    *,
    vec: int,
    quad_degree: int,
    order: int = 1,
    space: str = "Lagrange",
    rotation_bcs: Any = None,
) -> Tuple[Any, str]:
    """Assemble a 1D (``LINE2``) weak form into ``(op, mode)`` for :class:`FEM`.

    ``space="Hermite"`` selects the C1 cubic beam element (two dofs per vertex, ``(w, dw/dx)``)
    instead of Lagrange; ``rotation_bcs`` then carries the essential ``u.dn(region) - s`` slope
    conditions that clamp an end.

    ``mode`` is ``"linear"`` (``op = (A, b)``), ``"nonlinear"`` (``op`` a
    :class:`FemResidualOperator`), or ``"transient"`` (``op`` a ``SemidiscreteTimeBlock``).
    """
    from ...trace import FemLinearSystem, FemResidualOperator
    from .weak_form import _contains_temporal_derivative, _is_obviously_nonlinear_in_unknown

    vec = int(vec)

    # ---- runtime parameters: the differentiable-inverse path. A `jno.np.parameter` in the form makes
    # the system PARAMETRIC -- the operator and load are re-formed from the runtime args on every call
    # and stay differentiable in them, so `crux.solve` can recover the parameter from data. Collected
    # with the same helpers the 2D/3D and non-nodal assemblers use, so scalar and nodal-field
    # parameters behave identically across dimensions. ----
    runtime_parameter_tags, field_param_names, _neural, _param_and_neural_exprs = _param_context(
        volume_terms, boundary_terms
    )

    # Neural coefficients (``jno.nn.wrap(net)`` inside the weak form). They deliberately stay OUT of
    # ``runtime_parameter_tags``: a weight pytree is cell-independent, so unlike a scalar/field
    # parameter a network never enters the per-cell ``volume_vars`` — the kernel re-evaluates it at the
    # quad points from the ``{name: module}`` table instead. Its weights still ride ``args`` as a
    # ``ModelWeights`` slot, which is what makes ∂solve/∂weights flow. Same three touch-points as the
    # native and non-nodal assemblers (collect / merge into the operator exprs / per-call table).
    # NOTE: a nodal field parameter is interpolated with the element's own shape functions, so its nodal
    # layout must match the trial's — a P1 parameter field cannot ride a LINE3 element. No guard is needed
    # here: `jno.np.parameter(<symbol>)` already refuses a non-P1 symbol at construction, which is the
    # earlier and better place to catch it.

    # P2 adds a midpoint dof per element, so the dof count is NOT the vertex count. Publishing the
    # dof coordinates is what makes `fem.points` line up with the solution vector (the same
    # contract the 2D/3D P2 path already has).
    n_nodes, dof_coords = dof_layout_1d(domain, order, space=space)
    ndof = n_nodes * vec
    domain._fem_native_dof_points = dof_coords
    if space == "Lagrange":
        # The per-field records the basis-aware cross-remesh transfer reads (dof coords, element order,
        # P{k} connectivity aligned with the P1 base mesh). Publishing them is what lets a 1D transient
        # ride the adaptive remesher, which otherwise refuses for want of a "native nodal-Lagrange
        # assembly". Deliberately NOT published for Hermite: its dofs are (value, slope) pairs, which
        # the Lagrange-tabulating transfer cannot interpolate — better absent, so it fails loud.
        _publish_field_records_1d(domain, [dof_coords], [order], [_elem_dof_nodes_1d_np(domain, order)])
    all_terms = list(volume_terms) + [t for ts in boundary_terms.values() for t in ts]

    if any(_contains_temporal_derivative(t) for t in all_terms):
        return _assemble_1d_transient(
            domain,
            volume_terms,
            boundary_terms,
            dirichlet_values,
            ic_residuals,
            vec=vec,
            quad_degree=quad_degree,
            order=order,
            space=space,
            rotation_bcs=rotation_bcs,
        )

    if ic_residuals:
        raise ValueError("jno.fem: an initial condition was given but the 1D weak form has no time derivative.")

    dirichlet_pairs = (
        hermite_dirichlet_dofs(domain, dirichlet_values, rotation_bcs)
        if space == "Hermite"
        else _dirichlet_dofs(domain, dirichlet_values, vec)
    )
    residual_free = _make_residual(
        domain,
        volume_terms,
        boundary_terms,
        n_nodes=n_nodes,
        vec=vec,
        quad_degree=quad_degree,
        order=order,
        space=space,
        runtime_parameter_tags=runtime_parameter_tags,
        field_param_names=field_param_names,
        neural_slots=_neural,
    )

    nonlinear = any(_is_obviously_nonlinear_in_unknown(domain, t) for t in all_terms)
    if nonlinear:
        # The residual already re-evaluates its coefficients from ``args`` (that is what made the linear
        # path parametric), and ``FemResidualOperator`` takes ``R(u, args)`` — so a parameter or network
        # in a NONLINEAR form threads with no extra machinery: Newton runs on R(·, θ) and the implicit
        # derivative gives ∂u/∂θ. The jacobian_fn is the element-scattered BCOO, not a global jacfwd:
        # the matrix-free Newton-Krylov default never calls it, but `newton(direct=True)` does — from
        # inside a `lax.while_loop`, where a dense tangent cannot be sparsified (see
        # :func:`_sparse_dirichlet_jacobian`).
        def res_p(u, args=None):
            return _apply_dirichlet_projected(lambda uu: residual_free(uu, args), dirichlet_pairs)(jnp.asarray(u))

        op = FemResidualOperator(
            residual_fn=res_p,
            jacobian_fn=_sparse_dirichlet_jacobian(residual_free, dirichlet_pairs),
            size=ndof,
            runtime_parameter_exprs=_param_and_neural_exprs,
        )
        op.dirichlet_dofs = _essential_dofs(dirichlet_pairs)  # left alone by an extrapolating driver
        return op, "nonlinear"

    # linear: R(u) = A u - b  ->  A = dR/du, b = -R(0), then symmetric Dirichlet.
    # A is scattered from per-element blocks (BCOO), not recovered by a global jacfwd — see
    # `sparse_jacobian`. Memory is O(nnz) instead of O(N²), which is what lets a 1D problem run
    # at the node counts 1D actually wants.
    zeros = jnp.zeros(ndof)

    def _system(args=None):
        A = residual_free.sparse_jacobian(zeros, args)
        b = -residual_free(zeros, args)
        return _apply_dirichlet_symmetric(A, b, dirichlet_pairs)

    A0, b0 = _system(None)
    if not _param_and_neural_exprs:
        return (compress_eager(A0), b0), "linear"
    # Parametric: re-form A(θ), b(θ) from the runtime args per call, so ∂u/∂θ flows through the solve.
    # Dirichlet elimination couples A and b (known columns move to the load), so each accessor assembles
    # the pair and takes its half — correct by construction, at the cost of assembling twice per call.
    return (
        FemLinearSystem(
            A0,
            b0,
            operator_fn=lambda args: _system(args)[0],
            rhs_fn=lambda args: _system(args)[1],
            runtime_parameter_exprs=_param_and_neural_exprs,
        ),
        "linear",
    )


def _stack_initial_conditions_1d(domain, ic_residuals, pts, ndof: int, vec: int):
    """Combine every initial-condition residual into one ``(ndof,)`` initial state.

    A vector field is usually given one IC *per component* (``u(initial)[i] - g_i``), and each renders
    as a full-length vector that is zero outside its own stripe. Taking only ``ic_residuals[0]`` — as
    this path used to — silently left every other component at zero; overwriting with each in turn
    would blank the earlier ones. Each IC writes only the dofs it addresses, so per-component and
    all-component forms combine, and a later all-component IC still overrides."""
    from ..._fem import _bare, _ic_component, _ic_value_at_nodes

    state0 = jnp.zeros(ndof)
    for ic in ic_residuals:
        bare = _bare(ic)
        val = jnp.asarray(_ic_value_at_nodes(bare, domain, pts, ndof, vec), state0.dtype)
        comp = _ic_component(bare)
        state0 = state0.at[comp::vec].set(val[comp::vec]) if comp is not None else val
    return state0


def _hermite_initial_state_1d(domain, ic_residuals, quad_degree: int):
    """The initial state on the Hermite (value, slope) DOFs: the L2 projection of the initial value.

    A Hermite DOF pair is ``(w, dw/dx)``, so reading ``g`` at the vertices would fill only the value DOFs
    and leave every slope at zero -- a kinked start whose stiff modes a time march then has to damp. The
    projection ``M s0 = (g, N_i)`` takes the slopes from ``g`` as well, and reproduces any cubic exactly."""
    from jax.experimental import sparse as _jsp

    from ..._fem import _bare, _ic_value_at_nodes
    from .linear import sparse_lu_solve

    verts = jnp.asarray(domain.mesh.points)[:, 0]
    cells = jnp.asarray(domain.mesh.cells_dict["line"], dtype=jnp.int32)
    n_vert = int(verts.shape[0])
    gp, gw = _line_quadrature(max(int(quad_degree), 8))
    element = _hermite_element_1d(cells, n_vert, gp)
    x0, h = verts[cells[:, 0]], verts[cells[:, 1]] - verts[cells[:, 0]]
    xq = (x0[:, None] + h[:, None] * gp[None, :]).reshape(-1)  # (n_elem * n_quad,)
    g = jnp.zeros_like(xq)
    for ic in ic_residuals:
        g = jnp.asarray(_ic_value_at_nodes(_bare(ic), domain, xq[:, None], int(xq.shape[0]), 1), xq.dtype)
    g = g.reshape(cells.shape[0], -1)
    N = jax.vmap(lambda hh: element.shape_at(hh)[0])(h)  # (n_elem, n_quad, 4)
    wq = gw[None, :] * h[:, None]
    Me = jnp.einsum("eq,eqi,eqj->eij", wq, N, N)
    be = jnp.einsum("eq,eq,eqi->ei", wq, g, N)
    dofs = element.elem_nodes  # (n_elem, 4)
    rows = jnp.broadcast_to(dofs[:, :, None], Me.shape).reshape(-1)
    cols = jnp.broadcast_to(dofs[:, None, :], Me.shape).reshape(-1)
    ndof = element.n_dof_nodes
    M = _jsp.BCOO((Me.reshape(-1), jnp.stack([rows, cols], axis=1)), shape=(ndof, ndof)).sum_duplicates()
    b = jnp.zeros(ndof, xq.dtype).at[dofs.reshape(-1)].add(be.reshape(-1))
    return sparse_lu_solve(M, b)


def _apply_dirichlet_transient(M, A, c, dirichlet_pairs: List[Tuple[int, float]]):
    """Apply Dirichlet to a semidiscrete linear block ``M u̇ + A u = c``.

    ``A``/``c`` get symmetric elimination (so ``A`` stays symmetric); ``M`` has the
    constrained rows *and* columns zeroed (no diagonal) so the constrained DOFs
    carry no time derivative and the row equation reduces to ``u[d] = g``."""
    A, c = _apply_dirichlet_symmetric(A, c, dirichlet_pairs)
    if dirichlet_pairs:
        dofs = jnp.asarray([p[0] for p in dirichlet_pairs], dtype=jnp.int32)
        M = bcoo_zero_rows_cols(M, dofs) if hasattr(M, "indices") else M.at[dofs, :].set(0.0).at[:, dofs].set(0.0)
    return M, A, c


def _assemble_1d_transient(
    domain,
    volume_terms,
    boundary_terms,
    dirichlet_values,
    ic_residuals,
    *,
    vec,
    quad_degree,
    order=1,
    space="Lagrange",
    rotation_bcs=None,
):
    """Assemble a first-order transient 1D weak form into a ``SemidiscreteTimeBlock``.

    Splits the volume terms into a temporal part (``u_t``) and a spatial part: the
    temporal part becomes the mass matrix ``M`` (rewriting ``u_t`` -> ``u`` via
    ``_strip_temporal_trial_derivative``); the spatial part + boundary terms become
    the operator. Linear -> ``M``/``A`` payload; nonlinear -> ``mass``/``residual``/
    ``jacobian`` callables. ``space="Hermite"`` marches the C1 beam element: its (value, slope) DOFs, the
    beam supports of :func:`hermite_dirichlet_dofs`, and an L2-projected initial state."""
    from ..._fem import _bare
    from .backend_blocks import SemidiscreteTimeBlock
    from .solver_helper import max_temporal_derivative_order as _mto
    from .time_route import _infer_time_window, _strip_temporal_trial_derivative
    from .weak_form import (
        _apply_sign,
        _contains_temporal_derivative,
        _is_obviously_nonlinear_in_unknown,
        _split_additive_terms,
    )

    # P2 adds a midpoint dof per element, so the dof count is NOT the vertex count. Publishing the
    # dof coordinates is what makes `fem.points` line up with the solution vector (the same
    # contract the 2D/3D P2 path already has).
    hermite = space == "Hermite"
    # The C1 beam is the 1-D vertex family: its step takes the sparse-direct solve, as Hermite/Argyris/Morley
    # do in 2-D (see `compose_transient_step_solvers`); the Krylov default returned NaN on a u_tt beam.
    domain._fem_prefer_direct = hermite
    n_nodes, dof_coords = dof_layout_1d(domain, order, space=space)
    ndof = n_nodes * vec
    domain._fem_native_dof_points = dof_coords
    _tags, _fields, _neural, _param_exprs = _param_context(volume_terms, boundary_terms)
    _res_kw = dict(n_nodes=n_nodes, vec=vec, quad_degree=quad_degree, order=order, space=space)

    def _essential_pairs():
        if hermite:
            return hermite_dirichlet_dofs(domain, dirichlet_values, rotation_bcs)
        return _dirichlet_dofs(domain, dirichlet_values, vec)

    def _initial(ics):
        if hermite:
            return _hermite_initial_state_1d(domain, ics, quad_degree)
        return _stack_initial_conditions_1d(domain, ics, jnp.asarray(dof_coords), ndof, vec)

    # Split each weak constraint into additive sub-terms first, so the temporal
    # term (u_t * phi) can be separated from the spatial terms in the same sum.
    sub_terms = [
        _apply_sign(domain, sign, sub) for bare in volume_terms for sign, sub in _split_additive_terms(domain, bare)
    ]
    from .weak_form_helpers import refuse_mixed_temporal_group

    for _t in sub_terms:
        refuse_mixed_temporal_group(_t, where="jno.fem (1-D)")
    temporal_terms = [t for t in sub_terms if _contains_temporal_derivative(t)]
    spatial_terms = [t for t in sub_terms if not _contains_temporal_derivative(t)]
    if not temporal_terms:
        raise ValueError("jno.fem: a transient 1D weak form must contain a temporal-derivative term (u_t * phi).")

    # === second-order-in-time (u_tt): the augmented first-order block y = [u; v], v = u̇, integrated
    #     by the trapezoidal (θ=½) rule — the 1D analogue of the native _assemble_second_order_time. ===
    if max((_mto(t) for t in temporal_terms), default=1) >= 2:
        # A nonlinear SPATIAL operator (sine-Gordon, cubic Klein-Gordon, a nonlinear string) is carried by
        # the residual/jacobian form of the same augmented block, exactly as the native path does — see
        # the ``nonlinear_spatial`` branch below. The temporal side must stay linear either way: M2 and C
        # are matrices, so a state-dependent inertia or damping has no representation here.
        nonlinear_spatial = any(_is_obviously_nonlinear_in_unknown(domain, t) for t in spatial_terms)
        # The TEMPORAL side must stay linear whatever the spatial side does: M2 and C are extracted as
        # matrices via ``sparse_jacobian(0)``, so a state-dependent inertia or damping would be silently
        # linearised about u=0 and integrated as a constant — a wrong answer with no error. Checked
        # unconditionally, NOT only when the spatial part is nonlinear, or the linear-spatial case keeps
        # that silent path open.
        if any(_is_obviously_nonlinear_in_unknown(domain, t) for t in temporal_terms):
            raise NotImplementedError(
                "jno.fem: a state-dependent MASS or DAMPING on a second-order-in-time 1D form is not "
                "supported — the augmented block carries M2 and C as matrices, so a c(u) there would be "
                "frozen at its u=0 value. A nonlinear SPATIAL operator (u_tt + N(u) = f) IS supported."
            )

        def _strip_n(t, k):
            for _ in range(k):
                t = _strip_temporal_trial_derivative(t)
            return t

        z = jnp.zeros(ndof)
        m2_terms = [_strip_n(t, 2) for t in temporal_terms if _mto(t) >= 2]  # u_tt·φ ⇒ mass M2
        d_terms = [_strip_n(t, 1) for t in temporal_terms if _mto(t) == 1]  # u_t·φ ⇒ damping C (optional)
        M2 = _make_residual(domain, m2_terms, {}, **_res_kw).sparse_jacobian(z)
        from jax.experimental import sparse as _jsp

        Cmat = (
            _make_residual(domain, d_terms, {}, **_res_kw).sparse_jacobian(z)
            if d_terms
            # an absent damping term is the EMPTY BCOO, not a dense zero block — a dense (ndof, ndof)
            # of zeros would reintroduce the O(N²) allocation this whole path exists to avoid
            else _jsp.BCOO((jnp.zeros((0,), z.dtype), jnp.zeros((0, 2), jnp.int32)), shape=(ndof, ndof))
        )
        spatial_res2 = _make_residual(domain, spatial_terms, boundary_terms, **_res_kw)
        # Compose the augmented 2n system SPARSELY. M2/C/K are BCOO (per-element scatter), so ``jnp.block``
        # and ``.at[]`` are both unavailable here — the former cannot mix sparse with dense at all, and
        # BCOO has no ``.at[]``. Reuse the same three helpers the native u_tt path uses, so the 1D and
        # native augmented systems are assembled and constrained by identical code.
        #   [M2  0 ] [u']   [ 0   -M2] [u]   [0]
        #   [0   M2] [v'] + [ K    C ] [v] = [F]
        from ..._fem import _bcoo_block

        n = ndof
        M_aug = _bcoo_block([(M2, 0, 0, 1.0), (M2, n, n, 1.0)], (2 * n, 2 * n), z.dtype)
        dpairs = _essential_pairs()
        dd = dg = aug_d = None
        if dpairs:  # u[d]=g (constant) on displacement rows, v[d]=0 on velocity rows
            dd = jnp.asarray([p[0] for p in dpairs], dtype=jnp.int32)
            dg = jnp.asarray([p[1] for p in dpairs], dtype=z.dtype)
            aug_d = jnp.concatenate([dd, dd + n])  # the constrained rows in BOTH blocks
            M_aug = bcoo_zero_rows(M_aug, aug_d)  # mass rows are algebraic -> zeroed
        # the initial state lives on the DOF nodes, which for P2 include the element midpoints
        # displacement IC u(0)=u0 and optional velocity IC u̇(0)=v0, each split by temporal order and
        # then combined per addressed component (a vector field carries one IC per component)
        u0 = _initial([ic for ic in ic_residuals if _mto(_bare(ic)) < 1])
        v0 = _initial([ic for ic in ic_residuals if _mto(_bare(ic)) >= 1])
        u0, v0 = jnp.asarray(u0, z.dtype), jnp.asarray(v0, z.dtype)
        if dpairs:
            u0, v0 = u0.at[dd].set(dg), v0.at[dd].set(0.0)
        t0, t1, dt = _infer_time_window(domain)
        common2 = dict(
            backend="transient",
            mode="implicit",
            time_order=2,
            spatial_kind="weak_form",
            state0=jnp.concatenate([u0, v0]),
            t0=t0,
            t1=t1,
            dt=dt,
            eval_context=getattr(domain, "_fem_eval_context", {}) or {},
            metadata={"theta": 0.5, "second_order": True},
        )
        if nonlinear_spatial:
            # Newton on the augmented residual ``M_aug ẏ + R_aug(y) = 0`` with
            # ``R_aug(y) = [−M2 v ; N(u) + C v]``, ``N(u) = S(u) − F`` the 1D nonlinear spatial residual.
            # Identical in shape to the native u_tt nonlinear path, so the two cannot drift. The θ=½
            # stepper still applies, which is what keeps an undamped nonlinear wave from bleeding energy.
            def _residual_aug(y, t=0.0, args=None):
                y = jnp.asarray(y).reshape(-1)
                u_, v_ = y[:n], y[n:]
                r = jnp.concatenate([-(M2 @ v_), jnp.asarray(spatial_res2(u_, args)).reshape(-1) + (Cmat @ v_)])
                if dpairs:  # u[d] = g on the displacement rows, v[d] = 0 on the velocity rows
                    r = r.at[dd].set(u_[dd] - dg).at[dd + n].set(v_[dd])
                return r

            def _jacobian_aug(y, t=0.0, args=None):
                # ∂N/∂u at the CURRENT state, scattered per element (never a global dense jacfwd), then
                # composed into the augmented block by the same helper the linear branch uses.
                jn = spatial_res2.sparse_jacobian(jnp.asarray(y).reshape(-1)[:n], args)
                A = _bcoo_block([(M2, 0, n, -1.0), (jn, n, 0, 1.0), (Cmat, n, n, 1.0)], (2 * n, 2 * n), z.dtype)
                return bcoo_set_dirichlet_rows(A, aug_d) if dpairs else A

            block = SemidiscreteTimeBlock(
                mass=lambda t, args=None, _M=M_aug: _M,
                residual=_residual_aug,
                jacobian=_jacobian_aug,
                **common2,
            )
            return block, "transient"

        K = spatial_res2.sparse_jacobian(z)
        F = -spatial_res2(z)  # spatial load + natural-BC load
        A_aug = _bcoo_block([(M2, 0, n, -1.0), (K, n, 0, 1.0), (Cmat, n, n, 1.0)], (2 * n, 2 * n), z.dtype)
        c_aug = jnp.concatenate([jnp.zeros((n,), z.dtype), F])
        if dpairs:
            A_aug = bcoo_set_dirichlet_rows(A_aug, aug_d)  # -> identity rows (columns kept)
            c_aug = c_aug.at[dd].set(dg).at[dd + n].set(0.0)
        block = SemidiscreteTimeBlock(M=M_aug, A=A_aug, affine_bias=c_aug, **common2)
        return block, "transient"

    mass_terms = [_strip_temporal_trial_derivative(t) for t in temporal_terms]

    dirichlet_pairs = _essential_pairs()
    # the initial state lives on the DOF nodes, which for P2 include the element midpoints
    state0 = _initial(ic_residuals)
    t0, t1, dt = _infer_time_window(domain)

    # The MASS must be parameter-free. It is assembled once, outside the per-args re-forming, so a
    # parameter sitting on `u_t * phi` would be read at its zero placeholder and silently baked in --
    # a wrong answer with no error. Same rule the 2D/3D path documents; here it is enforced.
    _mass_tags, _, _mass_slots, _ = _param_context(mass_terms, {})
    if _mass_tags or _mass_slots.all_names:
        raise NotImplementedError(
            "jno.fem: a runtime parameter or neural coefficient on the 1D transient MASS term "
            f"({sorted(set(_mass_tags) | set(_mass_slots.all_names))}) is not supported — the mass is "
            "assembled once, so a parameter there would be silently frozen. Put the parameter on the "
            "spatial operator or the load instead."
        )
    mass_res = _make_residual(domain, mass_terms, {}, **_res_kw)
    spatial_res = _make_residual(
        domain,
        spatial_terms,
        boundary_terms,
        **_res_kw,
        runtime_parameter_tags=_tags,
        field_param_names=_fields,
        neural_slots=_neural,
    )

    all_terms = spatial_terms + [t for ts in boundary_terms.values() for t in ts]
    nonlinear = any(_is_obviously_nonlinear_in_unknown(domain, t) for t in all_terms)

    M = mass_res.sparse_jacobian(jnp.zeros(ndof))

    common = dict(
        backend="transient",
        mode="implicit",
        time_order=1,
        spatial_kind="weak_form",
        state0=state0,
        t0=t0,
        t1=t1,
        dt=dt,
        eval_context=getattr(domain, "_fem_eval_context", {}) or {},
    )

    if nonlinear:
        # M(t) u̇ + R(u, args) = 0 with R the (Dirichlet-enforced) spatial residual, re-evaluated at the
        # runtime args each step — so a parameter threads a nonlinear transient too (the mass stays
        # parameter-free, guarded above).
        def res_pt(u, t, args=None):
            return _apply_dirichlet_projected(lambda uu: spatial_res(uu, args), dirichlet_pairs)(jnp.asarray(u))

        dofs = jnp.asarray([p[0] for p in dirichlet_pairs], dtype=jnp.int32) if dirichlet_pairs else None
        # the mass is a BCOO now, which has no `.at[]` — zero the constrained rows/cols sparsely
        # (mirrors the linear branch); a dense fallback keeps the old indexing path.
        if dofs is None:
            M_nl = M
        elif hasattr(M, "indices"):
            M_nl = bcoo_zero_rows_cols(M, dofs)
        else:
            M_nl = M.at[dofs, :].set(0.0).at[:, dofs].set(0.0)
        block = SemidiscreteTimeBlock(
            mass=lambda t, args=None, _M=compress_eager(M_nl): _M,
            residual=res_pt,
            # `res_pt` is the spatial residual with Dirichlet rows (the mass is carried separately
            # above), so its tangent is exactly the Dirichlet-row-replaced spatial one.
            jacobian=lambda u, t, args=None, _j=_sparse_dirichlet_jacobian(spatial_res, dirichlet_pairs): _j(u, args),
            runtime_parameter_exprs=_param_exprs,
            **common,
        )
        return block, "transient"

    # linear: M u̇ + A u = c
    def _lin_sys(args=None):
        A = spatial_res.sparse_jacobian(jnp.zeros(ndof), args)
        c = -spatial_res(jnp.zeros(ndof), args)
        return _apply_dirichlet_transient(M, A, c, dirichlet_pairs)

    M0, A0, c0 = _lin_sys(None)
    M0 = compress_eager(M0)  # parameter-free (guarded above), so this holds on both branches
    if not _param_exprs:
        return SemidiscreteTimeBlock(M=M0, A=compress_eager(A0), affine_bias=c0, **common), "transient"
    # Parametric transient: the operator and load re-form from the runtime args at every step, so
    # ∂traj/∂θ flows through the marcher -- a 1D time-series inverse (recover a diffusivity from
    # u(x, t)) trains through `crux.solve` like the steady one. The mass is parameter-free (guarded
    # above), so it stays the statically assembled M.
    block = SemidiscreteTimeBlock(
        M=M0,
        operator_fn=lambda t, args=None: _lin_sys(args)[1],
        forcing_vector_fn=lambda t, args=None: _lin_sys(args)[2],
        runtime_parameter_exprs=_param_exprs,
        # A(args) and the load are assembled without the time: an autonomous parametric system
        metadata={"operator_reads_time": False, "forcing_reads_time": False},
        **common,
    )
    return block, "transient"


# ==========================================================================
# coupled / mixed multi-field 1D (block native assembly)
# ==========================================================================
# The 1D analogue of the 2D/3D block path: hand-build the block residual for
# LINE2 elements. Each field is a scalar/vector unknown on the shared LINE2
# *geometry*, but carries its OWN Lagrange order, so the global DOF vector is laid out by field
# block — ``offset[i] = sum_{j<i} n_dof_j * vec_j`` — and the user slices the solution exactly as
# in 2D/3D coupled. A mixed-order pair (P2 for one field, P1 for another) is the 1D Taylor-Hood
# shape, so the layout must not assume one shared node count.


def _field_dof_counts_1d(fields: List[Any], n_vert: int, n_elem: int) -> List[int]:
    """DOF-node count per field: P1 dofs are the mesh vertices, degree k adds k-1 interior per element.

    Per field, not shared: two coupled fields may carry different orders, and sizing a P2 block with
    the vertex count would silently truncate it."""
    return [n_vert + n_elem * (int(f.get("order", 1)) - 1) for f in fields]


def _block_offsets(fields: List[Any], n_vert: int, n_elem: int) -> List[int]:
    """Per-field block start offsets into the flat DOF vector (cumulative size)."""
    offs = [0]
    for f, n_dof in zip(fields, _field_dof_counts_1d(fields, n_vert, n_elem)):
        offs.append(offs[-1] + n_dof * int(f["vec"]))
    return offs


def _field_dof_coords_1d(domain: Any, fields: List[Any]) -> List[np.ndarray]:
    """Per-field DOF coordinates — what ``fem.field_points`` reports for a coupled 1D system.

    With a mixed-order pair the block vector has no single coordinate list, so each field publishes
    its own (same convention as the 2D/3D block path's ``_fem_native_dof_points_all``)."""
    return [dof_layout_1d(domain, int(f.get("order", 1)))[1] for f in fields]


def _multifield_dirichlet_dofs_1d(domain, dirichlet_raw, fields, field_index, offs):
    """``dirichlet_raw`` ``(field_key, region, comp, value, value_node)`` -> block ``(dof, g)`` pairs.

    Mirrors :func:`_dirichlet_dofs` per field but offsets each DOF into the field's
    block; ``value`` is a constant or a ``value(point)`` callable (so coordinate-
    dependent Dirichlet such as ``u(xb) - xb`` works). ``value_node`` (the raw trace
    node) is consumed only by the 2D/3D time-varying path; the 1D path handles
    coordinate dependence through ``value`` and ignores it.

    ``offs`` is the caller's single block layout rather than a recomputed one: a 1D boundary is an
    endpoint, hence always a *vertex*, and vertices come first inside every field's block whatever
    its order — so a P2 field needs no special lookup here, only the right block start."""
    pts = np.asarray(domain.mesh.points)
    pairs: List[Tuple[int, float]] = []
    for field_key, region, comp, value, _value_node in dirichlet_raw:
        fidx = field_index.get(field_key)
        if fidx is None:
            continue
        vt = int(fields[fidx]["vec"])
        _refuse_pin_off_the_boundary(domain, region, "1D")
        for nid in _region_node_ids(domain, region):
            p = pts[nid]
            g = float(value(p)) if callable(value) else float(value)
            comps = range(vt) if comp is None else [comp]
            for c in comps:
                pairs.append((offs[fidx] + nid * vt + c, g))
    return pairs


def _make_multifield_residual_1d(
    domain,
    term_list,
    boundary_term_list,
    fields,
    field_index,
    *,
    offs,
    quad_degree,
    runtime_parameter_tags: Tuple[str, ...] = (),
    field_param_names: Any = frozenset(),
    neural_slots: Any = None,
):
    """Free block residual ``R(u_flat, args) -> (sum_i n_dof_i*vec_i,)`` for coupled 1D.

    The native analogue of ``_eval_multifield_volume_integrand``: per element it builds
    one ``local`` with per-field shape data (``local["fields"]``) and evaluates each
    ``(coeff, test_field_index)`` via the shared ``_eval_integrand``, scattering the
    element residual into the **test field's** block DOFs. Boundary (Neumann/Robin)
    terms ride the degenerate one-node element, same as the single-field path.

    Each field carries its own Lagrange order, so the shape values, the element node map and the
    block size are all per field; only the *geometry* is shared (LINE2, and exactly so — a straight
    element with a centred midpoint has a constant Jacobian, so the linear map is subparametric, not
    an approximation).

    Runtime parameters and neural coefficients thread exactly as they do for a single field: the
    per-element ``volume_vars`` and the ``{name: module}`` neural table go into the *same* ``local``
    keys, which the shared evaluator reads without caring whether the layout is single- or
    multi-field. That is why a coupled parametric 1D system needs no separate machinery."""
    nodes = jnp.asarray(domain.mesh.points)[:, 0]
    cells = jnp.asarray(domain.mesh.cells_dict["line"], dtype=jnp.int32)  # (n_elem, 2) — the GEOMETRY
    n_vert, n_elem = int(nodes.shape[0]), int(cells.shape[0])
    gp, gw = _line_quadrature(quad_degree)
    N_geom, _ = _line_shape(gp, 1)  # geometry stays LINE2 whatever the field orders
    ctx = getattr(domain, "context", {}) or {}
    nfields = len(fields)
    vecs = [int(f["vec"]) for f in fields]
    orders = [int(f.get("order", 1)) for f in fields]
    n_dofs = _field_dof_counts_1d(fields, n_vert, n_elem)
    total = offs[-1]

    # per-field shape functions and element node maps. A degree-k field lays its interior dofs after
    # ALL of that field's vertices, so a vertex dof keeps its mesh index inside the block — which is
    # what lets the boundary/Dirichlet lookup above stay order-agnostic.
    shapes, elem_nodes = [], []
    for i in range(nfields):
        shapes.append(_line_shape(gp, orders[i]))
        elem_nodes.append(_elem_dof_nodes_1d(cells, n_vert, orders[i]))

    # element-local -> global block DOF map per field (node-major, then block offset)
    cell_dofs = []
    for i in range(nfields):
        comp = jnp.arange(vecs[i])
        cd = (elem_nodes[i][:, :, None] * vecs[i] + comp[None, None, :]).reshape(n_elem, -1) + offs[i]
        cell_dofs.append(cd)  # (n_elem, nen_i*vec_i)

    def _pack_params(node_ids, args, dtype, width_default=1):
        return _pack_param_values(node_ids, args, dtype, runtime_parameter_tags, field_param_names, width_default)

    def _elem_local(cell, locs, e, pvals=(), ntable=None):
        """Element residual ``(nen_test*vec_test,)`` from every field's OWN element dofs ``locs[i]``.

        Taking the local dofs explicitly is what exposes the element Jacobian: a coupled term's element
        block couples the *test* field's element dofs to **each** field's, so differentiating this w.r.t.
        ``locs`` yields one ``(nen_test*vec_test, nen_i*vec_i)`` block per field — all still
        element-local, hence scatterable (see ``sparse_jacobian``)."""
        xc = nodes[cell[:2]]  # the element's endpoints carry the geometry
        h = xc[1] - xc[0]
        per_field = [
            {"shape_vals": shapes[i][0], "shape_grads": (shapes[i][1] / h)[:, :, None], "cell_sol": locs[i]}
            for i in range(nfields)
        ]
        local = {
            "physical_quad_points": (N_geom @ xc)[:, None],
            "fields": per_field,
            "field_index": field_index,
            "tag": "fem_gauss",
            "surface": False,
            "domain_context": ctx,
            "temporal_tags": (),
            "runtime_parameter_tags": runtime_parameter_tags,
            "volume_vars": pvals,
            "neural_coefficients": ntable,
        }
        return _integrate_term(domain, e, local, gw * h)  # (2*vec_test,)

    def _bnd_local(nid, locs, e, dtype, pvals=(), ntable=None):
        """Boundary contribution ``(vec_test,)`` at node ``nid`` from each field's own dof ``locs[i]``."""
        per_field = [
            {
                "shape_vals": jnp.ones((1, 1), dtype=dtype),
                "shape_grads": jnp.zeros((1, 1, 1), dtype=dtype),
                "cell_sol": locs[i],
            }
            for i in range(nfields)
        ]
        local = {
            "physical_quad_points": jnp.asarray([[nodes[nid]]]),
            "fields": per_field,
            "field_index": field_index,
            "tag": "fem_gauss",
            "surface": True,
            "domain_context": ctx,
            "temporal_tags": (),
            "runtime_parameter_tags": runtime_parameter_tags,
            "volume_vars": pvals,
            "neural_coefficients": ntable,
        }
        return _integrate_term(domain, e, local, jnp.ones((1,), dtype=dtype))  # (vec_test,)

    def _split(u_flat):
        """The flat block vector as one ``(n_dof_i, vec_i)`` array per field — sizes differ by order."""
        return [u_flat[offs[i] : offs[i + 1]].reshape(n_dofs[i], vecs[i]) for i in range(nfields)]

    def residual(u_flat, args=None):
        u_list = _split(u_flat)
        _nt = _neural_local_table(neural_slots, args)
        R = jnp.zeros(total, dtype=u_flat.dtype)

        # --- volume terms: per element, evaluate the coeff against all fields, scatter
        #     into the test field's block. vmapped over the element INDEX, not over the geometry
        #     cell, because each field gathers its own element dofs (a P2 field's differ). ---
        for coeff, test_idx in term_list:
            elem_res = jax.vmap(
                lambda el, e=coeff: _elem_local(
                    cells[el],
                    [u_list[i][elem_nodes[i][el]] for i in range(nfields)],
                    e,
                    _pack_params(cells[el], args, u_flat.dtype),
                    _nt,
                )
            )(jnp.arange(n_elem, dtype=jnp.int32))
            R = R.at[cell_dofs[test_idx].reshape(-1)].add(elem_res.reshape(-1))

        # --- boundary terms: degenerate one-node element (shape val 1, weight 1) ---
        for coeff, test_idx, nids in boundary_term_list:
            vt = vecs[test_idx]
            for nid in nids:
                locs = [u_list[i][nid : nid + 1] for i in range(nfields)]
                _bp = _pack_params(jnp.asarray([nid]), args, u_flat.dtype)
                contrib = _bnd_local(nid, locs, coeff, u_flat.dtype, _bp, _nt)  # (vec_test,)
                R = R.at[offs[test_idx] + nid * vt + jnp.arange(vt)].add(contrib.reshape(vt))

        return R

    def sparse_jacobian(u_flat, args=None):
        """``dR/du`` as a **BCOO** for the coupled block system, scattered from element blocks.

        A coupled term contributes, per element, one ``(nen_test*vec_test, nen_i*vec_i)`` block per
        field ``i`` it references — the off-diagonal blocks are exactly the field couplings, and they
        are rectangular when the two fields carry different orders. Every one is element-local, so the
        whole block operator is assembled in ``O(nnz)`` instead of by an ``O(total²)`` global
        ``jacfwd`` over the concatenated block vector."""
        from jax.experimental import sparse as jsp

        u_list = _split(u_flat)
        _nt = _neural_local_table(neural_slots, args)
        idx, dat = [], []

        for coeff, test_idx in term_list:

            def _jac(el, e=coeff):
                locs = [u_list[i][elem_nodes[i][el]] for i in range(nfields)]
                pv = _pack_params(cells[el], args, u_flat.dtype)
                return jax.jacfwd(lambda L: _elem_local(cells[el], L, e, pv, _nt))(locs)

            Js = jax.vmap(_jac)(jnp.arange(n_elem, dtype=jnp.int32))
            n_el, vt = n_elem, vecs[test_idx]
            for i in range(nfields):
                Ji = jnp.asarray(Js[i]).reshape(n_el, cell_dofs[test_idx].shape[1], cell_dofs[i].shape[1])
                rows = jnp.broadcast_to(cell_dofs[test_idx][:, :, None], Ji.shape)
                cols = jnp.broadcast_to(cell_dofs[i][:, None, :], Ji.shape)
                idx.append(jnp.stack([rows.reshape(-1), cols.reshape(-1)], axis=1))
                dat.append(Ji.reshape(-1))

        for coeff, test_idx, nids in boundary_term_list:
            vt = vecs[test_idx]
            for nid in nids:
                locs = [u_list[i][nid : nid + 1] for i in range(nfields)]
                _bp = _pack_params(jnp.asarray([nid]), args, u_flat.dtype)
                Jb = jax.jacfwd(lambda L: _bnd_local(nid, L, coeff, u_flat.dtype, _bp, _nt))(locs)
                for i in range(nfields):
                    Bi = jnp.asarray(Jb[i]).reshape(vt, vecs[i])
                    r = offs[test_idx] + nid * vt + jnp.arange(vt)
                    c = offs[i] + nid * vecs[i] + jnp.arange(vecs[i])
                    rows = jnp.broadcast_to(r[:, None], Bi.shape)
                    cols = jnp.broadcast_to(c[None, :], Bi.shape)
                    idx.append(jnp.stack([rows.reshape(-1), cols.reshape(-1)], axis=1))
                    dat.append(Bi.reshape(-1))

        if not idx:
            return jsp.BCOO((jnp.zeros((0,), u_flat.dtype), jnp.zeros((0, 2), jnp.int32)), shape=(total, total))
        return jsp.BCOO((jnp.concatenate(dat), jnp.concatenate(idx).astype(jnp.int32)), shape=(total, total))

    residual.sparse_jacobian = sparse_jacobian
    return residual


def _typed_terms_1d(domain, bares, field_index):
    """Lower + sign-split each bare into ``(coeff, test_field_index)`` pairs."""
    from .fem_utils import _lower_statefield_to_trial, _test_field_index
    from .weak_form import _apply_sign, _split_additive_terms

    out = []
    for bare in bares:
        for sign, sub in _split_additive_terms(domain, bare):
            coeff = _lower_statefield_to_trial(_apply_sign(domain, sign, sub), {})
            tfi = _test_field_index(coeff, field_index)
            if tfi is None:
                raise ValueError(
                    "jno.fem: each coupled 1D weak term must contain exactly one test field "
                    "(it determines the equation block); got a term with zero or several."
                )
            out.append((coeff, tfi))
    return out


def assemble_fem_1d_multifield(
    domain, volume_terms, boundary_terms, dirichlet_raw, ic_residuals, *, quad_degree, second_order=False
):
    """Assemble a coupled (multi-field) 1D weak form into ``(op, mode, offsets)`` for :class:`FEM`.

    1D block analogue of the 2D/3D ``_assemble_multifield``. The
    field layout ``(fields, field_index)`` is inferred once from the volume trial
    functions and threaded into every block builder so the mass / operator / residual
    blocks share one ordering. ``offsets`` reports that ordering to the caller in the same
    ``[0, n_0, n_0+n_1, ...]`` form the 2D/3D path uses."""
    from ...trace import FemLinearSystem, FemResidualOperator
    from .fem_utils import _infer_fields, _lower_statefield_to_trial
    from .weak_form import _contains_temporal_derivative, _is_obviously_nonlinear_in_unknown

    # Runtime parameters / neural coefficients on a COUPLED system. The block element kernels publish
    # the same ``runtime_parameter_tags``/``volume_vars``/``neural_coefficients`` keys the single-field
    # ones do, and the shared evaluator reads them without caring about the field layout — so a coupled
    # 1D inverse needs no block-specific machinery, only the values threaded to the kernels.
    _c_tags, _c_fields, _c_neural, _c_exprs = _param_context(volume_terms, boundary_terms)

    n_nodes = int(np.asarray(domain.mesh.points).shape[0])
    n_elem = int(np.asarray(domain.mesh.cells_dict["line"]).shape[0])

    # Shared field layout: first appearance across the volume terms (same convention as
    # _infer_fields on the summed volume expr in the 2D/3D path).
    fields: List[Any] = []
    field_index: Dict[Any, int] = {}
    for bare in volume_terms:
        fs, _ = _infer_fields(_lower_statefield_to_trial(bare, {}))
        for f in fs:
            if f["field_key"] not in field_index:
                field_index[f["field_key"]] = len(fields)
                fields.append(f)
    if any(int(f["vec"]) != 1 for f in fields):
        raise NotImplementedError(
            "jno.fem: coupled 1D (LINE2) assembly supports scalar fields (vec=1) per field only; "
            "got a vector field. Use scalar fields, or a 2D/3D domain for vector unknowns."
        )

    # Per-field block offsets, published to `FEM` exactly as the 2D/3D block path publishes them.
    # They are not a convenience: `fem.offsets` is what every consumer slices a coupled solution by
    # (the periodic reduction reduces block-wise through it, and post-processing splits the flat DOF
    # vector with it). Returning them here is what keeps a coupled 1D system indistinguishable from a
    # coupled 2D one on the outside. Each field is sized by its OWN order, so a mixed-order pair
    # (the 1D Taylor-Hood shape) has unequal blocks.
    offsets = _block_offsets(fields, n_nodes, n_elem)

    # With mixed orders the block vector has no single coordinate list, so publish one per field —
    # the convention `fem.field_points` reads, with field 0's list as the `fem.points` fallback.
    _dof_coords = _field_dof_coords_1d(domain, fields)
    domain._fem_native_dof_points = _dof_coords[0]
    _orders = [int(f.get("order", 1)) for f in fields]
    _publish_field_records_1d(domain, _dof_coords, _orders, [_elem_dof_nodes_1d_np(domain, o) for o in _orders])

    all_terms = list(volume_terms) + [t for ts in boundary_terms.values() for t in ts]
    if any(_contains_temporal_derivative(t) for t in all_terms):
        if _c_exprs:
            # The coupled transient block assembles M and A ONCE, outside any per-args re-forming, so a
            # parameter there would be read at its zero placeholder and silently baked in — the same
            # reason the single-field transient refuses a parameter on the mass. The steady coupled path
            # above IS parametric.
            raise NotImplementedError(
                "jno.fem: a runtime parameter or neural coefficient on a COUPLED 1D *transient* system "
                f"({sorted(_c_exprs)}) is not supported — the coupled transient block is assembled once, "
                "so the parameter would be silently frozen at its placeholder. A coupled STEADY 1D form "
                "(linear or nonlinear) is fully parametric; single-field 1D is parametric transient too."
            )
        dirichlet_pairs = _multifield_dirichlet_dofs_1d(domain, dirichlet_raw, fields, field_index, offsets)
        if second_order:
            # `u_tt` carries the augmented [u_all; v_all] state, so it reports its OWN offsets
            # (displacement blocks then velocity blocks) rather than the plain field layout.
            return _assemble_1d_multifield_second_order(
                domain,
                volume_terms,
                boundary_terms,
                dirichlet_pairs,
                ic_residuals,
                fields,
                field_index,
                offsets=offsets,
                dof_coords=_dof_coords,
                quad_degree=quad_degree,
            )
        op, mode = _assemble_1d_multifield_transient(
            domain,
            volume_terms,
            boundary_terms,
            dirichlet_pairs,
            ic_residuals,
            fields,
            field_index,
            offsets=offsets,
            dof_coords=_dof_coords,
            quad_degree=quad_degree,
        )
        return op, mode, offsets
    if ic_residuals:
        raise ValueError("jno.fem: an initial condition was given but the 1D weak form has no time derivative.")

    volume_tl = _typed_terms_1d(domain, volume_terms, field_index)
    boundary_tl = [
        (coeff, tfi, _region_node_ids(domain, region))
        for region, bares in boundary_terms.items()
        for (coeff, tfi) in _typed_terms_1d(domain, bares, field_index)
    ]
    dirichlet_pairs = _multifield_dirichlet_dofs_1d(domain, dirichlet_raw, fields, field_index, offsets)
    total = offsets[-1]
    residual_free = _make_multifield_residual_1d(
        domain,
        volume_tl,
        boundary_tl,
        fields,
        field_index,
        offs=offsets,
        quad_degree=quad_degree,
        runtime_parameter_tags=_c_tags,
        field_param_names=_c_fields,
        neural_slots=_c_neural,
    )

    if any(_is_obviously_nonlinear_in_unknown(domain, t) for t in all_terms):
        # `_apply_dirichlet_projected` keeps a single-argument contract on purpose (it is shared with
        # `fem_nonnodal` and `fem_native`, whose free residuals have different trailing signatures —
        # threading `args` through it would bind `args` to `t` in the native one and silently evaluate
        # the form at the wrong time). Parametric callers close over `args` and wrap per call.
        def res_p(u, args=None):
            return _apply_dirichlet_projected(lambda uu: residual_free(uu, args), dirichlet_pairs)(jnp.asarray(u))

        op = FemResidualOperator(
            residual_fn=res_p,
            jacobian_fn=_sparse_dirichlet_jacobian(residual_free, dirichlet_pairs),
            size=total,
            runtime_parameter_exprs=_c_exprs,
        )
        op.dirichlet_dofs = _essential_dofs(dirichlet_pairs)  # left alone by an extrapolating driver
        return op, "nonlinear", offsets

    zeros = jnp.zeros(total)

    def _system(args=None):
        A = residual_free.sparse_jacobian(zeros, args)
        b = -residual_free(zeros, args)
        A, b = _apply_dirichlet_symmetric(A, b, dirichlet_pairs)
        return compress_eager(A), b  # ~19x redundant triplets otherwise; see the helper

    A0, b0 = _system(None)
    if not _c_exprs:
        return (A0, b0), "linear", offsets
    # Parametric: re-form A(θ), b(θ) from the runtime args per call, so ∂u/∂θ flows through the block
    # solve. Dirichlet elimination couples A and b (known columns move to the load), so each accessor
    # assembles the pair and takes its half — same contract as the single-field path.
    return (
        FemLinearSystem(
            A0,
            b0,
            operator_fn=lambda args: _system(args)[0],
            rhs_fn=lambda args: _system(args)[1],
            runtime_parameter_exprs=_c_exprs,
        ),
        "linear",
        offsets,
    )


def _assemble_1d_multifield_second_order(
    domain,
    volume_terms,
    boundary_terms,
    dirichlet_pairs,
    ic_residuals,
    fields,
    field_index,
    *,
    offsets,
    dof_coords,
    quad_degree,
):
    r"""Coupled 1D second-order-in-time: the augmented ``y = [u_all; v_all]`` block.

    Same formula the single-field 1D path and the 2D/3D coupled path use, with the **coupled block**
    ``M2``/``K`` in place of the single-field ones::

        [M2  0 ] [u_all']   [ 0   -M2] [u_all]   [ 0 ]
        [0   M2] [v_all'] + [ K    0 ] [v_all] = [ F ]

    ``M2`` is block-diagonal over the fields; ``K`` carries the per-field spatial operators with the
    couplings in its off-diagonal blocks. Two coupled 1D waves, a wave driven by a second membrane,
    a chain of coupled oscillators.

    Scope, matching the 2D/3D coupled route: every field must be second order. A bare ``u_t`` (damping,
    or a first-order field) would need a per-field velocity augmentation and is refused — write it as
    a first-order system with an explicit velocity field per second-order field.
    """
    from ..._fem import _bare, _bcoo_block, _ic_value_at_nodes
    from .backend_blocks import SemidiscreteTimeBlock
    from .fem_utils import _lower_statefield_to_trial, _test_field_index, bcoo_set_dirichlet_rows, bcoo_zero_rows
    from .solver_helper import max_temporal_derivative_order as _mto
    from .time_route import _infer_time_window, _strip_temporal_trial_derivative
    from .weak_form import _apply_sign, _is_obviously_nonlinear_in_unknown, _split_additive_terms

    all_terms = list(volume_terms) + [t for ts in boundary_terms.values() for t in ts]
    if any(_is_obviously_nonlinear_in_unknown(domain, b) for b in all_terms):
        raise NotImplementedError("jno.fem: a nonlinear coupled second-order-in-time 1D form is not supported.")

    def _strip(coeff, times):
        for _ in range(times):
            coeff = _strip_temporal_trial_derivative(coeff)
        return coeff

    mass2_tl, spatial_tl = [], []
    for bare in volume_terms:
        for sign, sub in _split_additive_terms(domain, bare):
            coeff = _lower_statefield_to_trial(_apply_sign(domain, sign, sub), {})
            tfi = _test_field_index(coeff, field_index)
            if tfi is None:
                raise ValueError("jno.fem: each coupled 1D weak term must contain exactly one test field.")
            o = _mto(sub)
            if o >= 2:
                mass2_tl.append((_strip(coeff, 2), tfi))
            elif o == 1:
                raise NotImplementedError(
                    "jno.fem: a coupled second-order-in-time 1D form with a u_t term (damping or a "
                    "first-order field) is not supported — every field must carry u_tt. Write the coupled "
                    "problem as a first-order system with an explicit velocity field per second-order field."
                )
            else:
                spatial_tl.append((coeff, tfi))
    if not mass2_tl:
        raise ValueError("jno.fem: the coupled 1D second-order route found no `u_tt * phi` mass term.")
    if {fields[tfi]["field_key"] for _, tfi in mass2_tl} != {f["field_key"] for f in fields}:
        raise NotImplementedError(
            "jno.fem: coupled second-order-in-time 1D requires EVERY field to carry u_tt — a field with no "
            "inertia is an algebraic constraint on the augmented block, which the [u; v] form cannot express. "
            "Write it as a first-order system with an explicit velocity field."
        )

    boundary_tl = [
        (coeff, tfi, _region_node_ids(domain, region))
        for region, bares in boundary_terms.items()
        for (coeff, tfi) in _typed_terms_1d(domain, bares, field_index)
    ]

    n = offsets[-1]
    z = jnp.zeros(n)
    M2 = _make_multifield_residual_1d(
        domain, mass2_tl, [], fields, field_index, offs=offsets, quad_degree=quad_degree
    ).sparse_jacobian(z)
    spatial_res = _make_multifield_residual_1d(
        domain, spatial_tl, boundary_tl, fields, field_index, offs=offsets, quad_degree=quad_degree
    )
    K = spatial_res.sparse_jacobian(z)
    F = -spatial_res(z)
    dtype = z.dtype

    # Compose the 2n augmented block SPARSELY through the same three helpers the single-field 1D and
    # native u_tt paths use, so the three augmented systems cannot drift apart.
    M_aug = _bcoo_block([(M2, 0, 0, 1.0), (M2, n, n, 1.0)], (2 * n, 2 * n), dtype)
    A_aug = _bcoo_block([(M2, 0, n, -1.0), (K, n, 0, 1.0)], (2 * n, 2 * n), dtype)
    c_aug = jnp.concatenate([jnp.zeros((n,), dtype), F])

    # ---- initial state y0 = [u_all; v_all]: each IC into its field block, displacement vs velocity ----
    u0 = jnp.zeros((n,), dtype)
    v0 = jnp.zeros((n,), dtype)
    for ic in ic_residuals:
        from ..._fem import _field_key_of

        fi = field_index.get(_field_key_of(ic))
        if fi is None:
            continue
        lo, hi = offsets[fi], offsets[fi + 1]
        pts = jnp.asarray(dof_coords[fi])[:, : domain.dimension]
        bare_ic = _bare(ic)
        val = jnp.asarray(_ic_value_at_nodes(bare_ic, domain, pts, hi - lo, 1), dtype)
        if _mto(bare_ic) >= 1:
            v0 = v0.at[lo:hi].set(val)  # velocity IC u̇(0) for this field
        else:
            u0 = u0.at[lo:hi].set(val)  # displacement IC u(0) for this field

    if dirichlet_pairs:  # u[d]=g on the displacement rows, v[d]=0 on the velocity rows
        dd = jnp.asarray([p[0] for p in dirichlet_pairs], dtype=jnp.int32)
        dg = jnp.asarray([p[1] for p in dirichlet_pairs], dtype=dtype)
        aug_d = jnp.concatenate([dd, dd + n])
        M_aug = bcoo_zero_rows(M_aug, aug_d)  # the constrained mass rows are algebraic
        A_aug = bcoo_set_dirichlet_rows(A_aug, aug_d)  # -> identity rows (columns kept)
        c_aug = c_aug.at[dd].set(dg).at[dd + n].set(0.0)
        u0, v0 = u0.at[dd].set(dg), v0.at[dd].set(0.0)

    t0, t1, dt = _infer_time_window(domain)
    block = SemidiscreteTimeBlock(
        backend="transient",
        mode="implicit",
        time_order=2,
        spatial_kind="weak_form",
        M=M_aug,
        A=A_aug,
        affine_bias=c_aug,
        state0=jnp.concatenate([u0, v0]),
        t0=t0,
        t1=t1,
        dt=dt,
        eval_context=getattr(domain, "_fem_eval_context", {}) or {},
        metadata={"theta": 0.5, "second_order": True},
    )
    # Field slicing on the augmented state [u1..uF, v1..vF]: displacement blocks then velocity blocks
    # (same convention as the 2D/3D coupled route).
    return block, "transient", list(offsets[:-1]) + [n + o for o in offsets]


def _multifield_initial_state_1d(domain, fields, field_index, ic_residuals, offs, dof_coords):
    """Block initial state from per-field IC residuals.

    Each field's IC is sampled on **that field's own** DOF coordinates: a P2 field's state must be
    seeded at its element midpoints too, not only at the mesh vertices, or the march starts from a
    state that is right on the vertices and zero in between."""
    from ..._fem import (
        _bare,
        _constant_of,
        _essential_spec,
        _eval_value_node_at,
        _field_key_of,
        _initialized_parameter_values,
    )
    from .time_route import _infer_time_window

    state0 = jnp.zeros((offs[-1],))
    for ic in ic_residuals:
        fidx = field_index.get(_field_key_of(ic))
        if fidx is None:
            continue
        pts = jnp.asarray(dof_coords[fidx])[:, : domain.dimension]
        n_dof = int(pts.shape[0])
        _comp, node = _essential_spec(_bare(ic))
        const = _constant_of(node)
        if const is not None:
            vals = jnp.full((n_dof,), float(const))
        else:
            v = jnp.asarray(
                _eval_value_node_at(
                    node, pts, params=_initialized_parameter_values(node) or None, t=_infer_time_window(domain)[0]
                )
            )
            vals = jnp.broadcast_to(v, (n_dof,)) if v.shape[0] == 1 else v
        block = jnp.asarray(vals).reshape(-1)
        if block.shape[0] != offs[fidx + 1] - offs[fidx]:
            raise NotImplementedError(
                "jno.fem: vector-field initial conditions in coupled 1D transient are not supported yet."
            )
        state0 = state0.at[offs[fidx] : offs[fidx + 1]].set(block)
    return state0


def _assemble_1d_multifield_transient(
    domain,
    volume_terms,
    boundary_terms,
    dirichlet_pairs,
    ic_residuals,
    fields,
    field_index,
    *,
    offsets,
    dof_coords,
    quad_degree,
):
    """Coupled 1D first-order transient: block mass + block spatial operator/residual.

    Mirrors the 2D/3D coupled transient path: split the volume terms into a mass list
    (temporal-derivative terms, ``u_t``->``u``) and a spatial list, build a block ``M`` and the
    block spatial operator/residual sharing one field index. Scope (as in 2D/3D): every field must
    carry a time derivative; homogeneous Dirichlet."""
    from .backend_blocks import SemidiscreteTimeBlock
    from .fem_utils import _lower_statefield_to_trial, _test_field_index
    from .time_route import _infer_time_window, _strip_temporal_trial_derivative
    from .weak_form import (
        _apply_sign,
        _contains_temporal_derivative,
        _is_obviously_nonlinear_in_unknown,
        _split_additive_terms,
    )

    total = offsets[-1]

    mass_tl, spatial_tl = [], []
    for bare in volume_terms:
        for sign, sub in _split_additive_terms(domain, bare):
            coeff = _lower_statefield_to_trial(_apply_sign(domain, sign, sub), {})
            tfi = _test_field_index(coeff, field_index)
            if tfi is None:
                raise ValueError("jno.fem: each coupled 1D weak term must contain exactly one test field.")
            if _contains_temporal_derivative(coeff):
                mass_tl.append((_strip_temporal_trial_derivative(coeff), tfi))
            else:
                spatial_tl.append((coeff, tfi))
    if not mass_tl:
        raise ValueError("jno.fem: a transient 1D weak form must contain a temporal-derivative term (u_t * phi).")
    # A field with NO temporal term is algebraic: its rows of M are simply zero, so the block is a DAE
    # and the implicit step solves `(M/dt + A) u = M/dt u_old + c`, whose algebraic rows read `A u = c`.
    # Nothing special is needed — the 2D/3D coupled path never required a time derivative per field
    # either, and requiring one here ruled out constraint/closure fields (a pressure, a saturation, an
    # equilibrium concentration) that only 1D refused.

    boundary_tl = [
        (coeff, tfi, _region_node_ids(domain, region))
        for region, bares in boundary_terms.items()
        for (coeff, tfi) in _typed_terms_1d(domain, bares, field_index)
    ]

    mass_res = _make_multifield_residual_1d(domain, mass_tl, [], fields, field_index, offs=offsets, quad_degree=quad_degree)
    spatial_res = _make_multifield_residual_1d(
        domain, spatial_tl, boundary_tl, fields, field_index, offs=offsets, quad_degree=quad_degree
    )
    M = mass_res.sparse_jacobian(jnp.zeros(total))
    state0 = _multifield_initial_state_1d(domain, fields, field_index, ic_residuals, offsets, dof_coords)
    t0, t1, dt = _infer_time_window(domain)
    common = dict(
        backend="transient",
        mode="implicit",
        time_order=1,
        spatial_kind="weak_form",
        state0=state0,
        t0=t0,
        t1=t1,
        dt=dt,
        eval_context=getattr(domain, "_fem_eval_context", {}) or {},
    )

    all_terms = list(volume_terms) + [t for ts in boundary_terms.values() for t in ts]
    if any(_is_obviously_nonlinear_in_unknown(domain, t) for t in all_terms):
        residual = _apply_dirichlet_projected(spatial_res, dirichlet_pairs)
        dofs = jnp.asarray([p[0] for p in dirichlet_pairs], dtype=jnp.int32) if dirichlet_pairs else None
        # the mass is a BCOO now, which has no `.at[]` — zero the constrained rows/cols sparsely
        # (mirrors the linear branch); a dense fallback keeps the old indexing path.
        if dofs is None:
            M_nl = M
        elif hasattr(M, "indices"):
            M_nl = bcoo_zero_rows_cols(M, dofs)
        else:
            M_nl = M.at[dofs, :].set(0.0).at[:, dofs].set(0.0)
        block = SemidiscreteTimeBlock(
            mass=lambda t, args=None, _M=compress_eager(M_nl): _M,
            residual=lambda u, t, args=None: residual(jnp.asarray(u)),
            jacobian=lambda u, t, args=None: jax.jacfwd(residual)(jnp.asarray(u)),
            **common,
        )
        return block, "transient"

    A = spatial_res.sparse_jacobian(jnp.zeros(total))
    c = -spatial_res(jnp.zeros(total))
    M, A, c = _apply_dirichlet_transient(M, A, c, dirichlet_pairs)
    M, A = compress_eager(M), compress_eager(A)
    block = SemidiscreteTimeBlock(M=M, A=A, affine_bias=c, **common)
    return block, "transient"
