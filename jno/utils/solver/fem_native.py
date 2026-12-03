"""Native Lagrange assembler for ``jno.fem``.

Implements the full assembly pipeline for scalar/vector Lagrange P1/P2 fields on 2D
triangle and 3D tetrahedral meshes (single- and multi-field, linear/nonlinear/transient),
mirroring the contract of :func:`fem_1d.assemble_fem_1d` and
:func:`fem_nonnodal.assemble_fem_nonnodal`. The assembler is dimension-generic: the cell
Jacobian, element factory and facet machinery all key off ``dim``.

Key components re-used without change:

* :func:`fem_utils._eval_integrand` — the DSL integrand evaluator.
* :func:`fem_1d._integrate_term` — weighted sum over quad points.
* :func:`fem_1d._apply_dirichlet_*` — Dirichlet enforcement (symmetric/row/transient).
* :func:`fem_utils._promote_to_quadratic` — P1→P2 mesh promotion.
* :func:`fem_utils._cell_region_mask` — per-cell sub-region indicator.

New components (this module only):

* :func:`fem_lagrange.lagrange_triangle` / :func:`fem_lagrange.lagrange_tet` /
  :func:`fem_lagrange.identity_pushforward` — basix-backed Lagrange reference tabulation +
  isoparametric gradient map.
* :func:`fem_facets.build_facet_connectivity` / :func:`fem_facets.compute_face_normals`
  — boundary face connectivity + outward normals for surface integration.

References:
    Matrix extraction via ``jax.jacfwd(residual)(zeros)`` follows Griewank & Walther,
    *Evaluating Derivatives*, SIAM (2008), §3.5 — the same pattern as :mod:`fem_1d`
    and :mod:`fem_nonnodal`.

    Scope
    -----
    Lagrange P1/P2 fields on 2D triangle and 3D tetrahedral meshes (single- and multi-field,
    linear, nonlinear, and transient), with Dirichlet and Neumann/Robin boundary conditions
    (2D edge / 3D tet-face surface quadrature).  Niches outside this scope raise a clear
    ``NotImplementedError`` from ``jno.fem`` rather than assembling silently.
"""

from __future__ import annotations

import itertools
import warnings
import weakref
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.experimental.sparse as jsparse
import jax.numpy as jnp
import numpy as np

from ..sets import unique_values
from .fem_1d import (
    _apply_dirichlet_projected,
    _apply_dirichlet_symmetric,
    _apply_dirichlet_transient,
    _integrate_term,
    _line_quadrature,
    _region_node_ids,
    dirichlet_lift_start,
    dirichlet_projection,
)
from .fem_cover import COVER_ORDER as COVER_DEGREE
from .fem_cover import cover_block, cover_null_modes, expand_cover, nodal_scale
from .fem_facets import _LOCAL_FACES_TET, _face_table, build_facet_connectivity, compute_face_normals
from .fem_lagrange import (
    _lagrange_basix,
    identity_pushforward,
    identity_pushforward_hess,
    lagrange_interp_points,
    lagrange_interval,
    lagrange_tet,
    lagrange_triangle,
)
from .fem_utils import (
    _CHUNK_CONSUMED,
    _CHUNK_OVERRIDE,
    _block_len,
    _cell_region_mask,
    _collect_region_mask_names,
    _collect_tag_mask_names,
    _eval_integrand,
    _gather_rows_jit,
    _gather_temporal_tags,
    _infer_fields,
    _lower_statefield_to_trial,
    _promote_to_degree,
    _test_field_index,
    apply_compress_plan,
    bcoo_eliminate_dirichlet,
    bcoo_set_dirichlet_rows,
    bcoo_zero_rows,
    bcoo_zero_rows_cols,
    cell_chunk,
    compress_eager,
    compress_plan,
    compress_plan_blocks,
    elem_map,
    input_dependencies,
    raw_pattern_from_blocks,
    whole_pass_budget_bytes,
)
from .parametric_helpers import _collect_runtime_parameter_exprs
from .sharding import element_mesh as _element_mesh
from .sharding import element_partials as _element_partials
from .sharding import reduce_partials as _reduce_partials
from .sharding import sharded_element_add as _sharded_element_add
from .small_linalg import small_det, small_inv, small_matmul
from .weak_form import (
    _apply_sign,
    _contains_temporal_derivative,
    _is_obviously_nonlinear_in_unknown,
    _split_additive_terms,
)

# Reference simplex vertex coordinates (basix convention).
_REF_TRI_VERTS = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # v0=(0,0), v1=(1,0), v2=(0,1)
_REF_TET_VERTS = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

# Local face ordering for a triangle: entry k = (local_node_a, local_node_b, opp_node).
_LOCAL_FACES_TRI = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


# ---------------------------------------------------------------------------
# Mesh helpers
# ---------------------------------------------------------------------------


def _gmsh_to_basix_perm(pts: np.ndarray, cells_c: np.ndarray, dim: int, order: int) -> np.ndarray:
    """Column permutation taking gmsh's higher-order node order to basix's DOF order.

    The two disagree, and silently. For a P2 triangle the reference nodes come out::

        basix:  (0,0) (1,0) (0,1) | (0.5,0.5) (0,0.5)   (0.5,0)
        gmsh:   (0,0) (1,0) (0,1) | (0.5,0)   (0.5,0.5) (0,0.5)

    so using gmsh's cells directly pairs each geometry node with the wrong shape function. Nothing
    errors -- the Jacobian is simply built from a scrambled map, and the only symptom is a wrecked
    convergence rate (measured: L2 got *worse* than straight-sided, converging at 1.8x per halving
    instead of 8x).

    Derived numerically rather than hard-coded from two conventions: each node's reference coordinate
    is recovered through the cell's own affine vertex map and matched to
    :func:`lagrange_interp_points`. A curved cell displaces its midside nodes by O(h²), far below the
    O(1) spacing of the reference points, so the nearest match stays unambiguous. Several cells are
    checked and must agree, which is what turns a silent mis-order into a loud failure.
    """
    ref = np.asarray(lagrange_interp_points(dim, order), dtype=float)  # (n_loc, dim), basix DOF order
    n_loc = ref.shape[0]
    if cells_c.shape[1] != n_loc:
        raise ValueError(f"curved cells have {cells_c.shape[1]} nodes but the P{order} element wants {n_loc}.")

    perm = None
    for cell in cells_c[: min(8, len(cells_c))]:
        v = pts[cell[: dim + 1]]
        jac = np.column_stack([v[i + 1] - v[0] for i in range(dim)])
        local = np.linalg.solve(jac, (pts[cell] - v[0]).T).T  # (n_loc, dim) reference coords
        near = np.argmin(((ref[:, None, :] - local[None, :, :]) ** 2).sum(-1), axis=1)  # basix -> gmsh
        if sorted(near.tolist()) != list(range(n_loc)):
            raise ValueError("curved cell nodes do not match the reference element one-to-one.")
        if perm is None:
            perm = near
        elif not np.array_equal(perm, near):
            raise ValueError("gmsh's higher-order node order is not consistent across cells.")
    return np.asarray(perm)


def _is_nonconforming_side(tag: str) -> bool:
    """Is ``tag`` one *side* of a non-conforming interface (``"a|b.a"``), rather than a conforming
    ``"a|b"`` or one of its disjoint components ``"a|b.0"``? The suffix must be one of the pair's own
    region names, which is what distinguishes a duplicated surface from a shared one."""
    head, dot, tail = str(tag).rpartition(".")
    return bool(dot) and "|" in head and tail in head.split("|")


#: meshio volume-block name per dimension, simplex first. A mesh has exactly one of these.
_VOLUME_BLOCKS = {1: ("line",), 2: ("triangle", "quad"), 3: ("tetra", "hexahedron")}

#: The cells whose reference map is NOT affine, so the Jacobian must be formed per quadrature point.
TENSOR_PRODUCT_CELLS = ("quad", "hexahedron")


class _PointData:
    """Stands in for :class:`fem_lagrange.TensorFactors` with a field's values and gradients at the quadrature points
    given directly, so the integrand can be differentiated in them (see ``_vol_elem_diag``)."""

    __slots__ = ("U", "G")

    def __init__(self, U, G):
        self.U, self.G = U, G

    def values(self, cell_sol):
        return self.U

    def grads(self, cell_sol, K):
        return self.G


# Arrays of ``n_quad x components x dim`` numbers a sum-factorised residual keeps per cell, for its memory (see
# ``_residual_chunk``). Measured: the linearised Q8 hexahedral Laplacian, 4096 cells in one pass, raised the
# device peak by 270 MB, 3.8 such arrays per cell; 6 leaves a margin.
_SUMFACT_RESIDUAL_ARRAYS = 6


def mesh_cell_type(domain, dim: int) -> str:
    """The meshio name of ``domain``'s volume cell: ``"triangle"``/``"quad"``, ``"tetra"``/``"hexahedron"``.

    The assembler used to derive this from the dimension alone, which is exactly the assumption a
    tensor-product mesh breaks. Curved blocks report their first-order base name, as everywhere else.
    """
    cd = domain.mesh.cells_dict
    for name in _VOLUME_BLOCKS.get(int(dim), ()):
        if name in cd:
            return name
    curved = {1: "line3", 2: "triangle6"}.get(int(dim), "tetra10")
    if curved in cd:
        return _VOLUME_BLOCKS[int(dim)][0]
    raise NotImplementedError(
        f"no supported volume cell block for a {dim}-D mesh; expected one of {_VOLUME_BLOCKS.get(int(dim), ())}, "
        f"found {sorted(cd)}."
    )


def _basix_ordered(cells: np.ndarray, cell_type: str) -> np.ndarray:
    """``cells`` with each cell's vertices reordered from meshio/VTK order into basix's.

    A no-op for simplices (the two libraries agree); a real permutation for a quad or hex, where
    skipping it silently evaluates the basis on a bow-tie. Topology (facets, region masks, normals)
    keeps the mesh's own order -- only the arrays that meet a tabulated BASIS are permuted.
    """
    from .fem_lagrange import vtk_to_basix_vertex_perm

    perm = vtk_to_basix_vertex_perm(cell_type)
    return cells if np.array_equal(perm, np.arange(len(perm))) else np.asarray(cells)[:, perm]


def _refuse_nonconforming_promotion(domain, order: int) -> None:
    """Refuse order > 1 on a ``shape.regions(..., conforming=False)`` domain.

    `_promote_to_degree` dedups synthesised nodes by physical COORDINATE, which is the right
    conformity test for one body and the wrong one for two: a non-conforming interface is coincident
    *on purpose*, so every higher-order node the promotion adds there is merged across the two bodies
    and welds them. Measured on a two-body bar: 37 nodes referenced by BOTH bodies, all at the
    interface. Harmless for a tie (it wanted continuity anyway) and wrong for contact, where those
    DOFs can then never separate -- silent either way. See plans/p2-promotion-entity-keys.md for the
    fix (key on the topological entity instead); refused until then. Shared by the simplex and
    tensor-product promotion paths, since the dedup they run is the same one.
    """
    # Lifted: `_promote_to_degree(entity_keys=True)` keys on the topological entity, so two
    # coincident bodies no longer weld. The one combination still refused is a non-conforming
    # interface on a HANGING-NODE mesh: those need opposite dedup rules (see `_promote_to_degree`)
    # and one mesh cannot have both.
    if (
        order > 1
        and getattr(domain, "_fem_hanging_nodes", None)
        and any(_is_nonconforming_side(t) for t in (getattr(domain, "_interface_registry", {}) or {}))
    ):
        raise NotImplementedError(
            f"order-{order} elements on a mesh that is BOTH locally refined (hanging nodes) and has "
            "a shape.regions(..., conforming=False) interface: the higher-order promotion must MERGE "
            "coincident nodes across a 2:1 refinement and must NOT merge them across two coincident "
            "bodies, and those cannot both hold on one mesh. Use order-1, or drop one of the two."
        )


def _ek(domain) -> bool:
    """Key the higher-order promotion on entities? Only when two bodies are coincident ON PURPOSE."""
    return any(_is_nonconforming_side(t) for t in (getattr(domain, "_interface_registry", {}) or {}))


def _curved_quads(domain, cell_type) -> bool:
    """Whether a quadrilateral mesh is to carry its high-order nodes on the true boundary (``shape.quad().curved()``)."""
    plan = getattr(domain, "_shape_plan", None)
    return cell_type == "quad" and plan is not None and int(getattr(plan, "_mesh_order", 1)) > 1


def _get_mesh(domain, dim: int, order: int):
    """P1 base mesh + optionally promoted P{order} mesh, both as NumPy arrays.

    Returns ``(pts_p1, cells_p1, pts_f, cells_f)`` where:

    * ``pts_p1, cells_p1`` — the original P1 mesh (used for region masks and facets).
    * ``pts_f, cells_f`` — same as P1 when ``order=1``; promoted P2 when ``order=2``.

    ``cells_p1`` stays in the mesh's own (meshio/VTK) vertex order because the topology machinery
    is written against it; ``cells_f`` is what the tabulated basis sees and is therefore in basix
    order. The two differ only for quadrilaterals and hexahedra.
    """
    cell_type = mesh_cell_type(domain, dim)
    if cell_type in TENSOR_PRODUCT_CELLS:
        cells_p1 = np.asarray(domain.mesh.cells_dict[cell_type], dtype=np.int64)
        pts_all = np.asarray(domain.mesh.points)[:, :dim]
        cells_b = _basix_ordered(cells_p1, cell_type)  # the order a tabulated basis is written in
        if order == 1:
            return pts_all, cells_p1, pts_all, cells_b
        _refuse_nonconforming_promotion(domain, order)
        pts_f, cells_f = _promote_to_degree(
            pts_all, cells_b, lagrange_interp_points(dim, order, cell_type), cell_type, entity_keys=_ek(domain)
        )
        if _curved_quads(domain, cell_type):
            from .fem_curved import curve_boundary_nodes

            pts_f = curve_boundary_nodes(domain._shape_plan, pts_f, cells_b, cells_f, order)
        # Both arrays share one id space, as on the curved path: `_promote_to_degree` keeps the
        # original vertices at ids 0..nv-1, so the P1 connectivity still indexes `pts_f` correctly.
        # That matters because the geometry gather reads the ASSEMBLY connectivity against `pts_p1`
        # on a non-affine cell -- returning the vertex-only array here would index a Q{k}-wide
        # connectivity into it.
        return pts_f, cells_p1, pts_f, cells_f
    # meshio names the simplex cell block "triangle" (2D) / "tetra" (3D) -- distinct from the basix
    # CellType name "tetrahedron" the facet machinery uses.
    meshio_key = {1: "line", 2: "triangle"}.get(dim, "tetra")
    curved_key = {1: "line3", 2: "triangle6"}.get(dim, "tetra10")
    cd = domain.mesh.cells_dict
    pts_all = np.asarray(domain.mesh.points)[:, :dim]

    if curved_key in cd:
        # CURVED (isoparametric) mesh from `shape.curved()`: gmsh already placed the higher-order nodes
        # on the CAD surface, so they must be USED, never re-synthesised. The first dim+1 columns of a
        # curved cell are its vertices, giving the P1 sub-mesh the facet/region machinery wants -- kept
        # in the SAME id space as the curved mesh so a node id means one thing everywhere (the promoted
        # path below builds a second array precisely because it has no such nodes to point at).
        cells_c = np.asarray(cd[curved_key], dtype=np.int64)
        cells_v = cells_c[:, : dim + 1]
        if order != 2:
            # Isoparametric means geometry order == basis order. A curved mesh under a P1 basis puts
            # the midside DOF coordinates (on the arc) and the geometric map (from the chord) in
            # disagreement -- an inconsistent discretisation, not merely a coarse one.
            raise ValueError(
                f"shape.curved() gives order-2 geometry but this field is P{order}. Isoparametric "
                f"geometry needs a matching basis: pass element_type='{'TRI6' if dim == 2 else 'TET10'}' "
                "(or order=2) to jno.fem, or drop .curved() to mesh straight-sided."
            )
        return pts_all, cells_v, pts_all, cells_c[:, _gmsh_to_basix_perm(pts_all, cells_c, dim, order)]

    pts_p1 = pts_all
    cells_p1 = np.asarray(cd[meshio_key], dtype=np.int64)
    if order == 1:
        return pts_p1, cells_p1, pts_p1, cells_p1
    # `_promote_to_degree` dedups synthesised nodes by physical COORDINATE, which is the right
    # conformity test for one body and the wrong one for two: a `conforming=False` interface is
    # coincident *on purpose*, so every P2+ node the promotion adds there is merged across the two
    # bodies and welds them. Measured on a two-body bar: 37 nodes referenced by BOTH bodies, all at the
    # interface. Harmless for a tie (it wanted continuity anyway) but wrong for contact, where those
    # DOFs can then never separate -- and silent either way. See plans/p2-promotion-entity-keys.md for
    # the fix (key on the topological entity instead); refused until then.
    _refuse_nonconforming_promotion(domain, order)
    if dim not in (1, 2, 3):
        raise NotImplementedError(f"Dimension {dim} not supported by native assembler.")
    # P{order} node mesh: place the element's reference interpolation points (basix DOF order) on each
    # cell and dedup by coordinate. One code path for P2 and P3+ (the P2 midpoints are the k=2 case).
    pts_f, cells_f = _promote_to_degree(pts_p1, cells_p1, lagrange_interp_points(dim, order), entity_keys=_ek(domain))
    return pts_p1, cells_p1, pts_f, cells_f


def _lagrange_simplex(dim: int, degree: int, quad_degree: Any = None, cell_type: Any = None):
    """The Lagrange ``ElementSpec`` for a cell: interval / triangle / tetrahedron / quad / hexahedron.

    One dispatcher, because the assembler and the VPINN context builder both need it and a second
    per-site conditional is how a dimension gets silently left out. ``cell_type`` names the cell
    directly; without it the dimension picks the simplex, which is what every existing caller means.
    """
    if cell_type is not None:
        from .fem_lagrange import lagrange_on

        return lagrange_on(cell_type, degree, quad_degree)
    builder = {1: lagrange_interval, 2: lagrange_triangle}.get(int(dim), lagrange_tet)
    return builder(degree, quad_degree)


class _ConstantSpec:
    """The element of a CONSTANT field (``domain.unknown(..., constant=True)``): one basis function equal to
    one on every cell, with zero gradient and Hessian. It borrows the quadrature rule of the mesh element it
    is assembled beside, so every field still integrates on one shared rule."""

    def __init__(self, base):
        nq = int(np.asarray(base.quad_points).shape[0])
        self.quad_points = base.quad_points
        self.quad_weights = base.quad_weights
        self.ref_values = np.ones((nq, 1, 1))
        dim = int(np.asarray(base.ref_grads).shape[-1])
        self.ref_grads = np.zeros((nq, 1, 1, dim))
        self.ref_hess = np.zeros((nq, 1, dim, dim))
        for name in ("degree", "dim"):
            if hasattr(base, name):
                setattr(self, name, getattr(base, name))


def _constant_face_table(table):
    """A facet table for a constant field: the same facet rule, a single basis value of one, zero gradient."""
    if table is None:
        return None
    phi, dphi, qp, tangs, w = table
    return (
        jnp.ones(phi.shape[:2] + (1,), phi.dtype),
        jnp.zeros(dphi.shape[:2] + (1,) + dphi.shape[3:], dphi.dtype),
        qp,
        tangs,
        w,
    )


def _real_dirichlet_values(gs: Any, region: str) -> np.ndarray:
    """Essential values as float64, refusing a genuinely complex one instead of dropping its imaginary part.

    A complex weak form assembles as two real legs sharing one Dirichlet row set, and these values feed
    both. That is well posed for a **real** ``g``: the fused block imposes ``x_r - x_i = g`` and
    ``x_r + x_i = g``, i.e. ``Re u = g`` with ``Im u = 0``. For a complex ``g`` it is not expressible —
    pinning ``Im u = g_i`` needs the imaginary leg's Dirichlet rows zeroed rather than set to identity,
    and the symmetric elimination's *column* lift is cross-leg (the real equation's known-column term is
    ``A_r[:,j] g_r - A_i[:,j] g_i``, which no per-leg elimination can produce).

    These call sites used to cast with ``float(...)`` / ``.astype(float)``, so ``Im(g)`` vanished behind
    a numpy ``ComplexWarning`` and the solve returned a plausible, wrong field: measured 8.9e-1 relative
    error on ``u = (1+2j)x`` over a unit square, with no error raised. Refuse instead.
    """
    arr = np.asarray(gs)
    if np.iscomplexobj(arr) and np.any(np.abs(arr.imag) > 0.0):
        raise NotImplementedError(
            f"jno.fem: a COMPLEX essential value on region {region!r} is not supported — a complex form's "
            "Re/Im legs share one Dirichlet row set, which can impose Re u = g with Im u = 0 but not a "
            "prescribed Im u. Use a real essential value and carry the complex part in the operator or "
            "the source."
        )
    # Returned UNCHANGED (not cast): each call site keeps its own conversion, so this guard adds a check
    # and changes nothing else — a real value still takes exactly the path it always did.
    return gs


def _region_node_ids_from_cells(domain, region: str, cells: np.ndarray) -> Any:
    """Node ids of a **volume sub-region** or an internal **interface**, from mesh topology.

    ``None`` when ``region`` is neither, so the caller falls through to the boundary-facet path.

    Both cases have no boundary facets of their own, and resolving them through the boundary path (or
    through a proximity test against a region's sampled points) drops most of the node set **silently**
    — an essential condition that stops being imposed. Measured on a two-region channel:
    ``v("fluid|solid") - 0`` pinned **4 of 21** interface nodes (only the two endpoints that happen to
    lie on the outer boundary), and a pin on a volume sub-region reached **32 of 33**.

    Resolved instead from the cells the assembler actually integrates over, through the same
    :func:`fem_utils._cell_region_mask` the region masking uses (a cell is in a region iff its centroid
    is), so this cannot disagree with what was assembled. ``cells`` is the FIELD's connectivity, so a P2
    edge midpoint on the interface is included: it belongs to a cell on each side, and the intersection
    below keeps exactly the nodes both sides share.
    """
    src = set(getattr(domain, "_source_regions", None) or {}) | set(getattr(domain, "_shape_regions", None) or {})
    if not src:
        return None
    cells = np.asarray(cells)

    def _nodes(r):
        m = np.asarray(_cell_region_mask(domain, r)).reshape(-1)
        return unique_values(cells[m > 0]) if m.shape[0] == cells.shape[0] else None

    if region in src:
        return _nodes(region)
    # The CONFORMING interface tag `A|B` — shared nodes, so the intersection of the two cell node sets.
    # The non-conforming side tags (`A|B.A`) are deliberately not handled here: those faces are
    # duplicated rather than shared, the tie machinery owns them, and a Dirichlet on one is the
    # tie-overlap case that is refused elsewhere.
    if region.count("|") == 1 and "." not in region:
        a, b = region.split("|")
        if a in src and b in src:
            na, nb = _nodes(a), _nodes(b)
            if na is not None and nb is not None:
                return np.intersect1d(na, nb)
    return None


def _region_node_ids_from_pts(domain, region: str, pts_all: np.ndarray) -> List[int]:
    """Node ids in ``pts_all`` for ``region`` — a **geometric interior sub-region**
    (``domain.region(name, polygon)``) by point-in-polygon, else the region's location function.

    A shapely polygon is not jax-traceable, so an interior sub-region cannot go through the jax
    ``_make_tag_location_fn`` path below; it is resolved here in numpy. This is what lets a subdomain
    solve (domain decomposition) restrict/pin on a named sub-region."""
    ptags = getattr(domain, "_polygon_tags", {})
    if region in ptags and ptags[region][0] == "interior":
        pts = np.asarray(pts_all)
        try:
            from shapely import contains_xy  # vectorized (shapely >= 2.0.2)

            hits = np.asarray(contains_xy(ptags[region][1].buffer(1e-9), pts[:, 0], pts[:, 1]))
        except (ImportError, AttributeError):
            from shapely.geometry import Point

            g = ptags[region][1].buffer(1e-9)
            hits = np.array([g.contains(Point(float(q[0]), float(q[1]))) for q in pts])
        return list(np.where(hits.reshape(-1))[0])

    # Via `tag_node_mask`, which evaluates a `domain.tag` predicate in numpy float64. Reading the
    # coordinates into a JAX array here instead truncated them to float32 (x64 off), so a tag
    # tolerance finer than float32 eps selected nothing -- the same defect the 1D assembler had.
    # The boundary path (`_boundary_node_ids`) already applied `_tag_predicates` in numpy; this is
    # the fallback path (no facets, or an interior pin), which did not.
    mask = domain.tag_node_mask(region, np.asarray(pts_all))
    if mask is None:
        raise ValueError(f"jno.fem (native): region {region!r} has no location function.")
    return list(np.where(mask)[0])


# ---------------------------------------------------------------------------
# Face (edge) pre-tabulation for surface integration
# ---------------------------------------------------------------------------


#: A quadrilateral facet's nodes come out of the topology tables in PERIMETER-CYCLIC order
#: (a, b, c, d around the face), while basix numbers a quadrilateral's vertices lexicographically
#: ((0,0), (1,0), (0,1), (1,1)). This reindexes the former into the latter. Pairing cyclic corners
#: with a basix quad basis without it yields a BOW-TIE whose Jacobian changes sign inside the face.
_CYCLIC_TO_BASIX_QUAD = [0, 1, 3, 2]


def _refuse_tensor_product(cell_type: Any, what: str, because: str) -> None:
    """Refuse a still-simplex-only path on a quad/hex mesh by NAME, not by shape error.

    These paths compute cell or facet geometry with simplex formulae (one Jacobian per cell from
    ``verts[i+1] - verts[0]``, one normal and area element per facet). Handed a tensor-product cell
    they do not produce a wrong answer -- they produce a bare broadcasting error between two basis
    sizes, which says nothing about what is missing. Returns ``False`` when it does not refuse, so
    it can be used inline in a conditional.
    """
    if cell_type in TENSOR_PRODUCT_CELLS:
        raise NotImplementedError(
            f"{what} on a {cell_type} mesh is not supported yet: {because} Volume terms and Dirichlet "
            "conditions do work on quad/hex meshes -- use those, or a simplicial mesh for this problem."
        )
    return False


def _refuse_tensor_product_surface(cell_type: Any) -> None:
    """Surface integrals: supported on quadrilaterals, still refused on hexahedra.

    The split is geometric, not incidental. Restricted to one edge a bilinear map is LINEAR, so a
    quadrilateral's facet is a straight segment with a constant tangent and a single normal -- the
    facet machinery needs only the right basis and a Jacobian formed from the geometry basis. A
    hexahedron's facet is a bilinear SURFACE: its normal and area element vary across the facet and
    need Nanson's formula per quadrature point, and the frozen one-normal-per-facet orientation the
    assembler carries has no per-point analogue yet.
    """
    return False


def _build_face_tables(elem_degree: int, quad_degree: int, dim: int = 2, cell_type: str = ""):
    """Pre-tabulate the parent-cell Lagrange basis at the quad points of each local facet.

    Dimension-generic: a 2D triangle's facets are its 3 edges (1-D Gauss quadrature); a 3D tet's
    facets are its 4 triangular faces (2-D triangle quadrature). The facet ordering matches
    ``build_facet_connectivity`` (``_LOCAL_FACES_TRI`` / ``_LOCAL_FACES_TET``) so a connectivity
    ``local_face`` index ``k`` selects the right table.

    Returns ``(face_phi, face_dphi_ref, face_ref_qp, face_ref_tangs, face_w)``:

    * ``face_phi``       ``(n_faces, n_q, n_dof)``       parent basis values at facet qp.
    * ``face_dphi_ref``  ``(n_faces, n_q, n_dof, dim)``  reference-domain gradients.
    * ``face_ref_qp``    ``(n_faces, n_q, dim)``         parent-reference coords of facet qp.
    * ``face_ref_tangs`` ``(n_faces, dim-1, dim)``       the ``dim-1`` reference tangent vectors that
      span each facet (one edge tangent in 2D; two face tangents in 3D). The physical area element is
      ``|J·t|`` (2D edge length) or ``|（J·t0) × (J·t1)|`` (3D face area), formed in ``_surf_elem_res``.
    * ``face_w``         ``(n_q,)``                      reference-facet quadrature weights (1-D Gauss
      on [0, 1] summing to 1 in 2D; triangle weights summing to 1/2 in 3D).
    """
    import basix
    from basix import CellType

    from .fem_facets import local_faces_in_basix_order

    if cell_type in ("hexahedron", "hex"):
        # A hexahedron's facet is a QUADRILATERAL, so the facet rule is a quad rule and the facet is
        # parameterised bilinearly. On the REFERENCE hex every face is a unit square (verified for
        # all six), so its two tangents are constant -- all the variation that makes a hex face a
        # curved surface enters later, through the per-quadrature-point cell Jacobian.
        #
        # `local_faces_in_basix_order` lists a face's nodes in PERIMETER-CYCLIC order, while a basix
        # quadrilateral numbers its vertices lexicographically. `_CYCLIC_TO_BASIX_QUAD` reconciles
        # the two; pairing them without it makes the face a bow-tie whose normal flips inside it.
        cell = CellType.hexahedron
        ref_verts = np.asarray(basix.geometry(cell))
        local_faces, _nfn = local_faces_in_basix_order(cell_type)
        qp_quad, face_w = (np.asarray(x) for x in basix.make_quadrature(CellType.quadrilateral, quad_degree))
        _fq = _lagrange_basix(CellType.quadrilateral, 1)
        _tabq = np.asarray(_fq.tabulate(1, qp_quad))  # (1+2, n_q, 4, 1)

        def _facet_qp_tangs(nodes):
            V = ref_verts[list(np.asarray(nodes)[_CYCLIC_TO_BASIX_QUAD])]  # (4, 3) basix quad order
            ref_qp = _tabq[0, :, :, 0] @ V  # (n_q, 3): x(s,t) = sum_a N_a(s,t) v_a
            return ref_qp, np.stack([V[1] - V[0], V[2] - V[0]])  # constant on a reference face
    elif cell_type in ("quad", "quadrilateral"):
        # A quadrilateral's facet is a straight 2-node edge, exactly as a triangle's is: restricted
        # to one edge the bilinear map is LINEAR in the edge parameter, so the edge stays straight
        # and its tangent is constant. Only the reference cell, its vertices and the basis change.
        cell = CellType.quadrilateral
        ref_verts = np.asarray(basix.geometry(cell))
        local_faces, _nfn = local_faces_in_basix_order(cell_type)
        gp_1d, face_w = (np.asarray(x) for x in _line_quadrature(quad_degree))

        def _facet_qp_tangs(nodes):
            va, vb = ref_verts[nodes[0]], ref_verts[nodes[1]]
            ref_qp = va[None, :] * (1.0 - gp_1d[:, None]) + vb[None, :] * gp_1d[:, None]
            return ref_qp, np.stack([vb - va])
    elif dim == 2:
        cell, ref_verts, local_faces = CellType.triangle, _REF_TRI_VERTS, _LOCAL_FACES_TRI
        gp_1d, face_w = (np.asarray(x) for x in _line_quadrature(quad_degree))

        def _facet_qp_tangs(nodes):  # an edge between two vertices
            va, vb = ref_verts[nodes[0]], ref_verts[nodes[1]]
            ref_qp = va[None, :] * (1.0 - gp_1d[:, None]) + vb[None, :] * gp_1d[:, None]  # (n_q, 2)
            return ref_qp, np.stack([vb - va])  # tangs (1, 2)
    else:
        cell, ref_verts, local_faces = CellType.tetrahedron, _REF_TET_VERTS, _LOCAL_FACES_TET
        qp_tri, face_w = (np.asarray(x) for x in basix.make_quadrature(CellType.triangle, quad_degree))

        def _facet_qp_tangs(nodes):  # a triangular face spanned by three vertices
            va, vb, vc = ref_verts[nodes[0]], ref_verts[nodes[1]], ref_verts[nodes[2]]
            xi, eta = qp_tri[:, 0], qp_tri[:, 1]
            ref_qp = va[None] * (1 - xi - eta)[:, None] + vb[None] * xi[:, None] + vc[None] * eta[:, None]
            return ref_qp, np.stack([vb - va, vc - va])  # tangs (2, 3)

    elem = _lagrange_basix(cell, elem_degree)
    phi_list, dphi_list, qp_list, tang_list = [], [], [], []
    # A facet's vertex count is a property of the CELL, not the dimension: `dim` is right for a
    # simplex facet and for a quad edge, and takes three of a hexahedron's four face nodes.
    _n_fv = _face_table(cell_type)[1] if cell_type else dim
    for entry in local_faces:
        ref_qp, tangs = _facet_qp_tangs(entry[:_n_fv])  # the facet's vertex local ids
        tab = elem.tabulate(1, ref_qp)  # (1 + dim, n_q, n_dof, 1)
        phi_list.append(tab[0, :, :, 0])  # (n_q, n_dof)
        dphi_list.append(np.stack([tab[1 + d, :, :, 0] for d in range(dim)], axis=-1))  # (n_q, n_dof, dim)
        qp_list.append(ref_qp)
        tang_list.append(tangs)

    return (
        jnp.asarray(np.stack(phi_list)),  # (n_faces, n_q, n_dof)
        jnp.asarray(np.stack(dphi_list)),  # (n_faces, n_q, n_dof, dim)
        jnp.asarray(np.stack(qp_list)),  # (n_faces, n_q, dim)
        jnp.asarray(np.stack(tang_list)),  # (n_faces, dim-1, dim)
        jnp.asarray(face_w),  # (n_q,)
    )


def _GSPEC(K):
    """einsum spec pushing reference gradients forward by ``K = J⁻¹``, per cell or per quad point.

    The surface twin of :func:`fem_lagrange.identity_pushforward`'s rank dispatch: a simplex facet
    has one ``K`` for the whole cell, a tensor-product facet one per quadrature point.
    """
    return "qnd,qdD->qnD" if getattr(K, "ndim", 2) == 3 else "qnd,dD->qnD"


def _facet_nanson_normal(J, tangs, sign):
    """Unit outward normal at each facet quadrature point, by Nanson's formula.

    The physical tangents ``T_i = J · t_i`` span the facet's tangent plane *at that point*, so their
    cross product is the (unnormalised) normal there — which is exactly the quantity
    :func:`_facet_area_element` already forms to take its magnitude. On a straight facet it is
    constant and this reproduces the frozen per-facet normal; on a hexahedron's **bilinear** facet it
    genuinely varies, which is the whole reason this exists.

    ``sign`` is the frozen ±1 outward orientation of the facet. It stays a per-facet constant even
    when the direction does not: the sign is a discrete choice tied to the facet's vertex ordering,
    and a non-inverted facet's normal cannot swing into the opposite hemisphere within the facet.

    Returns ``(n_q, dim)``. Nanson, *Messenger of Mathematics* 7 (1878) 182.
    """
    T = jnp.einsum("td,qDd->qtD", tangs, J) if J.ndim == 3 else (tangs @ J.T)[None, ...]
    n = jnp.cross(T[:, 0], T[:, 1]) if T.shape[1] == 2 else jnp.stack([T[:, 0, 1], -T[:, 0, 0]], axis=-1)
    return sign * n / (jnp.linalg.norm(n, axis=-1, keepdims=True) + 1e-300)


def _facet_area_element(J, tangs):
    """Physical facet measure element from the reference tangents ``tangs`` (``dim-1, dim``) pushed
    forward by the cell Jacobian ``J`` (``dim, dim``): the edge length ``|J·t|`` in 2D, the face area
    ``|(J·t0) × (J·t1)|`` in 3D. Multiplying it by the reference-facet weights gives ``dS``."""
    if tangs.shape[0] == 0:  # 1-D: a "facet" is a point, whose measure is 1 (dS = 1, not a length)
        return jnp.asarray(1.0, dtype=J.dtype)
    if J.ndim == 3:
        # One Jacobian per facet quadrature point (a tensor-product cell): the measure follows it and
        # becomes a (n_q,) array, which multiplies the reference weights exactly as the scalar does.
        T = jnp.einsum("td,qDd->qtD", tangs, J)  # (n_q, dim-1, dim) physical tangents
        return (
            jnp.linalg.norm(T[:, 0], axis=-1) if T.shape[1] == 1 else jnp.linalg.norm(jnp.cross(T[:, 0], T[:, 1]), axis=-1)
        )
    T = tangs @ J.T  # (dim-1, dim) physical tangents
    return jnp.linalg.norm(T[0]) if T.shape[0] == 1 else jnp.linalg.norm(jnp.cross(T[0], T[1]))


def _face_normals_jax(points, facet_verts, sign):
    """Differentiable outward unit boundary-facet normals ``(n_bfaces, dim)`` from (traced) vertex
    positions -- the JAX companion of the host-numpy :func:`fem_facets.compute_face_normals`, so a facet's
    normal re-evaluates (and stays differentiable) when its vertices move (trainable coordinates / ALE).

    ``facet_verts`` is ``(n_bfaces, dim)`` P1 vertex ids per facet (``conn.face_nodes``); ``sign`` is a
    precomputed ``±1`` per facet fixing the outward orientation. The raw normal is the 90°-rotated edge
    tangent (2D) or the edge cross product (3D); the orientation sign is **frozen** because it is locally
    constant -- it only flips at element inversion (tangling), the same validity envelope as ``detJ``. See
    plans/differentiable-r-adaptivity.md (Feature 3)."""
    v = points[facet_verts]  # (n_bfaces, n_face_nodes, dim)
    dim = v.shape[-1]
    if dim == 2:  # edge -> rotate the tangent 90°
        t = v[:, 1] - v[:, 0]
        n_raw = jnp.stack([t[:, 1], -t[:, 0]], axis=1)
    else:  # triangular face -> cross product of two edges
        n_raw = jnp.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n = sign[:, None] * n_raw
    return n / jnp.linalg.norm(n, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# Native fem_context for the VPINN / grouped-weak-form path
# ---------------------------------------------------------------------------


def build_native_fem_context(domain, *, element_type, quad_degree, vec=1, neumann_tags=(), dirichlet_node_ids=None):
    """Build ``domain.fem_context`` for the VPINN / grouped-weak-form evaluator
    (``trace_evaluator._eval_grouped_assembly``).

    Returns ``(fem_context, vol_quad_points, surface_quad_by_tag, surface_normals_by_tag)``,
    computed from the native Lagrange element + facet machinery. The geometry is affine-simplex
    (P1 vertices), so the cell Jacobian, ``JxW`` and physical gradients are exact for P1/P2 nodal
    bases.
    """
    if getattr(domain, "_trainable_coords", None):
        raise NotImplementedError(
            "jno.fem: the VPINN / grouped weak-form context is built once from the reference mesh, so "
            "coordinate parameters (`x.trainable()`, a parametric shape) would not move it. Not supported "
            "yet; use an FE field (`d.unknown()`), whose assembly follows the moving mesh."
        )
    dim = int(domain.dimension)
    # element-type label -> polynomial order: TRI6/TET10 == P2; generic "TRI-P{k}"/"TET-P{k}" carries k.
    order = 2 if element_type in ("TRI6", "TET10") else (int(element_type.split("-P")[1]) if "-P" in element_type else 1)
    quad_degree = max(quad_degree, 2 * order)

    _refuse_tensor_product(
        mesh_cell_type(domain, dim),
        "the VPINN / grouped-weak-form context",
        "this second assembler forms ONE Jacobian per cell from `verts[i+1] - verts[0]`, a simplex "
        "formula, where a bilinear cell needs one per quadrature point.",
    )
    pts_p1, cells_p1, pts_f, cells_f = _get_mesh(domain, dim, order)
    spec = _lagrange_simplex(dim, order, quad_degree)
    ref_vals = jnp.asarray(spec.ref_values)  # (n_q, n_dof, 1)
    ref_grads = jnp.asarray(spec.ref_grads)  # (n_q, n_dof, 1, dim)
    qp = jnp.asarray(spec.quad_points)  # (n_q, dim)
    qw = jnp.asarray(spec.quad_weights)  # (n_q,)
    n_q, n_dof = int(qw.shape[0]), int(ref_vals.shape[1])
    test_vec = int(vec)

    pts_j = jnp.asarray(pts_p1)
    cells_p1_j = jnp.asarray(cells_p1, dtype=jnp.int32)
    cells_f_j = jnp.asarray(cells_f, dtype=jnp.int32)
    n_cells = int(cells_f.shape[0])
    num_total_nodes = int(pts_f.shape[0])

    def _cell(c):
        verts = pts_j[cells_p1_j[c]]  # (dim+1, dim) — P1 geometry vertices
        J = jnp.stack([verts[i + 1] - verts[0] for i in range(dim)], axis=1)  # (dim, dim)
        detJ = small_det(J)
        phi, dphi = identity_pushforward(ref_vals, ref_grads, J, detJ)  # (n_q,n_dof), (n_q,n_dof,dim)
        JxW = qw * jnp.abs(detJ)  # (n_q,)
        xq = verts[0] + qp @ J.T  # (n_q, dim)
        return phi, dphi, JxW, xq

    phis, dphis, JxWs, xqs = jax.vmap(_cell)(jnp.arange(n_cells))

    N_flat = phis.reshape(-1, n_dof)  # (n_cells*n_q, n_dof)
    dN_dx_flat = dphis.reshape(-1, n_dof, dim)  # (n_cells*n_q, n_dof, dim)
    # v_grads_JxW = physical test gradient * JxW, broadcast over the test-vec component axis
    vg = (dphis * JxWs[:, :, None, None])[:, :, :, None, :]  # (n_cells,n_q,n_dof,1,dim)
    v_grads_JxW_flat = jnp.broadcast_to(vg, (n_cells, n_q, n_dof, test_vec, dim)).reshape(-1, n_dof, test_vec, dim)
    quad_points = xqs.reshape(-1, dim)

    # Nodal areas int |phi_i|: the per-row scale of the VPINN residual (_eval_grouped_assembly). The
    # absolute value keeps every row positive -- a P2 vertex basis function integrates to ZERO on a
    # simplex, so the signed int phi_i scaled those rows by 1/round-off -- and changes nothing for P1,
    # whose basis functions are non-negative. The rule is exact to degree 2*order with positive weights,
    # so sum_q w_q phi_i^2 = int phi_i^2 > 0: the quadrature of |phi_i| is positive on a proper cell.
    local_areas = jnp.einsum("cq,cqa->ca", JxWs, jnp.abs(phis))
    global_areas = jax.ops.segment_sum(local_areas.reshape(-1), cells_f_j.reshape(-1), num_segments=num_total_nodes)

    dirichlet_nodes = (
        jnp.asarray(sorted(set(int(i) for i in dirichlet_node_ids)), dtype=jnp.int32)
        if dirichlet_node_ids
        else jnp.asarray([], dtype=jnp.int32)
    )

    fem_context = {
        "cells": cells_f_j,
        "flat_cells": cells_f_j,
        "global_areas": global_areas,
        "N_flat": N_flat,
        "dN_dx_flat": dN_dx_flat,
        "v_grads_JxW_flat": v_grads_JxW_flat,
        "JxW": JxWs,
        "quad_points": quad_points,
        "test_vec": test_vec,
        "num_total_nodes": num_total_nodes,
        "dirichlet_nodes": dirichlet_nodes,
        "surface_data": {},
    }

    # ---- surface_data per Neumann tag (boundary weak terms) ----
    surface_quad_by_tag: dict = {}
    surface_normals_by_tag: dict = {}
    if neumann_tags:
        cell_key = {1: "interval", 2: "triangle"}.get(dim, "tetrahedron")
        conn = build_facet_connectivity(cells_p1, cell_key)
        normals_all = compute_face_normals(pts_p1, conn, cells_p1, cell_key) if conn.n_bfaces > 0 else np.zeros((0, dim))
        fp_phi, fp_dphi_ref, fp_qp, fp_tangs, gw_face = _build_face_tables(order, quad_degree, dim)
        for tag in neumann_tags:
            region_nodes = {int(n) for n in _region_node_ids_from_pts(domain, tag, pts_p1)}
            face_ids = [
                fi
                for fi in range(conn.n_bfaces)
                if all(int(conn.face_nodes[fi, j]) in region_nodes for j in range(conn.face_nodes.shape[1]))
            ]
            if not face_ids:
                continue
            face_ids_j = jnp.asarray(face_ids, dtype=jnp.int32)
            parent = jnp.asarray(conn.parent_cell, dtype=jnp.int32)[face_ids_j]
            lface = jnp.asarray(conn.local_face, dtype=jnp.int32)[face_ids_j]
            normals_j = jnp.asarray(normals_all)[face_ids_j]

            def _face(c, k, n_vec, _fp=fp_phi, _fd=fp_dphi_ref, _fq=fp_qp, _ft=fp_tangs, _gw=gw_face):
                verts = pts_j[cells_p1_j[c]]
                J = jnp.stack([verts[i + 1] - verts[0] for i in range(dim)], axis=1)
                K = small_inv(J)
                phi_f = _fp[k]  # (n_fq, n_dof)
                dphi_f = jnp.einsum("qnd,dD->qnD", _fd[k], K)  # (n_fq, n_dof, dim)
                jac_f = _facet_area_element(J, _ft[k])  # edge length (2D) / face area (3D)
                nanson = _gw * jac_f  # (n_fq,)
                xq_f = verts[0] + _fq[k] @ J.T  # (n_fq, dim)
                return phi_f, dphi_f, nanson, xq_f

            phi_fs, dphi_fs, nanson_fs, xq_fs = jax.vmap(_face)(parent, lface, normals_j)
            # (n_faces, n_fq, n_dof), (n_faces, n_fq, n_dof, dim), (n_faces, n_fq), (n_faces, n_fq, dim)
            n_fq = int(phi_fs.shape[1])
            parent_nodes = cells_f_j[parent]  # (n_faces, n_loc) global parent-cell node ids
            local_b_areas = jnp.einsum("fq,fqn->fn", nanson_fs, phi_fs)
            global_b_areas = jax.ops.segment_sum(
                local_b_areas.reshape(-1), parent_nodes.reshape(-1), num_segments=num_total_nodes
            )
            quad_pts_flat = xq_fs.reshape(-1, dim)
            # outward normals broadcast to every face quad point
            quad_normals = jnp.broadcast_to(normals_j[:, None, :], (len(face_ids), n_fq, dim)).reshape(-1, dim)

            fem_context["surface_data"][tag] = {
                "flat_parent_nodes": parent_nodes.reshape(-1),
                "face_shape_vals": phi_fs,
                "face_shape_grads": dphi_fs,
                "nanson_scale": nanson_fs,
                "global_boundary_areas": global_b_areas,
                "quad_points": quad_pts_flat,
                "quad_normals": quad_normals,
            }
            surface_quad_by_tag[tag] = np.asarray(quad_pts_flat)
            surface_normals_by_tag[tag] = np.asarray(quad_normals)

    return fem_context, np.asarray(quad_points), surface_quad_by_tag, surface_normals_by_tag


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def _symmetric_ic_values(raw, n, n_nodes):
    """A whole-field initial value of a symmetric ``n x n`` field -> its stored upper triangle.

    ``raw`` is flat: one constant, one ``n x n`` matrix, or one matrix per node (it is already stored-size
    when the user wrote the ``n(n+1)/2`` values themselves). An asymmetric matrix is refused when the value
    is concrete; a traced one (a trainable initial state) is read by its upper triangle."""
    nn2 = n * n
    if raw.size not in (nn2, n_nodes * nn2):
        return raw
    full = raw.reshape(-1, n, n)
    if not isinstance(full, jax.core.Tracer):
        f = np.asarray(full)
        gap = float(np.max(np.abs(f - np.swapaxes(f, -1, -2)))) if f.size else 0.0
        if gap > 1e-12 * max(1.0, float(np.max(np.abs(f)))):
            raise ValueError(
                f"jno.fem: the initial value of a symmetric=True field is not symmetric (max |G - G^T| = {gap:.3g})."
            )
    iu, ju = np.triu_indices(n)
    return full[:, iu, ju].reshape(-1)


def _unique_dirichlet_pairs(pairs):
    """One ``(dof, value)`` pair per DOF; the LAST condition in the term list wins.

    A node on two Dirichlet regions (the corner where ``left`` meets ``bottom``) is named by both. Every
    consumer assumes one pair per DOF: the elimination appends one unit-diagonal triplet per pair and BCOO
    sums duplicates, so a corner node's row became ``2 s u = s g`` -- the corner solved to HALF its value,
    silently (measured: ``u = 1 + y`` on all four edges of a square gave 0.5 and 1.0 at the corners, against
    1 and 2). Two DIFFERENT values at one DOF (a lid-driven cavity's top corners: lid 1, wall 0) are a
    genuine ambiguity in the problem statement; the later condition is kept and the count is logged."""
    if not pairs:
        return pairs
    keep: Dict[int, Any] = {}
    clash = 0
    for d, g in pairs:
        d = int(d)
        if d in keep:
            try:
                if abs(float(keep[d]) - float(g)) > 1e-12 * max(1.0, abs(float(g))):
                    clash += 1
            except Exception:  # a traced (net-valued) value: no concrete comparison, the later one wins
                pass
        keep[d] = g
    if clash:
        from ..logger import get_logger

        get_logger().warning(
            f"jno.fem: {clash} DOF(s) are prescribed by two Dirichlet conditions with DIFFERENT values (nodes "
            "shared by two regions, e.g. corners). The condition written LATER in the term list is imposed there."
        )
    return list(keep.items())


def _dirichlet_value_columns(gs, vt, comp, region, field=None):
    """A Dirichlet value table ``(n_nodes, n_values)`` checked against the clamped components.

    ``n_values`` must be 1 (a scalar, the same on every clamped component) or, for an all-component clamp
    ``u(region) - g`` on a ``vt``-vector field, exactly ``vt`` (one column per component). Anything else is
    a shape the user did not mean, so it is refused rather than truncated: a vector value used to be cut
    to its first component and broadcast, which imposed ``(1.0, 1.0)`` for ``(1.0, -0.5)``."""
    n_values = gs.shape[1] if gs.ndim == 2 else 1
    if n_values == 1:
        return gs.reshape(-1)
    if field is not None and field.get("symmetric") and comp is None:
        n = int(tuple(field["value_shape"])[0])
        if n_values == n * n:
            # A full n x n value on a symmetric field: it must BE symmetric, and its upper triangle is what is
            # stored. Imposing an asymmetric value would silently keep half of it, so it is refused.
            full = np.asarray(gs, dtype=float).reshape(-1, n, n)
            gap = float(np.max(np.abs(full - np.swapaxes(full, -1, -2)))) if full.size else 0.0
            scale = max(1.0, float(np.max(np.abs(full)))) if full.size else 1.0
            if gap > 1e-12 * scale:
                raise ValueError(
                    f"jno.fem: the Dirichlet value on {region!r} is not symmetric (max |G - G^T| = {gap:.3g}), but the "
                    "field was declared symmetric=True, which stores one value per symmetric pair. Prescribe a "
                    "symmetric value, or declare the field without symmetric=True."
                )
            iu, ju = np.triu_indices(n)
            return full[:, iu, ju]
    if comp is None and n_values == vt:
        return gs
    what = f"component {int(comp)} (`u(...)[{int(comp)}] - g`)" if comp is not None else f"a {vt}-component field"
    raise ValueError(
        f"jno.fem: the Dirichlet value on {region!r} has {n_values} components per point, but it clamps {what}. "
        "Give a scalar, or one value per component for an all-component clamp `u(region) - (g0, g1, ...)`."
    )


def _time_value_components(value_node, coords, vt, comp, region):
    """How many values per point a time-varying ``g(x, t)`` has -- 1 or ``vt`` -- read from one evaluation
    at ``t = 0`` with the stored parameter values. A value that does not scale with the number of points
    (constant in space) and has several components cannot be laid out per node here: refused with the
    per-component spelling that works."""
    from ..._fem import _eval_value_node_at_time, _follows_moving_mesh

    n = int(coords.shape[0])
    if n == 0:
        return 1
    k = min(2, n)
    with _follows_moving_mesh():  # on a moving mesh only a side held still gets here (`_held_still`)
        r = np.asarray(_eval_value_node_at_time(value_node, coords[:k], 0.0))
        r1 = np.asarray(_eval_value_node_at_time(value_node, coords[:1], 0.0))
    if k == 2 and r.size == r1.size:  # constant in space
        if r1.size == 1:
            return 1
        raise NotImplementedError(
            f"jno.fem: the time-varying Dirichlet value on {region!r} is a {r1.size}-vector that does not depend "
            "on position. Write it per component, `u(region)[i] - g_i(t)`, which is supported."
        )
    per = r.size // k
    if per == 1:
        return 1
    _dirichlet_value_columns(np.zeros((1, per)), vt, comp, region)  # raises unless per == vt, all-component
    return per


#: The field key of a test function evaluated as a seeded trial field (see ``_seeded_element_residual``).
_SEED_KEY = ("__test_seed__",)
#: Internal A/B switch, read at build time: ``[None]`` seeds a kernel whose test field has more than one
#: component (:func:`_seeding_pays`), ``[True]`` seeds every provably linear piece, ``[False]`` none (tests).
_SEEDED_TEST = [None]


class _NotSeedable(Exception):
    """A seeded test-function piece did not reduce to a real scalar per quadrature point."""


#: ``piece -> (rewritten, test_nodes) | None``. Module-level and weak-keyed ON PURPOSE: the element kernels'
#: closures are walked by the compile cache's content fingerprint and its baked-array liveness check, and
#: a mutable cache inside them is neither -- it made that walk fail outright. A piece's rewrite depends on
#: the piece alone, so sharing it across builds is exact.
_SEED_CACHE: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()


def _seeded_piece(piece):
    """``(rewritten, test_nodes)`` -- ``piece`` with its test function as a trial field keyed ``_SEED_KEY``
    -- or ``None`` when ``piece`` is not provably linear in it (see ``_seeded_element_residual``)."""
    if _SEEDED_TEST[0] is False:
        return None
    try:
        return _SEED_CACHE[piece]
    except (KeyError, TypeError):
        pass
    from ...trace import TestFunction as _Test
    from ...trace import TrialFunction as _Trial
    from ...trace import substitute as _substitute
    from .solver_helper import iter_children
    from .time_route import linear_degree

    res = None
    if linear_degree(piece, lambda n: isinstance(n, _Test), strict=True) == 1:
        tests: Dict[int, Any] = {}

        def _walk(n):
            if isinstance(n, _Test):
                tests[id(n)] = n
                return
            for ch in iter_children(n) or ():
                _walk(ch)

        _walk(piece)
        proxies = {}
        for n in tests.values():
            pr = _Trial(name="seed", value_shape=getattr(n, "value_shape", ()), order=getattr(n, "order", 1),
                        space=getattr(n, "space", "Lagrange"),
                        symmetric=n.__dict__.get("symmetric", False))  # fmt: skip
            pr.field_key = _SEED_KEY
            proxies[n] = pr
        res = (_substitute(piece, proxies), tuple(tests.values()))
    try:
        _SEED_CACHE[piece] = res
    except TypeError:  # not weak-referenceable: recompute next time, it is a trace-time cost only
        pass
    return res


def _symmetrise_own_block(Ke, lo: int, hi: int):
    """``Ke`` with its square test-field block ``Ke[:, lo:hi]`` replaced by ``(B + Bᵀ)/2`` when the block's
    two triangles already agree to within the solver's symmetry gate (``linear._SYM_ULPS`` of its largest
    entry), else unchanged. Float addition commutes, so the average is BITWISE symmetric: what LDLᵀ and
    the eigs guard read. The gate is the solver's own, chosen between measured populations (a tangent's
    round-off at 0.3-0.5 ulps, the weakest genuine asymmetry -- a 1e-12 advection term -- at ~191), so a
    non-symmetric form is never averaged. Off-diagonal field blocks pair with ANOTHER kernel's block and
    are left alone; a complex block is too (its symmetry is Hermitian, not this)."""
    from .linear import _SYM_ULPS

    if Ke.ndim != 2 or hi - lo != Ke.shape[0] or jnp.iscomplexobj(Ke):
        return Ke
    B = Ke[:, lo:hi]
    gap = jnp.max(jnp.abs(B - B.T))
    scale = jnp.max(jnp.abs(B))
    sym = jnp.where(gap <= _SYM_ULPS * jnp.finfo(B.dtype).eps * scale, 0.5 * (B + B.T), B)
    return Ke.at[:, lo:hi].set(sym)


class _FusedVolumeTerms(tuple):
    """Additive volume sub-terms that share ONE test field and ONE region mask, assembled as one kernel.

    ``_split_additive_terms`` lowers a weak form to its additive pieces, and each piece used to become its
    own element kernel: its own ``lax.map`` over the cells, its own per-cell ``jacfwd`` in the tangent,
    and -- the expensive part -- its own copy of the tangent's triplet pattern. Pieces with the same test
    field and mask have the IDENTICAL pattern (same cells, same test DOFs, same local DOFs), so the
    compressed-scatter plan held one int32 per raw triplet for every piece: ``n_pieces x n_cells x
    n_test x n_local``. A stabilised 3-D Navier-Stokes momentum equation splits into 16 pieces, and on a
    16^3 P1/P1 cube those 16 identical index copies were 288 MiB of the march's 0.56 GiB peak -- more
    than the element blocks, the operator (16 MiB) and the Krylov vectors together. That, not the
    physics, is what made the device memory grow at ~35 kB per DOF.

    ``sum_i int f_i v = int (sum_i f_i) v``, so fusing them changes the answer only by the order of the
    floating-point summation: each cell sums its pieces before the one scatter, where the global
    scatter used to sum them. The pieces still evaluate one by one against the SAME per-cell field
    data (``_vol_elem_res`` builds it once), so the fused kernel is also one ``jacfwd`` per cell
    instead of one per piece.
    """

    __slots__ = ()


def _content_keyable(coeff) -> bool:
    """Can ``elem_map``'s cache key a kernel baking ``coeff`` by content? The same allow-list walk the
    cache runs (:func:`~jno.utils.solver.fem_utils._expr_digest`), with its bail tally put back: this is a
    grouping question asked at build time, not a cache miss, and the tally is what measures the misses."""
    from .fem_utils import _ELEM_MAP_STATS, _expr_digest

    saved = dict(_ELEM_MAP_STATS["content_bail"])
    try:
        return _expr_digest(coeff) is not None
    finally:
        _ELEM_MAP_STATS["content_bail"].clear()
        _ELEM_MAP_STATS["content_bail"].update(saved)


class _CellFieldData(dict):
    """One field's per-cell data, with ``shape_hess`` built only if a term actually reads it.

    ``ref_hess`` is tabulated for **every** Lagrange element (``lagrange_tri``/``lagrange_tet`` fill
    it unconditionally), so the old ``if ref_hess is not None`` guard never fired: a plain P1 Poisson
    computed physical shape Hessians it has no way to use. That is not free -- the push-forward is a
    three-operand ``einsum`` over the batched cell axis, and it measured **467 ms of the 3716 ms**
    spent compiling one ``jno.fem()`` build, 12.6% of the total, on a problem with no second
    derivative anywhere.

    Only a 4th-order weak form (Argyris/Morley plates, biharmonic) reads it, through
    ``fem_utils._field_hess``, which already uses ``.get`` and raises a clear error on ``None``. So
    the value is produced on first read instead of always: identical for the forms that need it,
    absent for the ones that do not.

    ``get`` is overridden as well as ``__missing__`` because ``_field_hess`` reaches the key through
    ``.get`` -- and ``dict.get`` does not consult ``__missing__``, so overriding only the latter would
    have deferred the work and then silently reported "this element has no second derivatives".
    """

    __slots__ = ("_hess_fn",)

    def __init__(self, base, hess_fn):
        super().__init__(base)
        self._hess_fn = hess_fn

    def __missing__(self, key):
        if key != "shape_hess" or self._hess_fn is None:
            raise KeyError(key)
        self["shape_hess"] = value = self._hess_fn()
        return value

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default


def _frozen_field_basis_index(node, fields, field_index):
    """Which of this form's fields supplies the basis a frozen field is gathered on.

    Normally the frozen field IS one of this form's unknowns and its ``field_key`` resolves directly.
    It need not be: a frozen field is *known data*, and the natural way to write an auxiliary operator
    -- ``jno.precond.form`` for a Schur approximation, a lagged coefficient -- is a form over ONE
    field that carries another field's solved values as a coefficient. That form never declares the
    foreign field as an unknown, so its key is absent and the lookup used to die on a bare
    ``KeyError: <n>`` naming an index the user never chose.

    A frozen field carries its own ``space``/``order``/``value_shape``, so the basis is resolvable
    without the key: any field here with the SAME space and order has the same nodes, the same
    connectivity and the same shape functions on this mesh, so gathering the foreign values on it is
    exact, not an approximation. That is the same borrowing ``freeze_path`` already does below, with
    "a P1 Lagrange field" generalised to "a field of the matching space".

    A foreign field whose space is NOT present is refused by name: gathering P2 values on P1
    connectivity would silently read the wrong entries (a P2 field has edge nodes a P1 gather never
    indexes), and it is exactly the plausible-but-wrong answer this stack does not return.
    """
    key = getattr(node, "field_key", None)
    if key in field_index:
        return field_index[key]

    want_space = str(getattr(node, "space", "Lagrange")) or "Lagrange"
    want_order = int(getattr(node, "order", 1))
    for i, f in enumerate(fields):
        if int(f["order"]) == want_order and (str(f.get("space", "Lagrange")) or "Lagrange") == want_space:
            return i

    have = ", ".join(sorted({f"{f.get('space', 'Lagrange') or 'Lagrange'} order {int(f['order'])}" for f in fields}))
    raise NotImplementedError(
        f"jno.fem: this form carries a frozen field ({node.name}) on a {want_space} order-{want_order} "
        f"space, but no field in the form uses that space (it has: {have}). A frozen field is gathered "
        "on its own space's connectivity, and gathering it on a different one would read the wrong "
        "nodes -- a P2 field has edge nodes a P1 gather never gets to. This is the usual shape of an "
        "auxiliary operator (jno.precond.form) whose coefficient comes from a different space than its "
        "unknown -- a P2 velocity in a P1 pressure form, say. Project the field onto the form's own "
        "space first and freeze that, or write the auxiliary form over a field of the matching space."
    )


def _unindexed_parameter_use(node, name, parent_indexes=False):
    """True if runtime parameter ``name`` occurs in ``node`` other than as the direct operand of an
    index (``k[i]``), i.e. used whole."""
    from .parametric_helpers import _is_runtime_scalar_parameter, _parameter_name
    from .solver_helper import iter_children

    if _is_runtime_scalar_parameter(node) and _parameter_name(node) == name:
        return not parent_indexes
    indexes = getattr(node, "getitem_key", None) is not None
    return any(_unindexed_parameter_use(c, name, indexes) for c in iter_children(node) or ())


def _declared_parameter_size(expr):
    """Number of components a runtime parameter was declared with, or ``None`` if unreadable.

    ``None`` means "cannot tell", and every caller must then leave behaviour unchanged -- guessing
    would turn a working form into a false refusal. Read from the parameter module's own leaves, which
    is where ``jno.np.parameter(shape)`` records what the user asked for.
    """
    model = getattr(expr, "model", None)
    module = getattr(model, "module", None)
    if module is None:
        return None
    try:
        import jax as _jax

        leaves = [lf for lf in _jax.tree_util.tree_leaves(module) if hasattr(lf, "shape")]
    except Exception:
        return None
    if len(leaves) != 1:
        return None  # not the single-array parameter this guard is about
    try:
        return int(np.prod(leaves[0].shape))
    except Exception:
        return None


TOPOLOGY_ARG = "__topology__"
"""``args`` key carrying a runtime CONNECTIVITY bundle -- see ``assemble_fem_native(dynamic_topology=)``."""


_NO_POINTS = "__jno_no_point_loads__"  # an `args` flag: assemble without the point loads (static placeholders)


def _with_interface_facets(domain, conn, cells_p1, cell_key, regions):
    """``(conn, interior)``: the boundary facet connectivity with the facets of every INTERIOR interface tag in
    ``regions`` appended, and a boolean over the result marking the appended ones.

    An interface facet has two cells; its parent (whose basis evaluates the traces, and out of which its normal
    points) is the cell on the side of the tag's FIRST region: for ``"A|B"`` the facet belongs to A and its
    normal points from A into B. A tag without that form takes the first cell found. Continuous fields have the
    same trace from either side, so only normals and one-sided derivatives depend on the choice."""
    from ...domain.mesh_utils import mesh_cell_region_membership
    from .fem_facets import FacetConnectivity, _boundary_faces

    n_b = int(conn.n_bfaces)
    if not hasattr(domain, "tag_facets") or not regions:
        return conn, np.zeros(n_b, dtype=bool)
    boundary_keys = {frozenset(int(x) for x in f) for f in np.asarray(conn.face_nodes)}
    wanted = []
    for region in regions:
        if region == "boundary":
            continue
        named = domain.tag_facets(region)
        if named is None:
            continue
        inner = [f for f in np.asarray(named) if frozenset(int(x) for x in f) not in boundary_keys]
        if inner:
            wanted.append((str(region), np.asarray(inner, dtype=np.int64)))
    if not wanted:
        return conn, np.zeros(n_b, dtype=bool)

    local_faces, n_face_nodes = _face_table(cell_key)
    flat, _sel, n_local = _boundary_faces(np.asarray(cells_p1), local_faces, n_face_nodes)
    # one id per distinct node set, shared by the cell faces and the wanted facets (one unique over both,
    # so the two sides are keyed identically)
    all_facets = np.concatenate([f for _r, f in wanted])
    _, ids = np.unique(np.concatenate([np.sort(flat, axis=1), np.sort(all_facets, axis=1)]), axis=0, return_inverse=True)
    ids = np.asarray(ids).reshape(-1)
    cell_ids, facet_ids = ids[: len(flat)], ids[len(flat) :]
    order = np.argsort(cell_ids, kind="stable")
    sorted_ids = cell_ids[order]
    regions_cells = mesh_cell_region_membership(domain.mesh, int(domain.dimension))

    def side_cells(name):
        import re

        for cand in (name, re.sub(r"\.\d+$", "", name)):
            if cand in regions_cells:
                return np.asarray(regions_cells[cand], dtype=bool)
        return None

    parent, local, nodes, seen = [], [], [], set(boundary_keys)
    at = 0
    for region, facets in wanted:
        first = side_cells(region.split("|", 1)[0]) if "|" in region else None
        for f, fid in zip(facets, facet_ids[at : at + len(facets)]):
            k = frozenset(int(x) for x in f)
            if k in seen:
                continue
            lo, hi = np.searchsorted(sorted_ids, fid, "left"), np.searchsorted(sorted_ids, fid, "right")
            rows = order[lo:hi]
            if rows.size == 0:
                continue
            row = rows[0]
            if first is not None:
                own = [r for r in rows if first[r // n_local]]
                row = own[0] if own else rows[0]
            seen.add(k)
            parent.append(row // n_local)
            local.append(row % n_local)
            nodes.append(flat[row])
        at += len(facets)
    if not parent:
        return conn, np.zeros(n_b, dtype=bool)
    merged = FacetConnectivity(
        parent_cell=np.concatenate([np.asarray(conn.parent_cell), np.asarray(parent, dtype=np.int64)]),
        local_face=np.concatenate([np.asarray(conn.local_face), np.asarray(local, dtype=np.int64)]),
        face_nodes=np.concatenate(
            [np.asarray(conn.face_nodes).reshape(-1, n_face_nodes), np.asarray(nodes, dtype=np.int64)]
        ),
        n_bfaces=n_b + len(parent),
    )
    interior = np.zeros(merged.n_bfaces, dtype=bool)
    interior[n_b:] = True
    return merged, interior


def _fast_diag_agrees(fast, exact, cells, local, *, rtol=1e-9):
    """Whether the sum-factorised element diagonal ``fast(c, la)`` equals the exact one ``exact(c, la)`` on the
    first, a middle and the last cell (``cells``: their indices, on the host).

    Compared at a probe state (cell values drawn in [0.25, 1), the same on every call) and, when ``local`` is
    concrete, at the cells' own values too. The probe is what lets a Newton step decide inside its trace, where the
    state is a tracer, and it is also the stronger test of a nonlinear term: at a zero state a term's linearisation
    can vanish together with the part the fast route would misread. A state where the exact diagonal is not finite
    (a logarithm of the probe) is skipped; at least one must be compared. Any failure answers no, and the exact pass
    runs."""
    n = int(np.shape(cells)[0])
    if n == 0 or isinstance(cells, jax.core.Tracer):
        return False
    traced = any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(local))
    shape, dtype = tuple(np.shape(local))[1:], jnp.asarray(local).dtype if not traced else local.dtype
    probe = np.random.default_rng(20261127).uniform(0.25, 1.0, size=shape)
    compared = 0
    try:
        with jax.ensure_compile_time_eval():
            for i in sorted({0, n // 2, n - 1}):
                c = int(np.asarray(cells)[i])
                states = [jnp.asarray(probe, dtype)] + ([] if traced else [local[i]])
                for la in states:
                    f = fast(c, la)
                    if f is None:
                        return False
                    e = np.asarray(exact(c, la))
                    f = np.asarray(f)
                    if not np.all(np.isfinite(e)):
                        continue
                    # the two orders of summation agree to round-off of the working precision, not to 1e-9 in float32
                    tol = max(rtol, 1e3 * float(np.finfo(e.dtype).eps)) if np.issubdtype(e.dtype, np.floating) else rtol
                    scale = tol * max(float(np.abs(e).max()), 1e-300)
                    if f.shape != e.shape or not np.allclose(f, e, rtol=tol, atol=scale):
                        return False
                    compared += 1
    except Exception:  # noqa: BLE001 -- any term the fast route cannot evaluate keeps the exact pass
        return False
    return compared > 0


def _prime_diag_verdicts(jacobian, zeros):
    """Decide, on concrete values, which volume terms ``jacobian(..., diag=True)`` reads by sum factorisation.

    A Newton-Krylov solve asks for the diagonal inside its compiled loop, where the cells' data are tracers and the
    check against the exact pass cannot run: its first call there kept the exact pass, measured 1.9 s a diagonal
    at Q8 and 530k DOFs (the whole solve) against a JVP of 3.3 ms. Called once at build, the check only (no pass
    over the cells), so every later call, traced or not, takes the verdict kept per term."""
    try:
        with jax.ensure_compile_time_eval():
            jacobian(jnp.asarray(zeros), 0.0, None, diag=True, _verdicts_only=True)
    except Exception:  # noqa: BLE001 -- a term the check cannot evaluate here keeps deciding at each call
        pass


def _unstored_operator(lin, mask, pin, diag_fn, n):
    """``v -> mask * lin(mask * v) + pin * v`` as a :class:`LinearOperator` that stores no matrix.

    ``lin`` is a linearised residual (a ``Partial`` whose leaves are its kept coefficients). Multiplies only around
    it, so the operator transposes like any other. The coefficients ride as ARGUMENTS of the compiled apply (not
    constants baked into it) and move to the solving device once. ``diag_fn`` is called on the first ``A.diag()``.
    """
    from .placement import to_solve_device
    from .solver_api import LinearOperator

    @jax.jit
    def _apply(lin_, mask_, pin_, v):
        return mask_ * lin_(mask_ * v) + pin_ * v

    @jax.jit
    def _apply_t(lin_, mask_, pin_, v):
        (out,) = jax.linear_transpose(lin_, v)(mask_ * v)
        return mask_ * out + pin_ * v

    state: list = []
    diag: list = []

    def _state():
        if not state:  # cached, so moved on concrete values even when first applied inside a trace
            with jax.ensure_compile_time_eval():
                state.append(to_solve_device((lin, mask, pin)))
        return state[0]

    def mv(v):
        return _apply(*_state(), jnp.asarray(v))

    def t_mv(v):
        return _apply_t(*_state(), jnp.asarray(v))

    def _diag():
        if not diag:  # cached, so computed on concrete values even when first asked for inside a trace
            with jax.ensure_compile_time_eval():
                diag.append(jnp.asarray(diag_fn()).reshape(-1))
        return diag[0]

    # No ``dense_fn``: a direct solver or a matrix-based preconditioner then raises instead of quietly building
    # the dense matrix this operator exists to avoid. ``fem.A`` (dense by contract) builds it when asked.
    A = LinearOperator.from_matvec(mv, t_mv=t_mv, diag_fn=_diag, shape=(n, n))
    A.matrix_free = True
    A.dtype = mask.dtype  # read where a stored matrix's would be (row detection, step diagonals)
    A.coefficient_bytes = int(sum(getattr(leaf, "nbytes", 0) for leaf in jax.tree_util.tree_leaves(lin)))
    A._linearised = lin  # the kept coefficients themselves, for inspection
    return A


def _matrix_free_system(residual, jacobian, zeros, dirichlet_pairs):
    """``(A, b)`` of a linear form whose operator is applied, never stored (``jno.fem(matrix_free=True)``).

    The residual is linearised ONCE (``jax.linearize``): its pass over the cells is partially evaluated, so the
    geometry, the quadrature weights and the coefficients are computed here and kept, and ``A v`` is what is
    left -- gather, the gradient contractions (sum-factorised on a Q_k quadrilateral / hexahedron), a scaling
    per quadrature point, the transposed contractions, scatter-add. Differentiating at every apply instead
    (``jax.jvp``) recomputes the whole primal pass beside the tangent: measured 6x the apply on Q5 hexahedra.
    The memory is the kept coefficients, tens of numbers per quadrature point, where the assembled operator
    holds ``O(k^d)`` entries per DOF (measured, Q5 hexahedra: 322).

    Essential conditions are eliminated as :func:`fem_1d._apply_dirichlet_symmetric` does on a stored matrix:
    known columns moved to the load, constrained rows and columns zeroed, the pinned row kept at the local
    diagonal scale. The diagonal (for Jacobi) comes from the assembler's own matrix-free ``diag=True`` pass; with
    no essential condition it is computed only when something asks for it (an explicit march never does).
    ``residual`` is ``u -> R(u)``.
    """
    n = int(zeros.shape[0])

    def free(u):
        return jnp.asarray(residual(u)).reshape(-1)

    r0, lin = jax.linearize(free, zeros)  # lin: a Partial whose leaves are the kept coefficients
    b = -r0
    mask = jnp.ones(n, b.dtype)
    pin = jnp.zeros(n, b.dtype)

    def raw_diag():
        return jnp.asarray(jacobian(zeros, 0.0, None, diag=True)).reshape(-1)

    diag_fn = raw_diag
    if dirichlet_pairs:
        diag = raw_diag()
        dofs = jnp.asarray([p[0] for p in dirichlet_pairs], dtype=jnp.int32)
        vals = jnp.asarray([p[1] for p in dirichlet_pairs], dtype=b.dtype)
        d0 = jnp.abs(diag[dofs])
        s = jnp.where(d0 > 0.0, d0, jnp.mean(jnp.abs(diag))).astype(b.dtype)
        mask = mask.at[dofs].set(0.0)
        pin = pin.at[dofs].set(s)  # the pinned rows' diagonal, zero elsewhere
        b = (b - lin(jnp.zeros(n, b.dtype).at[dofs].set(vals))).at[dofs].set(vals * s)
        diag = diag.at[dofs].set(s)
        diag_fn = lambda: diag  # noqa: E731
    A = _unstored_operator(lin, mask, pin, diag_fn, n)
    if getattr(jacobian, "sem_statics", None) is not None:
        # the spectral-element preconditioners' data (sem_precond.py), at the one state a linear form has
        _sem: list = []

        def sem():
            if not _sem:
                from .sem_precond import sem_data

                with jax.ensure_compile_time_eval():
                    _sem.append(sem_data(jacobian, zeros, mask, pin))
            return _sem[0]

        A.sem_fn = sem
        A.sem_statics = jacobian.sem_statics
    return A, b


def diagonal_entries(apply, n, dtype):
    """The diagonal of the linear map ``apply`` when the map IS diagonal, else ``None``.

    ``apply(1)`` is the diagonal of a diagonal map, one application. Whether the map is diagonal is decided on its
    values, by applying it to a random vector ``r``: ``A r = (A 1) * r`` holds for a diagonal ``A`` and, for any
    other, fails on all but a measure-zero set of ``r``. Two applications in all, where reading a diagonal off an
    unstored operator otherwise costs a pass per local DOF. The GLL rule at a Q_k field's own GLL nodes gives
    such a mass (``jno.fem(quadrature="gll")``)."""
    with jax.ensure_compile_time_eval():
        d = jnp.asarray(apply(jnp.ones(n, dtype))).reshape(-1)
        r = jnp.asarray(np.random.default_rng(0).standard_normal(n), dtype)
        Ar = jnp.asarray(apply(r)).reshape(-1)
        gap = float(jnp.linalg.norm(Ar - d * r))
        scale = float(jnp.linalg.norm(Ar))
    return d if gap <= 1e2 * float(jnp.finfo(dtype).eps) * max(scale, 1e-300) else None


def diagonal_bcoo(d):
    """``diag(d)`` as a BCOO of ``n`` entries."""
    import jax.experimental.sparse as jsparse

    n = int(d.shape[0])
    rows = jnp.arange(n, dtype=jnp.int32)
    return jsparse.BCOO((d, jnp.stack([rows, rows], axis=1)), shape=(n, n))


def _matrix_free_mass(mass_residual, mass_jacobian, zeros, zero_dofs=None):
    """The mass of a matrix-free march, ``M`` with the rows and columns of ``zero_dofs`` zeroed (constrained
    DOFs carry no time derivative).

    Stored as its diagonal when it is diagonal (:func:`diagonal_entries`; the GLL rule at a Q_k field's own GLL
    nodes), so every time scheme reads it as it reads an assembled diagonal mass: explicit Runge-Kutta divides by
    it entry by entry, and an implicit step adds it to the stiffness's diagonal for Jacobi. Otherwise it is an
    unstored operator like the stiffness, its diagonal from the assembler's ``diag=True`` pass. ``mass_residual``
    is ``u -> M u``.
    """
    n = int(zeros.shape[0])

    def free(u):
        return jnp.asarray(mass_residual(u)).reshape(-1)

    _r0, lin = jax.linearize(free, zeros)
    dtype = zeros.dtype
    mask = jnp.ones(n, dtype)
    if zero_dofs is not None and int(jnp.size(zero_dofs)):
        mask = mask.at[jnp.asarray(zero_dofs)].set(0.0)
    d = diagonal_entries(lin, n, dtype)
    if d is not None:
        return diagonal_bcoo(d * mask)
    return _unstored_operator(
        lin,
        mask,
        jnp.zeros(n, dtype),
        lambda: mask * jnp.asarray(mass_jacobian(zeros, 0.0, None, diag=True)).reshape(-1),
        n,
    )


def _held_still(domain, region) -> bool:
    """Whether a moving-mesh march holds every vertex of ``region`` still: all of them named by a zero-velocity
    geometry term and none by a moving one (``_mesh_motion_still``, set by ``run_mesh_motion`` for its build)."""
    still = domain.__dict__.get("_mesh_motion_still")
    if not still or not still[0]:
        return False
    from ...trace import Variable

    pts = np.asarray(domain.mesh.points)

    def ids(tags):
        return set().union(
            *(set(np.asarray(Variable._region_vertex_ids(domain, t, pts), dtype=int).tolist()) for t in tags)
        )

    mine = ids([region])
    return bool(mine) and mine <= ids(still[0]) and not (mine & ids(still[1]))


def assemble_fem_native(
    domain,
    volume_terms: List[Any],
    boundary_terms: Dict[str, List[Any]],
    dirichlet_raw: List[Tuple],
    ic_residuals: List[Any],
    *,
    vec: int,
    quad_degree: int,
    evolution: Optional[Dict[Any, Any]] = None,
    bounded: bool = False,
    tv_dirichlet_external: bool = False,
    dirichlet_pairs_only: bool = False,
    dynamic_topology: bool = False,
) -> Tuple[Any, str]:
    """Assemble a Lagrange FEM system into ``(op, mode, offs)`` for :class:`FEM`.

    ``mode`` is ``"linear"``, ``"nonlinear"``, or ``"transient"``; ``op`` matches the
    return-type contract of :func:`fem_1d.assemble_fem_1d` and
    :func:`fem_nonnodal.assemble_fem_nonnodal`.

    Scope: scalar/vector Lagrange P1/P2 fields on 2D triangle and 3D tetrahedral meshes
    (single- and multi-field), with Dirichlet and Neumann/Robin boundary conditions (2D edge /
    3D tet-face surface quadrature).
    """
    from ...trace import FemResidualOperator

    dim = int(domain.dimension)
    if dim not in (2, 3):
        raise NotImplementedError(f"assemble_fem_native: only dim=2 and dim=3 are supported; got dim={dim}.")
    # The facet machinery's name for this cell. Derived from the MESH, not the dimension: a 2-D mesh
    # is triangles or quads, a 3-D one tets or hexes, and naming the simplex regardless was what fed
    # a triangle's 3-entry facet table to a quadrilateral's 4 local faces.
    _cell_type = mesh_cell_type(domain, dim)
    cell_key = {"triangle": "triangle", "tetra": "tetrahedron"}.get(_cell_type, _cell_type)

    ctx = dict(getattr(domain, "context", {}) or {})
    ctx.pop("cell_size", None)  # `dom.cell_size` placeholder; the real per-cell h is packed per volume element below
    ctx.pop("cell_metric", None)  # likewise `dom.cell_metric`: the real per-cell G = J^-T J^-1 is packed below
    # Same for every `u.gap` / `u.slide` placeholder: dropping it means a contact symbol that assembly
    # has not packed raises as an unresolved symbol instead of silently evaluating to the zero
    # placeholder -- which would read as "everywhere exactly in contact, and not sliding" and be believed.
    # Record which SLIDE symbols the user actually declared, before dropping the placeholders. The
    # packer writes the tangential entry only for these: an extra `domain_context` entry on every contact
    # form is not inert (the same lesson as `quad_weights` -- it perturbs the assembled numerics), so a
    # form that only asks for the gap must pack exactly what it packed before.
    _declared_slides = {str(k) for k in ctx if str(k).startswith("slide_")}
    for _k in [k for k in ctx if str(k).startswith(("gap_", "slide_"))]:
        ctx.pop(_k, None)

    # -------------------------------------------------------------------------
    # Field layout inference
    # -------------------------------------------------------------------------

    fields: List[Dict] = []
    field_index: Dict[Any, int] = {}
    for bare in volume_terms:
        for _, sub in _split_additive_terms(domain, bare):
            lowered = _lower_statefield_to_trial(sub, {})
            fs, _ = _infer_fields(lowered)
            for f in fs:
                if f["field_key"] not in field_index:
                    field_index[f["field_key"]] = len(fields)
                    fields.append(f)

    # A CONSTANT unknown (``domain.unknown(..., constant=True)``) may appear only on a boundary -- an inlet
    # pressure that multiplies a traction and carries a flow-rate equation there -- so its field is
    # collected from the boundary terms too. (A mesh field still has to appear in a volume term.)
    for _exprs in boundary_terms.values():
        for bare in _exprs:
            for _, sub in _split_additive_terms(domain, bare):
                fs, _ = _infer_fields(_lower_statefield_to_trial(sub, {}))
                for f in fs:
                    if f.get("constant") and f["field_key"] not in field_index:
                        field_index[f["field_key"]] = len(fields)
                        fields.append(f)
    # ...and a constant that appears only in a tie `u(region) - U` or a pin `U - g` (handed over by jno.fem,
    # consumed here so an auxiliary assembly on the same domain never sees it).
    for _U in domain.__dict__.pop("_fem_tied_constants", None) or ():
        for f in _infer_fields(_U)[0]:
            if f["field_key"] not in field_index:
                field_index[f["field_key"]] = len(fields)
                fields.append(f)
    # Constants go LAST: their block is the border of the system, and field 0 must be a mesh field (it
    # supplies `fem.points` and, on a curved or tensor-product cell, the geometry).
    if any(f.get("constant") for f in fields):
        fields = [f for f in fields if not f.get("constant")] + [f for f in fields if f.get("constant")]
        field_index = {f["field_key"]: i for i, f in enumerate(fields)}
        if fields[0].get("constant"):
            raise ValueError(
                "jno.fem: every unknown in this form is a constant (constant=True) -- a constant is solved for "
                "together with a field on the mesh, not on its own."
            )

    if not fields:
        raise ValueError("assemble_fem_native: no trial fields found in volume_terms.")

    for f in fields:
        sp = f.get("space", "Lagrange")
        if sp not in ("Lagrange", "", "cover"):
            raise NotImplementedError(
                f"assemble_fem_native: only Lagrange and cover fields are supported; got space={sp!r}. "
                "Use assemble_fem_nonnodal for RT/N1E/P0 fields."
            )

    # Interpolation-cover enrichment (space="cover"): each node carries its value plus `M` cover
    # coefficients, so the field's DOF nodes are the mesh nodes REPEATED (1+M) times. That keeps the
    # global map `offs + node*vec + comp` and the rectangular `cells_f` intact -- every formula below
    # is unchanged -- at the cost of allocating the slots everywhere (docs/methods/fem/limitations.md).
    # Scope limits are raised here rather than discovered downstream.
    _cover = [str(f.get("space", "") or "").lower() == "cover" for f in fields]
    if any(_cover):
        if dim not in (2, 3):
            raise NotImplementedError(
                f"space='cover': interpolation covers are implemented on 2-D triangles and 3-D "
                f"tetrahedra; this domain is {dim}-D."
            )
        for _i, _is in enumerate(_cover):
            if _is and int(fields[_i]["order"]) != 1:
                raise NotImplementedError(
                    f"space='cover' is built on the P1 hats and takes order=1; got order="
                    f"{fields[_i]['order']}. The cover supplies the extra order, not `order=`."
                )
    _cblk = [cover_block(dim) if c else 1 for c in _cover]
    # Selective enrichment: a boolean over the REAL mesh nodes saying which carry covers, stashed on
    # the domain by `jno.solve.enrich(...)` between adaptive rounds. The slots exist either way (the
    # padded layout is uniform); an unenriched node simply has its cover DOFs pinned to zero, which
    # is the same mechanism a Dirichlet condition uses and costs the solve nothing after elimination.
    # None means "every node", the plain `space="cover"` case.
    _cover_mask = getattr(domain, "_fem_enriched_nodes", None)
    _cover_mask = np.asarray(_cover_mask, dtype=bool).reshape(-1) if (_cover_mask is not None and any(_cover)) else None
    # Record WHICH mask this build baked in, so a caller can tell whether an existing FEM already
    # matches the space it wants and skip re-assembling. `jno.solve.enrich` resumes from the mask it
    # finds, so its first round is exactly the case where the answer is yes.
    domain._fem_cover_mask_built = None if _cover_mask is None else _cover_mask.copy()

    # -------------------------------------------------------------------------
    # Per-field mesh data
    # -------------------------------------------------------------------------

    mesh_data = [_get_mesh(domain, dim, 1 if f.get("constant") else f["order"]) for f in fields]
    # A constant field has ONE node, shared by every cell: its connectivity is a column of zeros, so the
    # ordinary scatter sums every cell's contribution into it -- which is what makes its test function's
    # rows integrals over the whole region, and its trial a value seen identically by every element. The
    # node's coordinate is the mesh centroid; it locates nothing (``fem.field_points`` reports it).
    mesh_data = [
        (
            md[0],
            md[1],
            np.mean(np.asarray(md[0]), axis=0, keepdims=True),
            np.zeros((np.asarray(md[1]).shape[0], 1), np.int64),
        )
        if f.get("constant")
        else md
        for f, md in zip(fields, mesh_data)
    ]
    _const_f = [bool(f.get("constant")) for f in fields]

    def _pad_for_cover(md, blk):
        """A cover field's DOF nodes are the mesh nodes repeated ``blk = 1+M`` times.

        Node ``i`` owns synthetic nodes ``i*blk + m``: ``m = 0`` is the ordinary value, ``m >= 1``
        the cover coefficients. The ordering matches :func:`expand_cover`'s node-major tables, which
        is what makes the local ravel and the global ``cdofs`` agree."""
        if blk == 1:
            return md
        p1c, c1c, pf, cf = md
        pf_a, cf_a = np.asarray(pf), np.asarray(cf)
        pf2 = np.repeat(pf_a, blk, axis=0)
        cf2 = (cf_a[:, :, None] * blk + np.arange(blk)[None, None, :]).reshape(cf_a.shape[0], -1)
        return (p1c, c1c, pf2, cf2)

    # The padded arrays are a DOF layout, not a mesh: a cover field's connectivity has (1+M) columns
    # per vertex and its point array repeats coordinates, so anything TOPOLOGICAL (boundary facets)
    # or coordinate-based (region predicates) must run on the unpadded pair and map the answer back.
    # Keeping both is the whole cost of the padded layout; forgetting to is a silently wrong answer,
    # which is exactly what a boundary-facet walk over 9-column "cells" produces.
    mesh_data_real = mesh_data
    mesh_data = [_pad_for_cover(md, _cblk[i]) for i, md in enumerate(mesh_data)]
    pts_f_real = [np.asarray(md[2]) for md in mesh_data_real]  # unpadded: real DOF nodes per field
    cells_f_real = [np.asarray(md[3]) for md in mesh_data_real]  # unpadded: a genuine simplex mesh
    pts_p1 = mesh_data[0][0]  # (n_pts_p1, dim)    — P1 node coordinates (shared)
    cells_p1 = mesh_data[0][1]  # (n_cells, dim+1)  — P1 simplex connectivity (shared)

    pts_f_all = [d[2] for d in mesh_data]  # per-field node coords (P2 or P1)
    cells_f_all = [d[3] for d in mesh_data]  # per-field connectivity
    # CURVED (isoparametric) geometry: the reference->physical map is the order-2 nodal map, so its
    # Jacobian VARIES over the cell and must be formed per quadrature point. `_get_mesh` already
    # refused an order mismatch, so every field here is order 2 and any of them serves as the geometry.
    # A TENSOR-PRODUCT cell is in the same position for a different reason: a bilinear quad or
    # trilinear hex has a Jacobian that varies over the cell even when the cell is "straight-sided",
    # so it takes the same per-quadrature-point branch that curving introduced. (For a rectangle or
    # a box the map happens to be affine, but detecting that is an optimisation, not a correctness
    # condition, and it would have to hold for every cell in the mesh.)
    _tensor_product = _cell_type in TENSOR_PRODUCT_CELLS
    if any(_cover) and _tensor_product:
        raise NotImplementedError(
            "space='cover': simplices only. A quadrilateral/hexahedral cell has a non-constant "
            "Jacobian, and the cover's gradient term assumes the affine map."
        )
    # Whether a FACET of this cell is curved. A quadrilateral's edge is straight (a bilinear map
    # restricted to an edge is linear), so only a hexahedron's bilinear face needs a normal that
    # varies across it.
    # A curved quadrilateral's edge (``shape.quad().curved()``) is a curve too: its normal turns along it.
    _curved_facet = _cell_type in ("hexahedron", "hex") or _curved_quads(domain, _cell_type)
    _curved = {1: "line3", 2: "triangle6"}.get(dim, "tetra10") in domain.mesh.cells_dict
    _nonaffine = _curved or _tensor_product
    _geom_field = 0
    n_nodes_f = [d[2].shape[0] for d in mesh_data]  # number of DOF nodes per field
    vecs = [int(f["vec"]) for f in fields]

    # Global DOF block offsets: [0, n0, n0+n1, ...]
    offs = [0]
    for i in range(len(fields)):
        offs.append(offs[-1] + n_nodes_f[i] * vecs[i])
    total = offs[-1]

    # Per-node cover length scale (host, constant): makes the enrichment columns O(1) instead of
    # O(h) relative to the nodal ones, so an enrichment coefficient reads as a directional
    # derivative rather than one times a mesh size.
    _cover_scale_j = jnp.asarray(nodal_scale(pts_p1, cells_p1)) if any(_cover) else None

    # Tell region-mask machinery which mesh to classify against
    domain._fem_assembly_points = pts_p1
    domain._fem_assembly_cells = cells_p1

    # The DOF coordinates the flat solution lives on (vertices + edge midpoints for P2).
    # ``FEM.points`` reads ``[0]`` so the solution can be interpreted at the right coordinates --
    # the first field's nodes. The full per-field list backs ``FEM.field_points`` for coupled
    # problems (e.g. Taylor-Hood velocity vs pressure nodes).
    domain._fem_native_dof_points = np.asarray(pts_f_all[0])
    domain._fem_native_dof_points_all = [np.asarray(p) for p in pts_f_all]

    # Field-0 assembly cells + element order, for the periodic-tie reduction (``_build_periodic_
    # reduction`` reads the assembly mesh's cells to extract boundary facets); ``_finalize`` reads
    # these. The full per-field lists back the heterogeneous-order coupled periodic reduction
    # (Taylor-Hood: per-field P_i from each field's own cells/order, matched to its ties by field_key).
    domain._fem_native_assembly_cells = np.asarray(cells_f_real[0])
    domain._fem_native_assembly_order = int(fields[0]["order"])
    domain._fem_native_assembly_cells_all = [np.asarray(cf) for cf in cells_f_all]
    domain._fem_native_field_orders = [int(f["order"]) for f in fields]
    domain._fem_native_cell_type = _cell_type
    domain._fem_native_field_keys = [f["field_key"] for f in fields]
    domain._fem_native_field_shapes = [tuple(f["value_shape"]) for f in fields]
    domain._fem_native_field_constant = [bool(f.get("constant")) for f in fields]
    domain._fem_native_field_vecs = [int(f["vec"]) for f in fields]  # stored values per node (symmetric: n(n+1)/2)

    # -------------------------------------------------------------------------
    # Element specs and JAX constants
    # -------------------------------------------------------------------------

    # On a CURVED cell the map is not affine, so `1/detJ` makes the integrand RATIONAL and no rule is
    # exact any more -- the degree stops being a correctness setting and becomes an accuracy one. Two
    # extra degrees by default; an explicit `jno.fem(quad_degree=...)` is used as written. Measured on the disk
    # rate study this changes the answer by <0.01% (7.6721e-06 -> 7.6719e-06 at degree 8), so it is
    # insurance against a form whose coefficients vary more sharply, not a fix for anything observed.
    from .fem_utils import _QUAD_EXPLICIT, quad_floor

    _qd = (quad_degree + 2) if (_nonaffine and not _QUAD_EXPLICIT[0]) else quad_degree
    if any(_cover):
        # A cover basis function is h_i * (x - x_i): degree 2, not 1. The entry-side floor
        # (`_fem.py`, max(quad_degree, 2*order)) sees only `order`, which stays 1 here, so the bump
        # has to happen where the enrichment is known. Without it the mass matrix silently
        # under-integrates and only a convergence study would notice.
        _qd = quad_floor(_qd, 2 * (1 + COVER_DEGREE), "the cover-enriched mass term")
    specs = [_lagrange_simplex(dim, 1 if f.get("constant") else f["order"], _qd, cell_type=_cell_type) for f in fields]
    specs = [_ConstantSpec(s) if c else s for s, c in zip(specs, _const_f)]
    # All specs share the same simplex quadrature rule (basix is deterministic)
    qp_shared = jnp.asarray(specs[0].quad_points)  # (n_quad, dim)
    qw_shared = jnp.asarray(specs[0].quad_weights)  # (n_quad,)

    pts_j = jnp.asarray(pts_p1)
    cells_j = jnp.asarray(cells_p1, dtype=jnp.int32)
    n_cells = int(cells_p1.shape[0])

    ref_vals_all = [jnp.asarray(s.ref_values) for s in specs]  # list of (n_quad, n_dof_i, 1)
    ref_grads_all = [jnp.asarray(s.ref_grads) for s in specs]  # list of (n_quad, n_dof_i, 1, dim)
    # Sum factorisation (fem_lagrange.TensorFactors): a Q_k field on a quadrilateral / hexahedron is evaluated
    # at the quadrature points by 1-D contractions along each axis instead of the dense (n_quad, n_dof) tables
    # -- O(k^(d+1)) per cell, not O(k^(2d)). ``None`` where it does not apply; the tables then serve as before.
    from .fem_lagrange import SUMFACT_MIN_DEGREE, TensorFactors, tensor_factors

    _sumfact = [
        tensor_factors(_cell_type, f["order"], s.quad_points, s.ref_values, s.ref_grads)
        if _tensor_product and not c and cb <= 1 and int(f["order"]) >= SUMFACT_MIN_DEGREE
        else None
        for f, s, c, cb in zip(fields, specs, _const_f, _cblk)
    ]
    # reference Hessians (for 4th-order / biharmonic weak forms); None if a spec doesn't tabulate them
    ref_hess_all = [None if s.ref_hess is None else jnp.asarray(s.ref_hess) for s in specs]
    cells_f_j = [jnp.asarray(cf, dtype=jnp.int32) for cf in cells_f_all]  # list of (n_cells, n_local_i)

    # Point loads handed over by `jno.fem` (`c * v(px, py, pz)`), read once and cleared.
    _point_terms = list(getattr(domain, "_fem_point_terms", None) or [])
    domain._fem_point_terms = None
    _point_shape = None
    if _point_terms:
        if len(fields) != 1 or vecs[0] != 1:
            raise NotImplementedError(
                "jno.fem: point loads are implemented for ONE scalar field so far; this form has "
                f"{len(fields)} field(s) of widths {list(vecs)}."
            )
        from .fem_points import PointShape

        _point_shape = PointShape(_cell_type, pts_p1, cells_p1, cells_f_all[0], dim)

    def _point_space():
        """``(PointShape, cell DOFs)`` for reading the solution at points (one scalar order-1 field)."""
        if len(fields) != 1 or vecs[0] != 1:
            raise NotImplementedError(
                f"jno.fem: a point value `u(px, py, pz)` is implemented for ONE scalar field so far; this form has "
                f"{len(fields)} field(s) of widths {list(vecs)}."
            )
        from .fem_points import PointShape

        return (_point_shape or PointShape(_cell_type, pts_p1, cells_p1, cells_f_all[0], dim)), cdofs[0]

    # Per-field cell DOF index arrays: (n_cells, n_local_i * vec_i)
    cdofs = [
        jnp.asarray(
            (
                offs[i]
                + np.asarray(cf, dtype=np.int32)[:, :, None] * vecs[i]
                + np.arange(vecs[i], dtype=np.int32)[None, None, :]
            ).reshape(n_cells, -1)
        )
        for i, cf in enumerate(cells_f_all)
    ]
    _all_cells_np = np.arange(n_cells, dtype=np.int32)

    # ---- dynamic topology -----------------------------------------------------------------------
    # Connectivity is baked into the traced program by default. A march that RECONNECTS (PFEM alpha
    # reconnection, ``fem_adapt.remesh(alpha=)``) therefore rebuilds and RE-COMPILES whenever a Delaunay
    # edge flips -- measured at 31 s per flip, exactly one XLA compilation each, for a flip that changes
    # 2-6 cells out of 568 and leaves every array SHAPE identical. Nothing requires that: ``segment_sum``
    # and ``.at[].add`` take TRACED index arrays and recompile only on a shape change. The arrays simply
    # arrive as constants instead of arguments.
    #
    # ``dynamic_topology=True`` routes them through the same runtime channel the moved vertices already
    # use (``_apply_coord_params``): the caller delivers a bundle in ``args[TOPOLOGY_ARG]`` and each
    # evaluation resolves it there. Shapes still fix the program, so a reconnection that changes the CELL
    # COUNT (two bodies merging) still rebuilds -- only same-shape flips become free.
    # Requested on the DOMAIN as well as by keyword: the reconnecting march driver reaches this through
    # several `_fem.py` entry points (single-field, multifield steady, multifield transient), and threading
    # a keyword through all of them buys nothing over one attribute the driver already owns.
    dynamic_topology = bool(dynamic_topology or getattr(domain, "_fem_want_dynamic_topology", False))
    _auto_dyn = getattr(domain, "_fem_auto_dynamic_topology", False)
    if dynamic_topology and _auto_dyn and (_nonaffine or any(int(f["order"]) != 1 for f in fields)):
        # Inferred from a geometry term, not asked for. This form cannot take the runtime-connectivity
        # path -- a curved mesh, or a higher-order field whose edge nodes a reconnection would re-decide
        # -- so fall back to the baked one rather than raising at a caller who never requested it. The
        # higher-order case was missing: every P2/P3 moving-mesh march raised "P1 fields only" once the
        # inference became the default (test_fem_geometry_terms, 6 failures).
        dynamic_topology = False
    if dynamic_topology and _nonaffine:
        raise NotImplementedError(
            "assemble_fem_native(dynamic_topology=True): only affine simplices are supported -- a curved "
            "or tensor-product cell gathers its geometry through `cells_f_j[_geom_field]` per quadrature "
            "point, which this path does not thread yet. Use a straight-sided simplex mesh, or leave "
            "`dynamic_topology=False` and pay the rebuild."
        )

    # -------------------------------------------------------------------------
    # Per-region masks (collected from all volume terms)
    # -------------------------------------------------------------------------

    def _collect_masks(terms):
        return tuple(
            sorted(
                {
                    r
                    for bare in terms
                    for _, sub in _split_additive_terms(domain, bare)
                    for r in _collect_region_mask_names(_lower_statefield_to_trial(sub, {}))
                }
            )
        )

    region_mask_names: Tuple[str, ...] = _collect_masks(volume_terms)
    # Does any volume term read `jno.np.cellwise`? The per-cell quadrature weights are threaded into
    # the element kernel only when something consumes them: adding an extra traced array to every
    # kernel's `loc` is not inert (it perturbed a plain load-path march into a NaN), so a form that
    # never projects must assemble exactly as it did before.
    from ...trace import contains_cellwise as _contains_cellwise

    _uses_cellwise = any(_contains_cellwise(_b) for _b in volume_terms)
    region_mask_arrays = [
        jnp.asarray(_cell_region_mask(domain, r), dtype=qw_shared.dtype).reshape(-1) for r in region_mask_names
    ]
    _region_mask_index = {r: i for i, r in enumerate(region_mask_names)}  # O(1) lookup vs list().index() per cell
    _extra_region_masks: Dict[str, Any] = {}

    def _region_mask_array(r):
        """The per-cell mask of region ``r``: the assembly's own, or -- for a test-free integrand
        (``fem.eval``) reading a region no weak term restricts to -- built once on first use."""
        i = _region_mask_index.get(r)
        if i is not None:
            return region_mask_arrays[i]
        if r not in _extra_region_masks:
            _extra_region_masks[r] = jnp.asarray(_cell_region_mask(domain, r), dtype=qw_shared.dtype).reshape(-1)
        return _extra_region_masks[r]

    # Temporal variable tags (e.g. "__time__") used inside the weak form's coefficients -- a
    # time-dependent source s(x,t) or operator. The residual/Jacobian builders thread the runtime time
    # `t` into the kernel's volume_vars at the matching slots so `_eval_integrand` resolves them;
    # the packing order is [temporal..., runtime_param..., region_mask...] (see _make_internal_vars).
    _temporal_tag_set: set = set()
    for bare in volume_terms:
        _gather_temporal_tags(bare, _temporal_tag_set)
    for _exprs in boundary_terms.values():
        for bare in _exprs:
            _gather_temporal_tags(bare, _temporal_tag_set)
    temporal_tags: Tuple[str, ...] = tuple(sorted(_temporal_tag_set))
    # Does the OPERATOR read time, or only a source? A term reads time into the operator when it carries
    # both the trial and a time Variable (conservative: ``k(t) grad u . grad v + f(t) v`` written as one term
    # counts). A scheme that needs an autonomous operator (`jno.solve.exponential`) reads this flag.
    from ..._fem import _contains as _contains_node
    from ...trace import Hessian as _Hess
    from ...trace import Jacobian as _Jac
    from ...trace import TestFunction as _TestFn
    from ...trace import TrialFunction as _TrialFn
    from ...trace import Variable as _Var
    from .solver_helper import iter_placeholder_children as _children

    def _reads_time_as_value(node) -> bool:
        """A time Variable read as a VALUE: not the variable of a derivative (``u.t``), not a symbol's own
        binding (``u.bind(t=t)``)."""
        seen, stack = set(), [node]
        while stack:
            nd = stack.pop()
            if id(nd) in seen:
                continue
            seen.add(id(nd))
            if isinstance(nd, _Var) and getattr(nd, "axis", None) == "temporal":
                return True
            if isinstance(nd, (_TrialFn, _TestFn)):
                continue
            if isinstance(nd, (_Jac, _Hess)):
                stack.append(nd.target)
                continue
            stack.extend(_children(nd))
        return False

    def _summands(node):
        """The ``+``/``-`` summands of a term: ``u_t v + k grad u . grad v - f(t) v`` is three, so a source that
        reads time does not mark the operator beside it as reading time."""
        if getattr(node, "op", None) in ("+", "-") and hasattr(node, "left") and hasattr(node, "right"):
            return _summands(node.left) + _summands(node.right)
        return [node]

    _all_terms_t = list(volume_terms) + [b for _exprs in boundary_terms.values() for b in _exprs]
    _operator_reads_time = any(
        _contains_node(sm, _TrialFn) and _reads_time_as_value(sm) for b in _all_terms_t for sm in _summands(b)
    )
    _form_reads_time = any(_reads_time_as_value(b) for b in _all_terms_t)

    # Runtime parameters (trainable ``jno.np.parameter(...)`` coefficients, e.g. an unknown diffusivity
    # in an inverse problem). Their values arrive at solve time in an ``args`` dict; the builders pack
    # them into volume_vars right AFTER the temporal slots so ``_eval_integrand`` resolves each
    # parameter node (layout [temporal..., runtime_param..., region_mask...]). A SCALAR parameter is
    # broadcast; a nodal FIELD parameter k(x) (``jno.np.parameter(phi)``) has its per-cell nodal values
    # gathered and interpolated to the quad points via the field's shape functions.
    from .parametric_helpers import _is_fem_field_parameter

    _rt_param_exprs: Dict[str, Any] = {}
    for bare in volume_terms:
        _collect_runtime_parameter_exprs(bare, _rt_param_exprs)
    for _exprs in boundary_terms.values():
        for bare in _exprs:
            _collect_runtime_parameter_exprs(bare, _rt_param_exprs)
    # The state readout reads the same packed slots, so a parameter that only an `.evolves` update uses
    # (e.g. the initial notch length of a history field) is registered like one in a weak-form term.
    for _su in (evolution or {}).values():
        _collect_runtime_parameter_exprs(_su.formula, _rt_param_exprs)
    # Point loads handed over by `jno.fem` (`c * v(px, py, pz)`): their coefficients and coordinates may
    # be runtime parameters too, so they join the parameter set the solve threads through.
    # Their parameters ride `runtime_parameter_exprs` (so the solve receives their values in `args`) but stay
    # OUT of `runtime_parameter_tags`: they are read by the point assembly, not packed per element -- a
    # (n_points,) array there would be refused as a field on no FE space. Same split as the coordinate
    # parameters below.
    from ...trace import Placeholder as _Ph

    _pt_param_exprs: Dict[str, Any] = {}
    for _pc, _pe in _point_terms:
        for _node in (_pc, *_pe.coords):
            if isinstance(_node, _Ph):
                _collect_runtime_parameter_exprs(_node, _pt_param_exprs)
    runtime_parameter_tags: Tuple[str, ...] = tuple(sorted(_rt_param_exprs))
    _field_param_names: set = {n for n, expr in _rt_param_exprs.items() if _is_fem_field_parameter(expr)}
    # P0 field parameters carry ONE value per element rather than per node, so they gather by cell
    # index and need no interpolation -- the kernel's scalar branch broadcasts them over the quad
    # points. The design variable of density-based topology optimisation is exactly this.

    # A FEM field parameter k(x) carries P1 (mesh-vertex) nodal values -- `jno.np.parameter` accepts P1
    # symbols only -- so it gathers on the P1 connectivity and interpolates on the P1 basis, whatever
    # the fields around it are. Tabulated here against the SAME shared quadrature rule as every other
    # spec so the contraction lines up.
    #
    # This used to use whichever field's terms mentioned the parameter. In a single-field P1 problem
    # that is the same thing, so it went unnoticed; in a coupled problem it is not. A P1 design field
    # inside `alpha(rho) <u, v>` -- test function a P2 velocity -- had its 21 nodal values gathered with
    # P2 node ids running past 21, and JAX CLAMPS an out-of-range gather instead of raising, so the
    # excess silently read the last node. Uniform k(x) hid it completely (every permutation of equal
    # values is the same field); a non-uniform one was 44% wrong against the same coefficient written
    # inline. `fem_nonnodal` already interpolates field parameters on P1 for exactly this reason.
    _p1_shape_vals = None
    if _field_param_names:
        _p1_spec = _lagrange_simplex(dim, 1, _qd, cell_type=_cell_type)
        _p1_shape_vals = jnp.reshape(jnp.asarray(_p1_spec.ref_values), (int(qp_shared.shape[0]), -1))
    from .parametric_helpers import _fem_field_kind

    _cell_field_names: set = {n for n, expr in _rt_param_exprs.items() if _fem_field_kind(expr) == "cell"}
    from .parametric_helpers import refuse_space_field_parameters

    refuse_space_field_parameters(_rt_param_exprs, "nodal Lagrange")

    # A VECTOR parameter (bare, declared with more than one component) reaches the kernel whole and is
    # read component by component, ``k[0] * ui.x * vi.x + k[1] * ui.y * vi.y``: one vector lets one
    # optimiser see every component jointly. Used whole it has no meaning in a scalar form (it would
    # broadcast a vector into every quadrature value; it used to be truncated silently to its first
    # entry), so every occurrence must be indexed. Only a size *known* to exceed one counts: a shape
    # this cannot read stays on the scalar path. Field (nodal) and cell (P0) parameters are
    # many-valued by construction and have their own gather.
    _vector_param_sizes: Dict[str, int] = {}
    for _pname in runtime_parameter_tags:
        if _pname in _field_param_names or _pname in _cell_field_names:
            continue
        _psize = _declared_parameter_size(_rt_param_exprs.get(_pname))
        if _psize is not None and _psize > 1:
            _vector_param_sizes[_pname] = _psize
    for _pname, _psize in _vector_param_sizes.items():
        _all_terms = [*volume_terms, *(e for _exprs in boundary_terms.values() for e in _exprs)]
        if any(_unindexed_parameter_use(t, _pname) for t in _all_terms):
            raise NotImplementedError(
                f"jno.fem: the runtime parameter {_pname!r} was declared with {_psize} components and is "
                "used whole in a scalar form. Index it, k[i] for component i (e.g. "
                "`k[0] * ui.x * vi.x + k[1] * ui.y * vi.y`), or declare it with one component. For one value "
                "per cell or node, declare it on an FE space instead, a FIELD parameter: "
                "`jno.np.parameter(s0)` with `s0 = d.unknown(space='P0').test()` (P1 for nodes)."
            )
    vector_parameter_tags: Tuple[str, ...] = tuple(sorted(_vector_param_sizes))
    # A nodal field parameter on a VECTOR / tensor symbol holds `value_shape` values per vertex, rows by vertex. Its
    # cell slice is gathered by rows, `(n_local, *value_shape)`, and interpolated per component. It was gathered
    # as `flat[node ids]` from the flattened vector -- vertex j read component j % 2 of vertex j // 2 -- and that one
    # scalar went into every component, with no error.
    _field_vshape = {
        n: tuple(np.shape(_rt_param_exprs[n].model.module.value)[1:])
        for n in _field_param_names
        if n not in _cell_field_names
    }

    def _field_param_zero(n):
        if n in _field_vshape:
            return jnp.zeros(np.shape(_rt_param_exprs[n].model.module.value))
        return 0.0

    # Neural coefficients (``jno.nn.wrap(net)`` called inside the weak form, e.g. ``net(x,y)*u.dx*v.dx``).
    # Unlike scalar/nodal parameters they never enter the per-cell ``volume_vars`` -- a weight pytree is
    # cell-independent -- the kernel instead re-evaluates the network at the quad points from the
    # {name: module} table (``neural_local_table``) threaded via ``loc["neural_coefficients"]``. A neural
    # coefficient needs NO per-field resolution (unlike a nodal FIELD parameter, which gathers on one
    # field's mesh): the net is evaluated at the shared physical quad points, and a trial-input
    # ``net(u_i)`` resolves its field through ``_field_data`` (op_id/field_key) inside the kernel -- so a
    # coupled (multi-field) form threads it unchanged. The collect / crux-delivery / kernel-table
    # mechanism lives in ``parametric_helpers`` (shared with the non-nodal assembler).
    from .parametric_helpers import collect_neural_slots, neural_local_table, neural_operator_exprs

    _neural = collect_neural_slots(volume_terms, boundary_terms, runtime_parameter_tags=runtime_parameter_tags)
    neural_param_names, _neural_models = _neural.param_names, _neural.models
    _param_and_neural_exprs = neural_operator_exprs(_rt_param_exprs, _neural)
    _param_and_neural_exprs = {
        **_param_and_neural_exprs,
        **{k: e for k, e in _pt_param_exprs.items() if k not in _param_and_neural_exprs},
    }

    # Trainable mesh-coordinate parameters (geometry design variables) registered by
    # ``Variable.trainable()`` on a spatial coordinate: their value is scattered into the P1 geometry
    # points before the cell Jacobian is formed (``_apply_coord_params`` below), so ``∂(solve)/∂X``
    # flows through the ordinary assembly. They ride ``runtime_parameter_exprs`` (so crux discovers them
    # and their value arrives in ``args``) but stay OUT of ``runtime_parameter_tags`` -- they are not term
    # coefficients (``_runtime_vals`` must not pack them). See plans/differentiable-r-adaptivity.md (Feature 2).
    _coord_specs: List[Tuple[Any, int, str]] = []
    for _cspec in getattr(domain, "_trainable_coords", None) or []:
        _cname = str(_cspec["name"])
        _param_and_neural_exprs = {**_param_and_neural_exprs, _cname: _cspec["expr"]}
        _coord_specs.append((jnp.asarray(_cspec["ids"], dtype=jnp.int32), int(_cspec["axis"]), _cname))

    # Frozen fields (ui.freeze(values)): KNOWN nodal vectors whose value/gradient are delivered at the
    # quad points (e.g. as neural-coefficient inputs). Collected once; their per-cell nodal slice is a
    # compile-time constant gathered below and threaded via loc["frozen_fields"].
    def _collect_frozen_fields(terms):
        from ...trace import FrozenField
        from .solver_helper import iter_children

        found: Dict[Any, Any] = {}
        seen: set = set()
        stack = list(terms)
        while stack:
            n = stack.pop()
            if id(n) in seen:
                continue
            seen.add(id(n))
            if isinstance(n, FrozenField):
                found[n.frozen_id] = n
                continue
            stack.extend(iter_children(n))
        return found

    # ``boundary_terms`` is a DICT keyed by region, so ``list(...)`` yields the region NAMES: a frozen
    # field used ONLY in a boundary term was never collected, and the surface kernel then raised "a path
    # that does not thread frozen fields" on a channel that does in fact thread them (see the gather at
    # `_surf_elem_res`). Flatten the values.
    _bterms = (
        [t for _ts in boundary_terms.values() for t in _ts] if isinstance(boundary_terms, dict) else list(boundary_terms)
    )
    _frozen_nodes = _collect_frozen_fields(list(volume_terms) + _bterms)

    # Per-quadrature-point STEP HISTORY (``v.i(k)``): scan the terms for HistoryRef nodes and record, per
    # base variable, how many past states to buffer (the most-negative offset). The buffer itself lives on
    # the runtime ``args`` (so it UPDATES each load step without re-assembly and rides the driver's scan
    # carry differentiably); here we only fix the layout so the driver can allocate and thread it. Buffer
    # shape per variable: ``(n_cells, n_quad, depth, *value_shape)`` -- per Gauss point, exactly `depth`
    # deep, so it is memory-minimal. Presence of any history forces the args-threading (parametric) path.
    from ...trace import history_variables as _history_variables

    # Evolution updates (``state.evolves(formula)``) advance internal states between load steps. Their
    # formulas are walked here too, so a ``state.i(-1)`` that appears ONLY inside an evolution formula
    # (not in the weak form) still allocates its buffer with the right depth.
    _evolution = dict(evolution or {})  # {history_key: StateUpdate}
    # WHERE each step-history state lives: a state read at ``.i(k)`` inside a BOUNDARY term buffers on that
    # region's face quadrature points (a *surface* state — e.g. a friction slip on the contact face);
    # otherwise it buffers on the cell quadrature points (a *volume* state — e.g. a plastic strain). Each
    # state's evolution formula is walked together with the reads it belongs to. (Boundary terms were
    # previously not scanned at all — ``list(boundary_terms)`` yielded the region keys, not the terms.)
    _bterm_list = [t for terms in boundary_terms.values() for t in terms]
    _surf_read_regions: Dict[Any, str] = {}  # history key -> the boundary region it is read on
    for _R, _rterms in boundary_terms.items():
        for _k in _history_variables(_rterms):
            _surf_read_regions[_k] = _R
    _surf_read_keys = set(_surf_read_regions)  # history keys read on ANY boundary
    _vol_evo = [su.formula for k, su in _evolution.items() if k not in _surf_read_keys]
    _surf_evo = [su.formula for k, su in _evolution.items() if k in _surf_read_keys]
    _vol_history_raw = _history_variables(list(volume_terms) + _vol_evo)  # {key: (base, depth)}
    _surf_history_raw = _history_variables(_bterm_list + _surf_evo)
    _both = set(_vol_history_raw) & set(_surf_history_raw)
    if _both:
        raise ValueError(
            "jno.fem: a step-history state is read at `.i(k)` on BOTH a volume and a boundary term; a "
            "state lives on one quadrature set (cells or faces). Split it into separate states."
        )
    history_specs = {
        key: {
            "name": str(getattr(base, "name", "hist")),
            "depth": int(depth),
            "value_shape": tuple(getattr(base, "value_shape", ())),
            "shape": (n_cells, int(qp_shared.shape[0]), int(depth)) + tuple(getattr(base, "value_shape", ())),
        }
        for key, (base, depth) in _vol_history_raw.items()
    }
    # Surface-state buffer specs are allocated below, once the boundary facet tables (face count +
    # per-face quadrature width) are built; kept here so the role/readout pass sees every state.
    _history_raw = {**_vol_history_raw, **_surf_history_raw}

    # Per-history-key READOUT + role, for the load-step march. Every buffered state advances one of two
    # ways between steps: (1) a *primary unknown* read at ``.i(-1)`` (its base is one of the solved fields
    # — e.g. a BDF2 ``u.i(-1)``) auto-buffers the just-solved ``u``, so its readout is the bare field
    # interpolated to the quad points; (2) an *internal state* (``ep``) advances by its
    # ``state.evolves(formula)`` update. A state read at ``.i(-1)`` that is NEITHER solved NOR has an
    # ``.evolves`` would leave its buffer frozen at zero — a silently wrong (deformation-theory) result —
    # so that is a hard build error (never a silent freeze). ``readout_formulas`` maps each key to the
    # trace expression the march evaluates per quad point to produce that state's next value.
    _solved_field_keys = {f["field_key"] for f in fields}
    _is_march = bool(getattr(domain, "_is_pseudo_time", False))
    history_roles: Dict[Any, str] = {}
    readout_formulas: Dict[Any, Any] = {}
    # Per-key cell mask for a REGION-restricted update (``state.evolves(f, region=...)``). Built once,
    # on the host, in the assembly mesh's own cell order -- the same order the readout vmaps over -- so
    # the mask lines up with the cells it gates. ``None`` means whole-domain, the historical behaviour.
    readout_masks: Dict[Any, Any] = {}
    for key, (base, _depth) in _history_raw.items():
        if key in _evolution:
            history_roles[key] = "internal"
            readout_formulas[key] = _lower_statefield_to_trial(_evolution[key].formula, {})
            _rg = getattr(_evolution[key], "region", None)
            if _rg is not None:
                # `_cell_region_mask` raises a named ValueError for an unknown region, which is the
                # error the caller should see -- do not soften it into a whole-domain fallback.
                readout_masks[key] = np.asarray(_cell_region_mask(domain, _rg)).reshape(-1) > 0
        elif getattr(base, "field_key", None) in _solved_field_keys:
            history_roles[key] = "primary"  # auto-buffered from the solved unknown (the bare field at QPs)
            readout_formulas[key] = _lower_statefield_to_trial(base, {})
        elif _is_march:
            # A ``tau=`` domain signals a load-step MARCH: a buffered internal state with no ``.evolves``
            # would stay frozen at zero every step (a silently wrong, deformation-theory result). Fail
            # loud. (On a plain domain the same read is allowed — a residual you thread history into by
            # hand, e.g. to verify the zero-history reduction — so this only fires when marching.)
            raise ValueError(
                f"jno.fem: internal state {str(getattr(base, 'name', 'state'))!r} is read at `.i(-1)` but "
                "has no `.evolves(...)` update — on a `domain(tau=...)` march its history buffer would stay "
                "frozen at zero (a silently wrong, deformation-theory result). Add "
                "`state.evolves(<formula>)` to the `jno.fem([...])` list describing how it advances; or, if "
                "it is really the primary unknown, solve for it (give it a test function)."
            )
        else:
            history_roles[key] = "frozen"  # plain-domain history read, threaded by hand; not marchable

    # A trainable DIRICHLET VALUE ``u(region) - net(x)`` (an unknown boundary profile). The net is not an
    # integrand coefficient -- it is evaluated at the boundary NODES to form the Dirichlet lift -- so it is
    # collected here from ``dirichlet_raw`` (a bare net node; the front-end already rejected compound values)
    # and joins ``_param_and_neural_exprs`` as its own ``ModelWeights`` slot. The lift is (re-)built from the
    # runtime args in ``_dirichlet_pairs_at`` so ``∂b/∂weights`` flows through the solve.
    from ..._fem import _bare as _bare_node
    from ..._fem import _essential_spec as _essential_spec_node
    from ...trace import ModelCall, ModelWeights
    from .parametric_helpers import _is_neural_coefficient, _neural_coefficient_name

    _dir_net_models: Dict[str, Any] = {}
    for _fk, _rg, _comp, _val, _vnode in dirichlet_raw:
        _vn = _bare_node(_vnode) if _vnode is not None else None
        if _vn is not None and _is_neural_coefficient(_vn):
            _dir_net_models[_neural_coefficient_name(_vn)] = _vn.model
    # A trainable ``jno.np.parameter`` in an ESSENTIAL value -- ``u(top) - g``, or ``u(top) -
    # g*profile(x)``. Exactly the coord-params pattern above: it rides ``runtime_parameter_exprs``
    # (crux discovers it, its value arrives in ``args``) but stays OUT of ``runtime_parameter_tags``
    # -- it is not a term coefficient, and ``_runtime_vals`` must not pack it per cell. The rows are
    # recorded so ``_dirichlet_pairs_at`` re-forms the lift from args (``∂b/∂g`` flows through the
    # symmetric elimination, the same contract the net-valued branch documents) and
    # ``_build_dirichlet_pairs`` skips them instead of freezing the stored value behind ``float(g)``.
    #
    # The one exclusion: an optimizer-less FIELD-sized parameter stays the nodal DATA-field value the
    # branch in ``_build_dirichlet_pairs`` gathers per node (a neighbour's field in a DD solve). A
    # SCALAR optimizer-less parameter is runtime-parametric here -- the old path crashed on it
    # (IndexError gathering a length-1 value by node id) rather than meaning anything.
    _dir_param_exprs: Dict[str, Any] = {}
    _dir_param_rows: set = set()
    # A trainable parameter inside a TIME-varying value (`u(wall) - a*sin(t)`, an inflow amplitude to
    # identify). Not an args-dependent row of the kind above -- its held value changes every step -- so it
    # stays in the time-varying stash, whose held value `_tv_hold(t, args)` is evaluated at the time the
    # step's residual/forcing is called at WITH the runtime args. Its exprs only have to reach
    # `runtime_parameter_exprs` so the solve node hands them over. That is the first-order transient and
    # the τ load-path march (`u(top)[1] - g*tau`: displacement control with a trainable grip amplitude,
    # #103), whose residual is called with (u, args, τ). The second-order (u_tt) block evaluates g(x, t)
    # and its ġ on the augmented system without args, and refuses.
    _tv_param_exprs: Dict[str, Any] = {}
    _first_order_transient = (
        not tv_dirichlet_external
        and not _is_march
        and (
            bool(ic_residuals)
            or any(
                _contains_temporal_derivative(t)
                for t in list(volume_terms) + [t for ts in boundary_terms.values() for t in ts]
            )
        )
    )

    def _reads_position(node):
        from ..._fem import _walk as _w
        from ...trace import Variable as _Var

        return any(isinstance(n, _Var) and getattr(n, "axis", "spatial") == "spatial" for n in _w(node))

    _tv_args_ok = _first_order_transient or (_is_march and not tv_dirichlet_external)
    for _i, (_fk, _rg, _comp, _val, _vnode) in enumerate(dirichlet_raw):
        _vn = _bare_node(_vnode) if _vnode is not None else None
        if _vn is None or _is_neural_coefficient(_vn):
            continue
        if _coord_specs and _reads_position(_vnode):
            # A moving mesh (coordinate parameters) and a value that depends on POSITION, g(x): the
            # boundary nodes move, so g is re-evaluated where they are now, from the runtime args --
            # the parametric-row route below. Held at the reference it would answer for the old shape.
            from ..._fem import _is_temporal_value_node as _is_tv

            if not _is_tv(_vnode):
                _found_c: Dict[str, Any] = {}
                _collect_runtime_parameter_exprs(_vnode, _found_c)
                _dir_param_exprs.update(_found_c)
                _dir_param_rows.add(_i)
                continue
            if not _held_still(domain, _rg):
                raise NotImplementedError(
                    f"jno.fem: the essential value on {_rg!r} depends on both position and time, on a "
                    "moving mesh (coordinate parameters). The time-varying path holds it at the reference "
                    "node positions, so it would not follow the mesh: write it independent of x, or of t, "
                    f"or hold {_rg!r} still with a zero-velocity geometry term."
                )
            # a side the march holds still: the time-varying path reads g(x, t) at its fixed nodes
        if (
            isinstance(_vn, ModelCall)
            and getattr(_vn.model, "_is_parameter", False)
            and getattr(_vn.model, "_opt_fn", None) is None
            and np.asarray(_vn.model.module.value).size > 1
            and not getattr(_vn.model, "_runtime_field", False)
        ):
            continue  # nodal data field -- the per-node gather branch owns it
        # A nodal field marked `_runtime_field` (a partitioned coupling's interface data, which changes between
        # solves) is NOT frozen at build: it becomes a runtime row like a trainable parameter, its values given
        # by name at solve time and gathered at the boundary nodes in `_dirichlet_pairs_at`.
        _found: Dict[str, Any] = {}
        _collect_runtime_parameter_exprs(_vnode, _found)
        if _found:
            from ..._fem import _is_temporal_value_node as _is_tv

            if _is_tv(_vnode):
                if _tv_args_ok:
                    _tv_param_exprs.update(_found)  # held value re-formed per (t, args); see above
                    continue
                # g(x, t) on a u_tt block: that consumer evaluates the value (and its ġ) at the step's t
                # only. The parametric branch would hold it constant in t (silently un-ramping the load);
                # the temporal one would freeze the parameter at its stored value (silently un-training
                # it). Neither is right, so refuse.
                raise NotImplementedError(
                    f"jno.fem: the essential value on {_rg!r} is BOTH runtime-parametric "
                    f"({sorted(_found)}) and time-dependent. That is supported on a first-order transient "
                    "(`u.t`) and on a τ load-path march, not on a second-order (`u.tt`) form. There, train "
                    "the amplitude through a Neumann/body term written as a function of t, or fix one of the two."
                )
            _dir_param_exprs.update(_found)
            _dir_param_rows.add(_i)
    if _dir_param_exprs or _tv_param_exprs:
        _param_and_neural_exprs = {**_param_and_neural_exprs, **_dir_param_exprs, **_tv_param_exprs}

    def _dir_static_args() -> Dict[str, Any]:
        """Stored-value args for every args-dependent Dirichlet slot (net modules + parameter values) --
        what the static placeholders and dof-layout probes evaluate at, in place of runtime args."""
        return {n: m.module for n, m in _dir_net_models.items()} | {
            n: jnp.asarray(nd.model.module.value) for n, nd in _dir_param_exprs.items()
        }

    #: any Dirichlet condition whose held value must be (re-)formed from runtime ``args``.
    _dir_args_dependent = bool(_dir_net_models) or bool(_dir_param_rows)
    # A net-valued INITIAL condition ``u(initial) - net(x)`` (a trainable starting state, recovered from a
    # trajectory): its weights join the runtime slots the same way, and the initial state is (re-)formed
    # from the runtime args in ``_state0_at`` so ``∂traj/∂weights`` flows through the IC.
    # The same holds for a network or a trainable ``jno.np.parameter`` ANYWHERE in the value
    # (``u(initial) - a*sin(pi x)``, ``u(initial) - (1 + net(x))``): a value read only at its stored
    # weights here would be a silently frozen trainable, and crux would not even see it.
    from .parametric_helpers import _collect_neural_coefficient_exprs

    _ic_net_models: Dict[str, Any] = {}
    _ic_param_exprs: Dict[str, Any] = {}
    for _ic in ic_residuals:
        _icv = _essential_spec_node(_bare_node(_ic))[1]
        if _icv is None:
            continue
        for _nn, _nd in _collect_neural_coefficient_exprs(_bare_node(_icv)).items():
            _ic_net_models[_nn] = _nd.model
        # An optimizer-less nodal DATA field (a known initial state) rides the args too: its initializer is
        # lazy (applied when jno.core sets the models up), so read at build it is still zero -- the march
        # started from 0 with nothing to flag it.
        _ic_param_exprs.update(_collect_runtime_parameter_exprs(_icv, {}))
    if _dir_net_models or _ic_net_models or _ic_param_exprs:
        _param_and_neural_exprs = {
            **_param_and_neural_exprs,
            **{n: ModelWeights(m) for n, m in _dir_net_models.items()},
            **{n: ModelWeights(m) for n, m in _ic_net_models.items()},
            **_ic_param_exprs,
        }
    # stored-value args for the static initial state (the nets' modules, the parameters' values)
    _ic_static_args = {n: m.module for n, m in _ic_net_models.items()} | {
        n: jnp.asarray(nd.model.module.value) for n, nd in _ic_param_exprs.items()
    }
    # A nodal FIELD parameter k(x) carries P1 (mesh-vertex) values and interpolates on the P1 basis --
    # see the tabulation of ``_p1_shape_vals`` above. Which field's terms mention it no longer decides
    # anything, so nothing needs resolving here. What IS worth saying out loud is when the surrounding
    # fields are richer than P1: the coefficient then resolves more coarsely than the fields it
    # multiplies, which is a modelling fact the caller should know rather than discover from a result.
    # The canonical case is a P1 design field against a P2 velocity in topology optimisation.
    # Only the nodal (P1) ones: a per-cell (P0) parameter is not resolved on the vertex mesh at all.
    _nodal_param_names = _field_param_names - _cell_field_names
    if _nodal_param_names and len(fields) > 1:
        _pf_idxs: set = set()
        for bare in volume_terms:
            for sign, sub in _split_additive_terms(domain, bare):
                coeff = _lower_statefield_to_trial(_apply_sign(domain, sign, sub), {})
                if _nodal_param_names & set(_collect_runtime_parameter_exprs(coeff, {})):
                    tfi = _test_field_index(coeff, field_index)
                    if tfi is not None:
                        _pf_idxs.add(int(tfi))
        _higher = sorted({int(fields[i]["order"]) for i in _pf_idxs} - {1})
        if _higher:
            _names = ", ".join(repr(n) for n in sorted(_nodal_param_names))
            warnings.warn(
                f"jno.fem: the field parameter(s) {_names} carry P1 (mesh-vertex) values and interpolate "
                f"on the P1 basis, but they appear in terms tested by order-{_higher} field(s). The "
                "coefficient is therefore resolved more coarsely than the fields it multiplies -- correct, "
                "but its detail is capped by the vertex mesh (in topology optimisation, that is the design "
                "resolution). Refine the mesh to resolve k(x) more finely; raising the other fields' order "
                "will not.",
                stacklevel=2,
            )

    # -------------------------------------------------------------------------
    # Surface integration setup
    # -------------------------------------------------------------------------

    # Per-field facet tables (one set per distinct element order). These tabulate the parent basis on
    # the simplex facets for surface (Neumann/Robin) integration -- a triangle's 3 edges in 2D, a tet's
    # 4 triangular faces in 3D.
    #
    # Built whenever the cell type supports a facet rule, not only when the FORM carries a boundary term:
    # a boundary FUNCTIONAL (`fem.eval` on a test-free expression, e.g. a mechanism's output displacement
    # ∮ u·e ds) asks for a facet the equations never integrated over, and gating on `boundary_terms` left
    # it unpackable-None. These are REFERENCE-space tables -- shape (n_faces, n_q, n_dof) per element
    # order -- so the cost is independent of the mesh size and paid once at build.
    face_tables_per_field = (
        [
            _constant_face_table(_build_face_tables(1, quad_degree, dim, _cell_type))
            if f.get("constant")
            else _build_face_tables(f["order"], quad_degree, dim, _cell_type)
            for f in fields
        ]
        if not _refuse_tensor_product_surface(_cell_type)
        else [None] * len(fields)
    )
    # face_tables_per_field[i] = (face_phi, face_dphi_ref, face_ref_qp, face_ref_tangs, face_w);
    # shapes: (n_faces, n_q, n_dof_i), (..., dim), (n_faces, n_q, dim), (n_faces, dim-1, dim), (n_q,)
    # A field parameter in a SURFACE term interpolates on the P1 basis at the facet's quadrature points --
    # `_p1_shape_vals` is tabulated at the volume rule, whose point count does not match a facet's, and
    # using it there failed with a broadcast error (a neighbour's interface data in a Neumann condition).
    _p1_face_phi = (
        _build_face_tables(1, quad_degree, dim, _cell_type)[0]
        if _field_param_names and face_tables_per_field[0] is not None
        else None
    )

    conn = build_facet_connectivity(cells_p1, cell_key)
    # Surface terms on INTERIOR interfaces (a tag such as "gas|solid" between two regions): their facets are not
    # boundary facets, so append them, each once, to the facet list the surface assembly runs over. Without this
    # such a term integrated over nothing, silently. Only facets a surface term names are added, so a form
    # without interface terms is assembled exactly as before.
    conn, _interior_facets = _with_interface_facets(domain, conn, cells_p1, cell_key, list(boundary_terms or {}))
    normals_np = compute_face_normals(pts_p1, conn, cells_p1, cell_key) if conn.n_bfaces > 0 else np.zeros((0, dim))
    # Frozen outward-orientation sign per boundary facet, so the normals can be recomputed differentiably
    # from moved vertices (``_face_normals_jax``) when coordinates are trainable (Feature 3). The sign is
    # locally constant (flips only at element inversion), so freezing it keeps the normal smooth on valid
    # meshes; the raw (unsigned) normal is built the same way as ``compute_face_normals``.
    if conn.n_bfaces > 0:
        _fv = np.asarray(pts_p1)[conn.face_nodes]  # (n_bfaces, n_face_nodes, dim)
        if dim == 2:
            _nraw = np.stack([(_fv[:, 1] - _fv[:, 0])[:, 1], -(_fv[:, 1] - _fv[:, 0])[:, 0]], axis=1)
        else:
            _nraw = np.cross(_fv[:, 1] - _fv[:, 0], _fv[:, 2] - _fv[:, 0])
        _facet_sign_j = jnp.asarray(np.where(np.sum(_nraw * np.asarray(normals_np), axis=1) >= 0, 1.0, -1.0))
        _facet_verts_j = jnp.asarray(conn.face_nodes, dtype=jnp.int32)
    else:
        _facet_sign_j = jnp.zeros((0,))
        _facet_verts_j = jnp.zeros((0, dim), dtype=jnp.int32)

    # Surface step-history buffer layout (now that the facet tables give the per-face quadrature width). A
    # state read at ``.i(k)`` on a boundary term (e.g. a friction slip on the contact face) lives on the
    # boundary FACE quadrature points: shape ``(n_bfaces, n_quad_surf, depth, *value_shape)``, indexed by
    # the global boundary-face id in ``_surf_elem_res`` (faces outside the term's region keep unused,
    # zeroed slots -- cheap, and avoids per-region local re-indexing). Threaded on ``args`` under a key
    # distinct from the volume history so the two never collide.
    _n_quad_surf = int(face_tables_per_field[0][4].shape[0]) if face_tables_per_field[0] is not None else 0
    surface_history_specs = {
        key: {
            "name": str(getattr(base, "name", "hist")),
            "depth": int(depth),
            "value_shape": tuple(getattr(base, "value_shape", ())),
            "shape": (int(conn.n_bfaces), _n_quad_surf, int(depth)) + tuple(getattr(base, "value_shape", ())),
            "surface": True,
        }
        for key, (base, depth) in _surf_history_raw.items()
    }
    # ---- which boundary facets a named region owns -------------------------------------------------
    # ONE resolver, shared by every consumer below (surface terms, surface states, contact gaps). It used
    # to be the same all-nodes-in-region mask copied three times, and that mask is wrong for the two
    # sides of a non-conforming interface: `_region_node_ids` resolves a tag through a *coordinate*
    # predicate, and the two sides sit at identical coordinates, so it returns their UNION. Measured on
    # a 2-D stack, the 'cap' side selected 17 facets -- 12 of the cap (normal [0,-1]) and 5 of the base
    # ([0,+1]) -- so a traction meant for one body was applied to both, and the gap projected the
    # interface onto itself (`g0 == 0` identically). See `plans/contact-main-reaction.md`.
    #
    # The mesh already knows the answer: `domain.tag_facets` carries each tag's facets by node id, per
    # side (measured: 0 shared nodes between the two sides), whatever their vertex count -- picking the
    # store by dimension instead returned nothing at all for a hexahedral mesh, whose boundary facets are
    # quadrilaterals, and the term silently fell back to the all-nodes-in-region mask below. Matching on
    # facet identity is exact, so prefer it and keep the mask only for tags the mesh does not name.
    _facet_lookup: Dict[frozenset, int] = {
        frozenset(int(conn.face_nodes[fi, j]) for j in range(conn.face_nodes.shape[1])): fi for fi in range(conn.n_bfaces)
    }

    _region_faces_cache: Dict[str, np.ndarray] = {}

    def _region_faces(region: str) -> np.ndarray:
        """Boundary-face ids owned by ``region`` (``(n,) int32``, possibly empty).

        Memoized for this assembly. The selection is a property of the MESH, not of any solution, so
        recomputing it can only ever return the same answer -- but *when* it is computed matters: the
        resolution walks `tag_node_mask`, which intersects the tag with the catch-all "boundary"
        region under `jax.vmap`. Run once at build time that is concrete; run again from inside a
        traced objective -- which is what happens, because `FEM.eval` builds a fresh term list on each
        call and so never hits `_preprocess_terms`'s own memo -- it produces a traced mask, and
        converting one raises `TracerArrayConversionError`. That is what stopped a SURFACE objective
        (a free surface, `(u.n)^2` on a moving wall) from surviving the rebuild after a remesh: the
        region resolved cleanly twice, then a third time under trace. Caching here removes the third.

        The cache lives in this assembly's closure, so a rebuilt problem starts with an empty one and
        fills it from its own build -- it cannot serve a stale mesh's facets.
        """
        _hit_cached = _region_faces_cache.get(region)
        if _hit_cached is not None:
            return _hit_cached
        out = _region_faces_uncached(region)
        _region_faces_cache[region] = out
        return out

    def _region_faces_uncached(region: str) -> np.ndarray:
        _named = domain.tag_facets(region) if hasattr(domain, "tag_facets") else None
        if _named is not None and region != "boundary":
            # `"boundary"` keeps the mask: it is the catch-all, with its own interface-dropping semantics.
            _hit = [_facet_lookup[k] for f in np.asarray(_named) if (k := frozenset(int(x) for x in f)) in _facet_lookup]
            # No hit at all means these facets are not boundary facets of the assembly mesh (a CONFORMING
            # interface is interior), or the numbering differs -- fall through rather than silently
            # selecting nothing, which would drop the term without a word.
            if _hit:
                return unique_values(np.asarray(_hit, dtype=np.int32))
        _owner = (getattr(domain, "_tag_regions", {}) or {}).get(region)
        _pred = (getattr(domain, "_tag_predicates", {}) or {}).get(region)
        if _owner is not None and _pred is not None:
            # The raw predicate over this mesh's boundary-facet nodes, exactly as `_boundary_node_ids`
            # does it -- NOT `_region_node_ids`, whose location function intersects with the "boundary"
            # region, and a non-conforming interface is deliberately kept out of that region. Going
            # through it here selected nothing at all on the very interface the tag names.
            _bn = unique_values(np.asarray(conn.face_nodes).reshape(-1))
            _co = np.asarray(pts_p1)[_bn]
            _hit_p = np.asarray(_pred(*(_co[:, i] for i in range(dim))), dtype=bool).reshape(-1)
            _rnodes = {int(x) for x in _bn[_hit_p]}
        else:
            _rnodes = {int(n) for n in _region_node_ids(domain, region)}
        # `d.tag(..., region=...)`: the predicate selects BOTH coincident sides, and ownership is the
        # only thing that separates them -- exactly as `_boundary_node_ids` does it for Dirichlet nodes.
        # Without this the documented way to name one side of an interface still resolves to both.
        if _owner is not None:
            # A body is a VOLUME region and has no boundary location function, so its nodes come from
            # the mesh's own set (`tag_indices`), not from a predicate.
            _own = (getattr(domain, "tag_indices", {}) or {}).get(_owner)
            if _own is None:
                raise ValueError(
                    f"tag({region!r}, region={_owner!r}): {_owner!r} has no nodes on this mesh, so the "
                    "two sides of the interface cannot be told apart. `region=` must name a body "
                    f"(a shape.regions name). Known: {sorted(getattr(domain, 'tag_indices', {}) or {})}."
                )
            _rnodes &= {int(n) for n in np.asarray(_own).reshape(-1)}
        _mask = np.array(
            [
                all(int(conn.face_nodes[fi, j]) in _rnodes for j in range(conn.face_nodes.shape[1]))
                for fi in range(conn.n_bfaces)
            ],
            dtype=bool,
        )
        _mask &= ~_interior_facets  # interface facets belong only to the tag that names them
        if not _mask.any() and _named is not None and len(_named) and region != "boundary":
            raise ValueError(
                f"jno.fem: the surface term on {region!r} selects none of that tag's {len(_named)} facets on this "
                "mesh, so it would integrate over nothing. Check that the tag names facets of this mesh."
            )
        return np.where(_mask)[0].astype(np.int32)

    # Boundary-face ids per region that carries a surface state (the faces its readout advances).
    _surf_region_faces: Dict[str, np.ndarray] = {}
    if surface_history_specs and conn.n_bfaces > 0:
        for _R in set(_surf_read_regions.values()):
            _surf_region_faces[_R] = _region_faces(_R)

    # ---- per-tag facet masks: the surface twin of `region_mask_arrays` -----------------------------
    # `domain._by_tag({tag: value})` desugars to `sum_t TagMask(t) * value`, which lets ONE boundary
    # term carry a coefficient that varies across tags -- the surface mirror of `_by_region`.
    #
    # The mask comes from `_region_faces`, the assembler's OWN facet selection, not from re-evaluating
    # the tag predicate. Two reasons: a `TagMask("wall")` then covers exactly the facets a Dirichlet
    # condition on "wall" pins (one selection rule, not a second one that can disagree), and no
    # tolerance-tight predicate is re-run under float32, where `x > 1 - 1e-9` rounds to `x > 1.0` and
    # matches nothing at all (`domain.tag_node_mask` moved the node path off JAX for exactly this).
    #
    # Indexed by the GLOBAL boundary-face id `fi`, which is what `_surf_elem_res` already receives, so
    # no alignment against a per-region `fids` slice is needed.
    _tag_mask_names: Tuple[str, ...] = tuple(
        sorted(
            {
                t
                for _terms in (boundary_terms or {}).values()
                for bare in _terms
                for _, sub in _split_additive_terms(domain, bare)
                for t in _collect_tag_mask_names(_lower_statefield_to_trial(sub, {}))
            }
        )
    )
    _tag_mask_arrays: Dict[str, Any] = {}
    for _t in _tag_mask_names:
        _faces_t = np.asarray(_region_faces(_t), dtype=np.int64) if conn.n_bfaces > 0 else np.zeros(0, dtype=np.int64)
        if _faces_t.size == 0:
            raise ValueError(
                f"domain.by_tag: tag {_t!r} owns no boundary facet on this mesh, so its term would "
                f"integrate over nothing. Check the tag's predicate, or drop it from the mapping."
            )
        _m = np.zeros(int(conn.n_bfaces), dtype=np.float64)
        _m[_faces_t] = 1.0
        _tag_mask_arrays[_t] = jnp.asarray(_m, dtype=qw_shared.dtype)

    # ---- contact gaps: u.gap(secondary, main) -> per-face tables, built once, on the host -----------
    # For every secondary face this precomputes where its quadrature points land on the main surface:
    # the main nodes each point reads (`ids`), their shape weights (`w`), and the initial along-normal
    # separation (`g0`). At solve time the moving part is a plain gather, so the gap is differentiable
    # in the DOFs; the pairing itself is frozen, which is what limits this to SMALL SLIDING.
    _gap_tables: Dict[str, dict] = {}
    _gap_geom: Dict[str, dict] = {}  # per-pair inputs a re-pairing needs; see `_pair_at`
    _gap_cons: Dict[str, dict] = {}  # per-pair constants of the CONSISTENT gap; see `_gap_gather`
    _contact_pairs = dict(getattr(domain, "_contact_pairs", {}) or {})

    from .contact_search import OPEN_GAP

    def _adjacency_ring(sf, mfaces):
        """For each secondary facet, the node ids it may NOT pair against — its own, and its neighbours'.

        Self-contact only. Without this every facet contacts the facet next to it: they share a node, so
        the separation between them is exactly zero and the search reports the surface in contact with
        itself everywhere. One ring is the smallest exclusion that removes that and still lets a fold
        close, because the two sides of a fold are many facets apart along the surface.
        """
        fn = np.asarray(conn.face_nodes, dtype=np.int64)
        mfn = fn[mfaces]
        touch: Dict[int, list] = {}
        for j, row in enumerate(mfn):
            for nd in row:
                touch.setdefault(int(nd), []).append(j)
        out = []
        for row in fn[sf]:
            ex = {int(x) for x in row}
            for nd in row:
                for j in touch.get(int(nd), ()):
                    ex.update(int(x) for x in mfn[j])
            out.append(np.fromiter(sorted(ex), dtype=np.int64))
        return out

    def _facet_normals_np(pts, faces):
        """Unit outward facet normals from a (possibly deformed) point set, oriented like the reference.

        The reference orientation is the arbiter of sign: a facet's own cross product flips with node
        order, and a normal that flips mid-solve turns a gap into a penetration without any error.
        """
        fn = np.asarray(conn.face_nodes)[faces]
        if dim == 2:
            e = pts[fn[:, 1]] - pts[fn[:, 0]]
            n = np.stack([e[:, 1], -e[:, 0]], axis=-1)
        else:
            n = np.cross(pts[fn[:, 1]] - pts[fn[:, 0]], pts[fn[:, 2]] - pts[fn[:, 0]])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
        ref = np.asarray(normals_np)[faces][:, :dim]
        return n * np.sign(np.sum(n * ref, axis=1, keepdims=True) + 1e-300)

    def _pair_at(_key, disp, capture=None):  # noqa: C901
        """``(ids, w, g0)`` for one contact pair at a configuration: ``None`` = reference, else ``x+u``.

        This is the whole of the contact search. Everything else about a gap -- which facets are
        secondary, which field it reads -- is fixed by the declaration; re-pairing means calling this
        again with the current displacement, which is what ``fem.solve(contact=...)`` does between
        rounds. Frozen at the reference configuration it is valid only while displacements are far
        below the element size.
        """
        from .fem_utils import interface_gap_data

        g = _gap_geom[_key]

        def _qp(pp):
            """Physical quadrature points of each secondary face, formed exactly as `_surf_elem_res` does."""
            verts = pp[np.asarray(cells_f_all[g["fidx"]])[g["pc"]][:, : dim + 1]]
            J = np.stack([verts[:, i + 1] - verts[:, 0] for i in range(dim)], axis=-1)  # (n_s, dim, dim)
            return verts[:, 0][:, None, :] + np.einsum("fqd,fDd->fqD", g["fp_qp"][g["lk"]], J)

        ref = np.asarray(pts_f_all[g["fidx"]], dtype=float)
        pts = ref
        if disp is not None:
            pts = ref.copy()
            pts[:, :dim] += np.asarray(disp)[:, :dim]
        xq = _qp(pts)
        # The secondary normals move with the body, so a re-pairing that kept the REFERENCE normals
        # would measure the gap along a direction the surface no longer has -- the error grows exactly
        # where the search matters, at large rotation.
        nrm = _facet_normals_np(pts, g["sf"]) if disp is not None else np.asarray(normals_np)[g["sf"]][:, :dim]
        nrm = np.broadcast_to(nrm[:, None, :], xq[..., : nrm.shape[-1]].shape)
        exc, mnrm = g["exclude"], None
        if exc is not None:  # self-contact: one entry per FLATTENED query, facet-major like `xq`
            exc = [exc[i] for i in range(xq.shape[0]) for _ in range(xq.shape[1])]
            mnrm = _facet_normals_np(pts, g["mfaces"])
        ids, w, g0 = interface_gap_data(xq, g["mf"], pts, nrm, capture=capture, exclude_nodes=exc, main_normals=mnrm)
        if disp is not None:
            # `g0` is what the residual STARTS from, and it then subtracts `n . D(u)` with `u` measured
            # from the REFERENCE configuration. Taking g0 from the deformed frame would subtract that
            # displacement a second time, so the gap would read roughly double and contact would never
            # close. Re-evaluate the SAME definition, `g0 = n . (Phi(x_s) - x_s)`, on reference
            # coordinates using the pairing and the normal just found in the deformed one: then
            # `g0 - n . D(u*)` reproduces the measured deformed gap exactly, and stays right as u moves.
            #
            # `n` there must be the normal the RESIDUAL contracts `D(u)` with, not the one the search used:
            # the reference facet normal, unless the secondary region follows its deformed normal
            # (`follow_normals=True`). Built with the deformed normal while the residual used the
            # reference one, the gap read `n_def . (Phi - x_ref) - n_ref . u`, off by `(n_def - n_ref) . u`:
            # first order in the rotation times the displacement. Measured on a block sliding onto a
            # disk, that error fed back through every round and the per-step search crept instead of
            # settling (each round moving the state by 0.98x the last).
            xq_ref = _qp(ref)
            phi_ref = np.einsum("sqk,sqkd->sqd", w, ref[ids][..., :dim])
            n_res = nrm if g["secondary"] in _follow_tags else np.asarray(normals_np)[g["sf"]][:, None, :dim]
            g0_ref = np.einsum("sqd,sqd->sq", np.broadcast_to(n_res, phi_ref.shape), phi_ref - xq_ref[..., :dim])
            # An INACTIVE slot (nothing within `capture`) carries `w = 0`, so `phi_ref` collapses to the
            # ORIGIN and the formula above would return `-n . x_q` -- a fabricated penetration the size
            # of the body, which a penalty reads as an enormous contact force. Keep such a slot open.
            g0 = np.where(w.sum(axis=-1) > 0.0, g0_ref, OPEN_GAP)
        return ids, w, g0

    def _capture_default(_key):
        """A search radius from the LOCAL facet size, because a literal is wrong at every scale but one.

        Three times the mean secondary facet diameter: wide enough that a point still finds the facet it
        is about to touch after a step, narrow enough that it cannot pair with the far side of the body.
        A caller who knows the closing distance passes ``capture=`` instead.
        """
        g = _gap_geom[_key]
        V = np.asarray(pts_f_all[g["fidx"]], dtype=float)[np.asarray(conn.face_nodes)[g["sf"]]]
        return 3.0 * float(np.mean(np.linalg.norm(V.max(axis=1) - V.min(axis=1), axis=-1)))

    def _build_jit_repair(_key):
        from ._warp_geom import _pack_exclude
        from ._warp_geom import project_points_jax as _proj_jax

        g = _gap_geom[_key]
        fidx = g["fidx"]
        vt = int(vecs[fidx])
        ref_np = np.asarray(pts_f_all[fidx], dtype=np.float64)
        n_nodes = int(ref_np.shape[0])
        d_cols = min(vt, dim)

        ref_j = jnp.asarray(ref_np, dtype=jnp.float64)
        cells_pc_j = jnp.asarray(np.asarray(cells_f_all[fidx])[g["pc"]][:, : dim + 1], dtype=jnp.int32)
        fp_qp_lk_j = jnp.asarray(g["fp_qp"][g["lk"]], dtype=jnp.float64)
        n_s, n_qp = int(fp_qp_lk_j.shape[0]), int(fp_qp_lk_j.shape[1])

        fn_sf_j = jnp.asarray(np.asarray(conn.face_nodes)[g["sf"]], dtype=jnp.int32)
        ref_nrm_sf_j = jnp.asarray(np.asarray(normals_np)[g["sf"]][:, :dim], dtype=jnp.float64)
        mf_j = jnp.asarray(g["mf"], dtype=jnp.int32)
        sf_j = jnp.asarray(g["sf"], dtype=jnp.int32)

        verts_ref = ref_j[cells_pc_j]
        J_ref = jnp.stack([verts_ref[:, i + 1] - verts_ref[:, 0] for i in range(dim)], axis=-1)
        xq_ref_j = (verts_ref[:, 0][:, None, :] + jnp.einsum("fqd,fDd->fqD", fp_qp_lk_j, J_ref))[..., :dim]

        is_self = g["exclude"] is not None
        if is_self:
            exc_flat = [g["exclude"][i] for i in range(n_s) for _ in range(n_qp)]
            off_np, ids_np = _pack_exclude(exc_flat, n_s * n_qp)
            excl_packed = (
                1,
                jnp.asarray(off_np, dtype=jnp.int32),
                jnp.asarray(ids_np if ids_np.size else np.zeros(1, dtype=np.int32), dtype=jnp.int32),
            )
            fn_mf_j = jnp.asarray(np.asarray(conn.face_nodes)[g["mfaces"]], dtype=jnp.int32)
            ref_nrm_mf_j = jnp.asarray(np.asarray(normals_np)[g["mfaces"]][:, :dim], dtype=jnp.float64)
        else:
            excl_packed = None
            fn_mf_j = ref_nrm_mf_j = None

        def _normals_jax(pts_d, fn_j, ref_n_j):
            if dim == 2:
                e = pts_d[fn_j[:, 1]] - pts_d[fn_j[:, 0]]
                n = jnp.stack([e[:, 1], -e[:, 0]], axis=-1)
            else:
                n = jnp.cross(pts_d[fn_j[:, 1]] - pts_d[fn_j[:, 0]], pts_d[fn_j[:, 2]] - pts_d[fn_j[:, 0]])
            n = n / jnp.maximum(jnp.linalg.norm(n, axis=1, keepdims=True), 1e-300)
            return n * jnp.sign(jnp.sum(n * ref_n_j, axis=1, keepdims=True) + 1e-300)

        off_start = int(offs[fidx])
        slice_len = n_nodes * vt
        n_bf = int(conn.n_bfaces)

        def _trace_fn(u_vec, cap_val):
            u1d = jnp.asarray(u_vec, dtype=jnp.float64).reshape(-1)
            un = jax.lax.dynamic_slice_in_dim(u1d, off_start, slice_len).reshape(n_nodes, vt)
            is_zero = jnp.all(un[:, :d_cols] == 0.0)
            pts = ref_j.at[:, :d_cols].add(un[:, :d_cols])
            pts_d = pts[:, :dim]

            verts = pts[cells_pc_j]
            J = jnp.stack([verts[:, i + 1] - verts[:, 0] for i in range(dim)], axis=-1)
            xq = (verts[:, 0][:, None, :] + jnp.einsum("fqd,fDd->fqD", fp_qp_lk_j, J))[..., :dim]

            nrm_face = jnp.where(is_zero, ref_nrm_sf_j, _normals_jax(pts_d, fn_sf_j, ref_nrm_sf_j))
            nrm = jnp.broadcast_to(nrm_face[:, None, :], xq.shape)
            mnrm = _normals_jax(pts_d, fn_mf_j, ref_nrm_mf_j) if is_self else None

            ids_f, w_f, _g0_def, _act = _proj_jax(
                xq.reshape(-1, dim),
                mf_j,
                pts_d,
                nrm.reshape(-1, dim),
                capture=cap_val,
                main_normals=mnrm,
                excl_packed=excl_packed,
            )
            ids = ids_f.reshape(n_s, n_qp, -1)
            w = w_f.reshape(n_s, n_qp, -1)

            phi_ref = jnp.einsum("sqk,sqkd->sqd", w, ref_j[ids][..., :dim])
            n_res = nrm if g["secondary"] in _follow_tags else jnp.broadcast_to(ref_nrm_sf_j[:, None, :], xq.shape)
            g0_ref = jnp.einsum("sqd,sqd->sq", n_res, phi_ref - xq_ref_j)
            g0 = jnp.where(w.sum(axis=-1) > 0.0, g0_ref, OPEN_GAP)

            ids_full = jnp.zeros((n_bf,) + ids.shape[1:], dtype=jnp.int32).at[sf_j].set(ids)
            w_full = jnp.zeros((n_bf,) + w.shape[1:], dtype=jnp.float64).at[sf_j].set(w)
            g0_full = jnp.zeros((n_bf, g0.shape[1]), dtype=jnp.float64).at[sf_j].set(g0)
            n_closed = jnp.sum(g0 < 0.5 * OPEN_GAP)
            return ids, w, ids_full, w_full, g0_full, g0, sf_j, n_closed

        return _trace_fn, jax.jit(_trace_fn)

    def _use_gpu_ffi_repair() -> bool:
        from ._warp_geom import _resolve_device

        return bool(jax.config.jax_enable_x64) and jax.default_backend() == "gpu" and _resolve_device().startswith("cuda")

    def _get_repair_fns(_key):
        g = _gap_geom[_key]
        pair = g.get("_warp_repair_fns")
        if pair is None:
            pair = _build_jit_repair(_key)
            g["_warp_repair_fns"] = pair
        return pair

    def _repair_contact_jax(u_flat, capture=None):
        """Device-resident traceable re-pairing (callable inside ``@jax.jit`` / ``lax.while_loop``)."""
        out = {}
        for _key in _gap_geom:
            cap = float(capture) if capture is not None else _capture_default(_key)
            trace_fn, _jit_fn = _get_repair_fns(_key)
            ids, w, ids_full, w_full, g0_full, g0, sf_j, _nc = trace_fn(u_flat, cap)
            out[_key] = {
                "ids": ids,
                "w": w,
                "ids_full": ids_full,
                "w_full": w_full,
                "g0_full": g0_full,
                "g0": g0,
                "faces": sf_j,
            }
        return out

    def _repair_contact(u_flat, capture=None, allow_open=False):
        """Re-pair every declared gap from the deformed configuration ``x + u``.

        Returns the ``args["__gap_tables__"]`` payload -- only the entries a pairing owns, so the shapes
        never move. This is the host-side search that ``fem.solve(contact=...)`` runs between rounds.
        ``capture=None`` derives the search radius per pair from the local facet size. A steady solve
        raises when every point lands outside the search radius (the contact would do nothing); a time
        march passes ``allow_open=True``, since a body that has not arrived yet is open everywhere.
        """
        use_gpu_ffi = _use_gpu_ffi_repair()
        out = {}
        for _key, g in _gap_geom.items():
            cap = float(capture) if capture is not None else _capture_default(_key)
            if use_gpu_ffi:
                _trace_fn, jit_fn = _get_repair_fns(_key)
                ids, w, ids_full, w_full, g0_full, g0, sf_j, n_closed = jit_fn(u_flat, cap)
                if not allow_open and not int(n_closed):
                    raise ValueError(
                        "fem.solve(contact=...): re-pairing u.gap({!r}, {!r}) left every one of {} secondary "
                        "quadrature points outside the search radius {:.4g}, so the surfaces would read as "
                        "open everywhere and the contact term would contribute nothing. The bodies are "
                        "further apart than the search looks -- pass an explicit `capture=` covering the "
                        "closing distance.".format(g["secondary"], g["main"], int(g0.size), cap)
                    )
                out[_key] = {
                    "ids": ids,
                    "w": w,
                    "ids_full": ids_full,
                    "w_full": w_full,
                    "g0_full": g0_full,
                    "g0": g0,
                    "faces": sf_j,
                }
                continue

            fidx = g["fidx"]
            vt, n_nodes = vecs[fidx], int(np.asarray(pts_f_all[fidx]).shape[0])
            un = np.asarray(u_flat).reshape(-1)[offs[fidx] : offs[fidx] + n_nodes * vt].reshape(n_nodes, vt)
            disp = np.zeros((n_nodes, dim))
            disp[:, : min(vt, dim)] = un[:, : min(vt, dim)]
            cap = float(capture) if capture is not None else _capture_default(_key)
            ids, w, g0 = _pair_at(_key, disp, capture=cap)
            if not allow_open and not int(np.sum(np.asarray(g0) < 0.5 * OPEN_GAP)):
                raise ValueError(
                    "fem.solve(contact=...): re-pairing u.gap({!r}, {!r}) left every one of {} secondary "
                    "quadrature points outside the search radius {:.4g}, so the surfaces would read as "
                    "open everywhere and the contact term would contribute nothing. The bodies are "
                    "further apart than the search looks -- pass an explicit `capture=` covering the "
                    "closing distance.".format(g["secondary"], g["main"], np.asarray(g0).size, cap)
                )
            sf = g["sf"]
            ids_full = np.zeros((conn.n_bfaces,) + np.asarray(ids).shape[1:], dtype=np.int64)
            w_full = np.zeros((conn.n_bfaces,) + np.asarray(w).shape[1:])
            g0_full = np.zeros((conn.n_bfaces, np.asarray(g0).shape[1]))
            ids_full[sf], w_full[sf], g0_full[sf] = ids, w, g0
            out[_key] = {
                "ids": jnp.asarray(ids, dtype=jnp.int32),
                "w": jnp.asarray(w),
                "ids_full": jnp.asarray(ids_full, dtype=jnp.int32),
                "w_full": jnp.asarray(w_full),
                "g0_full": jnp.asarray(g0_full),
                # The `_full` arrays are scattered up to ALL boundary faces and are ZERO off the
                # secondary ones, so a caller reading a gap out of them would count padding as perfect
                # contact. `g0` and `faces` carry the same numbers on the secondary faces alone, which
                # is what an inspecting caller (and the driver's own reporting) should read.
                "g0": jnp.asarray(g0),
                "faces": jnp.asarray(sf, dtype=jnp.int32),
            }
        return out

    if _contact_pairs and conn.n_bfaces > 0:
        for _key, (_secondary, _main, _fkey) in _contact_pairs.items():
            _fidx = field_index.get(_fkey)
            if _fidx is not None and face_tables_per_field[_fidx] is None:
                # Face tables are only built when the form HAS boundary terms. A gap that no term ever
                # reads has nothing to pack -- and crashing on the missing tables would blame the
                # assembler for what is really a declared-but-unused `u.gap`.
                raise ValueError(
                    f"u.gap({_secondary!r}, {_main!r}) was declared but no boundary term reads it, so there "
                    "is no surface to evaluate it on. Use the gap in a term on the secondary face (a contact "
                    "traction), or drop the u.gap call."
                )
            if _fidx is None:  # the gap's field is not in this system -> nothing to pack
                continue
            if _cblk[_fidx] > 1:
                # The search runs in the PADDED DOF layout: it displaces the repeated node array and
                # walks the padded connectivity. A padded connectivity is not a mesh, so the pairing
                # would be formed against synthetic cover nodes and return a plausible wrong surface
                # rather than fail. Refused until the search is taught the unpadded pair.
                raise NotImplementedError(
                    f'jno.fem: u.gap({_secondary!r}, {_main!r}) reads a field with space="cover", and the '
                    "contact search is not wired for the padded cover layout -- it would pair against "
                    "synthetic cover nodes instead of the mesh surface. Give the contacting body an "
                    "ordinary Lagrange field, or drop the cover space on it."
                )
            _mains = _main if isinstance(_main, tuple) else (_main,)
            _selfc = _secondary in _mains  # self-contact: a surface searching against itself
            _sf = np.asarray(_region_faces(_secondary), dtype=np.int32)
            _mfaces = unique_values(np.concatenate([np.asarray(_region_faces(m), dtype=np.int32) for m in _mains]))
            _mf = np.asarray(conn.face_nodes, dtype=np.int64)[_mfaces]
            if _sf.size == 0 or _mf.size == 0:
                raise ValueError(
                    f"u.gap({_secondary!r}, {_main!r}): found {_sf.size} secondary and {len(_mf)} main boundary "
                    "facets. Both faces must select whole boundary facets -- check the tag predicates."
                )
            if not _selfc and np.intersect1d(_sf, _mfaces).size:
                # The two sides must be DISJOINT facet sets. They are not when a tag resolves through a
                # coordinate predicate, because the two sides of a non-conforming interface are
                # coincident -- the gap would then project the secondary face onto itself and read g0 == 0
                # everywhere, which looks like a perfectly tied interface instead of a bug.
                raise ValueError(
                    f"u.gap({_secondary!r}, {_main!r}): the two sides share boundary facets, so they are not "
                    "two distinct surfaces. This happens when a tag is defined by a coordinate predicate "
                    "over an interface whose sides are coincident -- name the sides by their mesh tags "
                    "(domain.interface_tags()) or pass `region=` to domain.tag() to say which body owns each."
                )
            # Physical quadrature points of each secondary face, formed exactly as `_surf_elem_res` does.
            _fp_qp = np.asarray(face_tables_per_field[_fidx][2])  # (n_faces_local, n_q, dim)
            _pc, _lk = np.asarray(conn.parent_cell)[_sf], np.asarray(conn.local_face)[_sf]
            _gap_geom[_key] = {
                "sf": _sf,
                "mf": _mf,
                "mfaces": _mfaces,
                "fidx": _fidx,
                "pc": _pc,
                "lk": _lk,
                "fp_qp": _fp_qp,
                "secondary": _secondary,
                "main": _main,
                "mains": _mains,
                "exclude": _adjacency_ring(_sf, _mfaces) if _selfc else None,
            }
            if _use_gpu_ffi_repair():
                _tfn, _jfn = _get_repair_fns(_key)
                _ids_j, _w_j, _ids_f_j, _w_f_j, _g0_f_j, _g0_j, _sf_j, _nc = _jfn(
                    jnp.zeros((total,), dtype=jnp.float64), -1.0
                )
                _kf = int(_ids_j.shape[-1])
                _gap_tables[_key] = {
                    "faces": _sf_j,
                    "ids": _ids_j,
                    "w": _w_j,
                    "ids_full": _ids_f_j,
                    "w_full": _w_f_j,
                    "g0_full": _g0_f_j,
                    "field": int(_fidx),
                    "secondary": _secondary,
                }
            else:
                _ids, _w, _g0 = _pair_at(_key, None)
                _kf = int(np.asarray(_ids).shape[-1])
                _g0_full = np.zeros((conn.n_bfaces, np.asarray(_g0).shape[1]))
                _g0_full[_sf] = np.asarray(_g0)
                # Scattered up to ALL boundary faces for the same reason ``_gap_gather`` does it: a term's
                # face list is built separately from the gap's, so the reaction indexes by global face id
                # rather than assuming the two orders agree.
                _ids_full = np.zeros((conn.n_bfaces,) + np.asarray(_ids).shape[1:], dtype=np.int64)
                _w_full = np.zeros((conn.n_bfaces,) + np.asarray(_w).shape[1:])
                _ids_full[_sf], _w_full[_sf] = np.asarray(_ids), np.asarray(_w)
                _gap_tables[_key] = {
                    "faces": jnp.asarray(_sf, dtype=jnp.int32),
                    "ids": jnp.asarray(np.asarray(_ids), dtype=jnp.int32),  # (n_s, n_q, k) main node ids
                    "w": jnp.asarray(np.asarray(_w)),  # (n_s, n_q, k)
                    "ids_full": jnp.asarray(_ids_full, dtype=jnp.int32),  # (n_bfaces, n_q, k)
                    "w_full": jnp.asarray(_w_full),  # (n_bfaces, n_q, k), zero off the secondary face
                    "g0_full": jnp.asarray(_g0_full),  # (n_bfaces, n_q), zero off the secondary face
                    "field": int(_fidx),
                    "secondary": _secondary,
                }
            # The CONSISTENT gap of a re-paired table (`_gap_gather`): the search fixes which facet each point
            # reads, the closest point on it is re-derived in JAX from the state. Needs the secondary points'
            # reference positions and the parent-cell shape values there, both host constants. Simplex cells
            # and Lagrange facets only (P1/P2 edges, P1/P2 triangles); anything else keeps the frozen weights.
            if (not _tensor_product) and _cblk[_fidx] == 1 and _kf in ((2, 3) if dim == 2 else (3, 6)):
                _ref = np.asarray(pts_f_all[_fidx], dtype=float)
                _cfa = np.asarray(cells_f_all[_fidx])
                _vt = _ref[_cfa[_pc][:, : dim + 1]]
                _Jt = np.stack([_vt[:, i + 1] - _vt[:, 0] for i in range(dim)], axis=-1)
                _Xq = (_vt[:, 0][:, None, :] + np.einsum("fqd,fDd->fqD", _fp_qp[_lk], _Jt))[..., :dim]
                _gap_cons[_key] = {
                    "Xq": jnp.asarray(_Xq),  # (n_s, n_q, dim) reference secondary quadrature points
                    "Nq": jnp.asarray(np.asarray(face_tables_per_field[_fidx][0])[_lk]),  # (n_s, n_q, n_loc)
                    "sd": jnp.asarray(_cfa[_pc], dtype=jnp.int32),  # (n_s, n_loc) parent-cell nodes
                    "X": jnp.asarray(_ref[:, :dim]),  # (n_nodes, dim) reference nodes
                    "k": _kf,
                }

    # -------------------------------------------------------------------------
    # Cell-level field data builder (called inside vmap'd kernels)
    # -------------------------------------------------------------------------

    def _moved_dof_points(fidx, args):
        """Field ``fidx``'s DOF coordinates where the coordinate parameters put them. Its DOFs must be the
        mesh vertices (a P1 field): a higher-order field's edge and face nodes are not what the
        parameters index, and moving them by the vertices' rule is not implemented -- refused."""
        base = jnp.asarray(np.asarray(pts_f_all[fidx]))
        if base.shape[0] != pts_j.shape[0]:
            raise NotImplementedError(
                "jno.fem: a position-dependent value on a moving mesh (coordinate parameters) needs the "
                f"field's DOFs to be the mesh vertices; this field has {base.shape[0]} DOF points on "
                f"{pts_j.shape[0]} vertices (a higher-order space). Use a P1 field, or a value that "
                "does not depend on position."
            )
        return _apply_coord_params(base, args)

    def _apply_coord_params(pts, args):
        """Scatter trainable mesh-coordinate parameters (``Variable.trainable()`` on a spatial coordinate)
        into the P1 geometry points, so the cell Jacobian and quad-point coordinates become differentiable
        in them. A no-op (returns ``pts`` unchanged) when there are no coordinate parameters. Called once
        per residual/Jacobian evaluation; the resulting dynamic points thread down into ``_cell_fields``."""
        if not _coord_specs or args is None:
            return pts
        for _ids, _axis, _name in _coord_specs:
            if _name in args:
                pts = pts.at[_ids, _axis].set(jnp.asarray(args[_name], dtype=pts.dtype).reshape(-1))
        return pts

    _geo_cache: list = []
    # Only where the residual and tangent are evaluated at EVERY step of a march (a `time=` or `tau=` grid):
    # measured on a 46k-DOF nonlinear 3-D heat march, first march 5.14 -> 4.30 s and every later one
    # 2.06 -> 1.75 s. A single steady solve gains 6% warm but compiles 0.6 s longer, so it is left alone.
    _geo_cache_on = getattr(domain, "time", None) is not None

    def _static_geometry():
        """``(J⁻¹, det J)`` of every affine cell of the BAKED mesh, computed once and reused by every residual
        and tangent evaluation of a march (``_geo_cache_on``). Recomputing the inverse per call was ~1 ms of a
        5.8 ms residual on a 491k-cell 3-D P1 mesh. Costs ``(dim² + 1)`` numbers per cell (80 bytes in 3-D). Built under
        ``ensure_compile_time_eval`` so the first request -- usually inside a trace -- computes it eagerly,
        with exactly the arithmetic of the per-call path (the values are bitwise the same)."""
        if not _geo_cache:

            def build(P, C):
                verts = P[C]  # (n_cell, dim+1, dim)
                Jall = jnp.stack([verts[:, i + 1] - verts[:, 0] for i in range(dim)], axis=2)
                return small_inv(Jall), small_det(Jall)

            # ONE compiled program, run eagerly: op by op, each primitive compiled on its own and cost ~0.8 s
            # of cold start on a 491k-cell mesh.
            with jax.ensure_compile_time_eval():
                _geo_cache.append(jax.jit(build)(pts_j, cells_j))
        return _geo_cache[0]

    # The same for a sum-factorised tensor-product mesh, per QUADRATURE POINT: a march would rebuild ``J``,
    # its inverse and determinant on every pass -- three gradient-sized contractions of the geometry. Costs
    # ``dim² + 1`` numbers per quadrature point. (A matrix-free linear operator keeps its own, see
    # :func:`_matrix_free_system`.)
    _geo_q_cache: list = []
    _geo_q_on = _geo_cache_on and _nonaffine and _sumfact[_geom_field] is not None

    def _static_geometry_q():
        """``(J⁻¹, det J)`` at every quadrature point of every cell of the BAKED mesh, ``(n_cell, n_q, dim, dim)``
        and ``(n_cell, n_q)``; built once, with the arithmetic of the per-call path."""
        if not _geo_q_cache:
            _sfg = _sumfact[_geom_field]

            def one(gverts):
                J = _sfg.ref_grads(gverts)
                return small_inv(J), small_det(J)

            def build(P, C):
                return jax.lax.map(one, P[C], batch_size=min(int(C.shape[0]), 4096))

            with jax.ensure_compile_time_eval():
                _geo_q_cache.append(jax.jit(build)(pts_j, cells_f_j[_geom_field]))
        return _geo_q_cache[0]

    def _cell_fields(c, cell_sols, pts=pts_j, cells=None, cells_f=None):
        """Per-field ``(phi, dphi_phys, cell_sol)`` and shared ``(xq, meas)`` for cell c.

        ``cell_sols`` is a list of this cell's local DOF values per field, shape
        ``(n_local_i, vec_i)``. The residual path gathers them from the global state; the
        per-cell Jacobian path passes a *differentiated* local slice so ``jax.jacfwd`` sees
        an element-sized (not global) input — keeping the AD intermediate O(n_local), not
        O(n_dofs). ``pts`` is the (possibly coordinate-parameter-scattered) P1 geometry points;
        it defaults to the static mesh and is overridden per-eval when coordinates are trainable.
        ``cells`` / ``cells_f`` are the CONNECTIVITY, same convention (``None`` -> the baked arrays); a
        reconnecting march overrides them per-eval so an edge flip needs no new program."""
        cells = cells_j if cells is None else cells
        cells_f = cells_f_j if cells_f is None else cells_f
        K_cell = None  # the cached J⁻¹ when the static-geometry path applies
        if _nonaffine:
            # x(ξ) = Σ_a x_a N_a(ξ) over the geometry nodes, so J_dn(ξ) = Σ_a x_a[d] ∂N_a/∂ξ_n is a
            # function of ξ. Everything downstream that was one number per cell -- detJ, the
            # measure, the push-forward's J⁻¹ -- becomes one per quadrature point. This branch is
            # the general isoparametric map: it serves an order-2 curved simplex and a
            # bilinear/trilinear tensor-product cell without knowing which it has.
            gverts = pts[cells_f[_geom_field][c]]  # (n_geom, dim)
            _sfg = _sumfact[_geom_field]
            if _sfg is not None:  # the same two sums, one axis at a time
                J = _sfg.ref_grads(gverts)  # (n_q, dim, dim)
                xq = _sfg.values(gverts)  # (n_q, dim)
            else:
                J = jnp.einsum("ad,qan->qdn", gverts, ref_grads_all[_geom_field][..., 0, :])  # (n_q, dim, dim)
                xq = ref_vals_all[_geom_field][..., 0] @ gverts  # (n_q, dim)
            if _geo_q_on and pts is pts_j and cells_f is cells_f_j:
                K_all, det_all = _static_geometry_q()
                K_cell, detJ = K_all[c], det_all[c]
            else:
                detJ = small_det(J)  # (n_q,)
        else:
            verts = pts[cells[c]]  # (dim+1, dim)
            J = jnp.stack([verts[i + 1] - verts[0] for i in range(dim)], axis=1)  # (dim, dim) columns = edges
            xq = verts[0][None, :] + qp_shared @ J.T  # (n_quad, dim) physical qp
            # The baked mesh (no trainable coordinates, no runtime connectivity -- both hand in OTHER arrays):
            # its inverse and determinant are cached. Anything else recomputes them from these vertices.
            if _geo_cache_on and pts is pts_j and cells is cells_j:
                K_all, det_all = _static_geometry()
                K_cell, detJ = K_all[c], det_all[c]
            else:
                detJ = small_det(J)
        meas = jnp.abs(detJ)  # scalar (affine) or (n_quad,) (curved)

        per = []
        _Kq = None
        if any(sf is not None for sf in _sumfact):
            if K_cell is None:
                K_cell = small_inv(J)  # shared by the tables' push-forward and the factorised gradients
            _Kq = TensorFactors.per_point(K_cell)  # one array for every field (and its seeded test function)
        for i in range(len(fields)):
            phi, dphi = identity_pushforward(ref_vals_all[i], ref_grads_all[i], J, detJ, K_cell)
            if _cblk[i] > 1:
                # Enrich in PHYSICAL coordinates -- h_i(ξ)(ξ - ξ_i) would be discontinuous across a
                # shared face, because the two cells disagree about ξ. Tagged "Lagrange" below so
                # the shared integrand evaluator serves the wider tables unchanged, exactly as the
                # M(cell)-transform families do.
                _cn = cells[c]
                phi, dphi = expand_cover(phi, dphi, xq, pts[_cn], _cover_scale_j[_cn])
            _fd = {"shape_vals": phi, "shape_grads": dphi, "cell_sol": cell_sols[i], "space": "Lagrange"}
            if _sumfact[i] is not None:
                # The trial rules of the evaluator read this in place of the tables above, which then drop
                # out of the compiled program unless a term reads them (an unseeded test function, a Hessian).
                _fd["sumfact"] = (_sumfact[i], _Kq)
            fd = _CellFieldData(
                _fd,
                # Deferred: only a 4th-order weak form ever reads this. See _CellFieldData.
                None if ref_hess_all[i] is None else (lambda _rh=ref_hess_all[i], _J=J: identity_pushforward_hess(_rh, _J)),
            )
            per.append(fd)

        return per, xq, meas, J

    def _cell_geometry_symbols(meas, J):
        """``(h_qp, G_qp)`` for one cell -- the geometry SYMBOLS a stabilized form reads.

        ``h_qp`` is ``|det J|^(1/dim)`` (``dom.cell_size``): an isotropic size, blind to stretch.
        ``G_qp`` is the covariant metric ``G = J^-T J^-1`` (``dom.cell_metric``), which is not --
        the SUPG/PSPG tau of Tezduyar & Osawa, CMAME 190 (2000) Sec. 3 is built on it.

        Both are broadcast to a leading quadrature axis so the evaluator sees one value per quadrature
        point either way: ``meas``/``J`` are per-cell on an affine simplex and per-quadrature-point on
        a curved / tensor-product cell. Pure geometry -- constant w.r.t. the cell DOFs, so the per-cell
        Jacobian treats both as constants -- and unused symbols are dead code XLA drops."""
        n_q = qw_shared.shape[0]
        h_qp = jnp.broadcast_to(jnp.reshape(meas ** (1.0 / dim), (-1, 1)), (n_q, 1))
        K = small_inv(J)  # dxi/dx: (dim, dim) affine, (n_q, dim, dim) curved
        # K^T K as a multiply-sum: `@` on a batch of 3x3s is a padded batched GEMM on a GPU (small_einsum).
        G_qp = jnp.broadcast_to(small_matmul(jnp.swapaxes(K, -1, -2), K), (n_q, dim, dim))
        return h_qp, G_qp

    # Cell-local DOF bookkeeping for per-cell element-Jacobian assembly. ``cell_all_dofs[c]`` lists
    # every global DOF (all fields, node-major) the cell couples, so an element matrix's columns map
    # straight back to the global matrix; ``loc_seg`` splits a gathered local vector per field.
    n_local_f = [int(cells_f_j[i].shape[1]) for i in range(len(fields))]
    loc_seg = [0]
    for i in range(len(fields)):
        loc_seg.append(loc_seg[-1] + n_local_f[i] * vecs[i])
    cell_all_dofs = jnp.concatenate(cdofs, axis=1) if len(cdofs) > 1 else cdofs[0]  # (n_cell, n_local_all)

    if dynamic_topology and _auto_dyn and (_gap_tables or _surf_region_faces):
        # Same downgrade, decided here because contact gaps and surface readouts are only known now --
        # and it must precede the bundle published below, or a stale one would outlive the decision.
        dynamic_topology = False

    def _apply_topology(args):
        """``(cells, cells_f, cdofs, cell_all_dofs, parent, lface)`` for this evaluation.

        The baked arrays unless the caller delivered a runtime bundle under ``TOPOLOGY_ARG``. This is the
        connectivity counterpart of :func:`_apply_coord_params`, which does exactly this for the vertex
        POSITIONS -- same channel, same "``None`` -> static mesh" convention, so a reconnecting march can
        hand over a new triangulation without the program changing. A no-op (and free) by default."""
        if not dynamic_topology or not args or TOPOLOGY_ARG not in args:
            return cells_j, cells_f_j, cdofs, cell_all_dofs, parent_j, lface_j
        b = args[TOPOLOGY_ARG]
        return b["cells"], b["cells_f"], b["cdofs"], b["cell_all_dofs"], b["parent"], b["lface"]

    # One compression plan per assembled Jacobian: `_make_jacobian` runs up to four times (mass, spatial,
    # temporal, main) and each has its OWN term set and therefore its own sparsity pattern. A single
    # published plan would be right for one of them and quietly wrong for the rest.
    _plan_builders: List[Any] = []

    def _faces_in_build_order(face_nodes_new, *arrays):
        """Reindex per-face ``arrays`` from a new triangulation's face order into the BUILD-time order.

        A reconnection re-indexes the boundary faces even when it leaves the face SET alone -- measured on
        one edge flip: 62 of 64 ``parent_cell`` entries and 34 of 64 ``local_face`` entries move. Every
        other per-face array here (``normals_j``, ``_facet_verts_j``, ``_facet_sign_j``, and each region's
        ``face_ids``) is baked in the build order, so handing over ``parent``/``lface`` in the NEW order
        mixes two indexings: face ``i`` would take its parent element from one face and its normal from
        another. Nothing raises; the tractions just come out slightly wrong.

        Returns the arrays permuted so index ``i`` means the same physical face it meant at build time."""
        want = {tuple(sorted(r)): i for i, r in enumerate(np.asarray(conn.face_nodes).tolist())}
        got = [tuple(sorted(r)) for r in np.asarray(face_nodes_new).tolist()]
        if len(got) != len(want) or any(g not in want for g in got):
            raise ValueError("topology_bundle: the boundary face set changed; this needs a rebuild.")
        perm = np.fromiter((want[g] for g in got), dtype=np.int64, count=len(got))
        out = []
        for arr in arrays:
            a = np.asarray(arr)
            dst = np.empty_like(a)
            dst[perm] = a
            out.append(dst)
        return out

    def topology_bundle(cells_p1_new, cells_f_new, parent_new=None, face_nodes_new=None, lface_new=None):
        """Build the ``args[TOPOLOGY_ARG]`` bundle for a NEW triangulation of the same node set.

        The caller (the reconnecting march driver) recomputes the host-side connectivity -- cheap, it is
        a scipy Delaunay plus a boundary walk -- and passes the result here. Shapes must match the mesh
        this operator was assembled on; a cell-count change needs a rebuild, and is refused loudly rather
        than silently recompiling or, worse, indexing out of range.

        ``parent_new`` is the face -> parent-cell map for the NEW cell numbering. It is not optional when
        the form has surface terms: a reconnection renumbers cells, so the baked ``parent_cell`` would
        point every boundary face at the wrong element while every shape still matched -- silently wrong
        answers, the worst failure available here. ``face_nodes_new`` is checked against the boundary this
        operator was built on, because the facet tables (normals, signs, region face ids) are NOT rebuilt:
        if the boundary moved, this must be a rebuild."""
        cf = [jnp.asarray(c, dtype=jnp.int32) for c in cells_f_new]
        if len(cf) != len(cells_f_j) or any(a.shape != b.shape for a, b in zip(cf, cells_f_j)):
            raise ValueError(
                "topology_bundle: the new connectivity has a different SHAPE than the mesh this operator "
                f"was assembled on ({[tuple(a.shape) for a in cf]} vs "
                f"{[tuple(b.shape) for b in cells_f_j]}). Shapes fix the compiled program, so this needs a "
                "rebuild, not a bundle."
            )
        if face_nodes_new is not None and conn.n_bfaces > 0:
            _old_b = np.sort(np.asarray(conn.face_nodes), axis=1)
            _new_b = np.sort(np.asarray(face_nodes_new), axis=1)
            if _old_b.shape != _new_b.shape or not np.array_equal(
                _old_b[np.lexsort(_old_b.T)], _new_b[np.lexsort(_new_b.T)]
            ):
                raise ValueError(
                    "topology_bundle: the BOUNDARY changed. The facet tables (normals, signs, per-region "
                    "face ids) are baked and are not rebuilt by a bundle, so this needs a rebuild."
                )
        if conn.n_bfaces > 0 and parent_new is None and face_nodes_new is not None:
            raise ValueError(
                "topology_bundle: `parent_new` is required on a mesh with boundary faces -- a reconnection "
                "renumbers cells, so the baked face -> parent-cell map would silently address the wrong "
                "elements while every shape still matched."
            )
        _pf = None
        if parent_new is not None and face_nodes_new is not None and conn.n_bfaces > 0:
            _pf = _faces_in_build_order(
                face_nodes_new, parent_new, lface_new if lface_new is not None else np.asarray(lface_j)
            )
        cd = []
        for i in range(len(fields)):
            comp_i = jnp.arange(vecs[i])
            cd.append((offs[i] + cf[i][:, :, None] * vecs[i] + comp_i[None, None, :]).reshape(n_cells, -1))
        return {
            "cells": jnp.asarray(cells_p1_new, dtype=jnp.int32),
            "cells_f": cf,
            "cdofs": cd,
            "cell_all_dofs": jnp.concatenate(cd, axis=1) if len(cd) > 1 else cd[0],
            "parent": parent_j if _pf is None else jnp.asarray(_pf[0], dtype=jnp.int32),
            # Which local edge of the parent cell the face is: renumbers with the cells, exactly as
            # `parent` does, and is read by `_facet_geometry` to pick the facet off the element.
            "lface": lface_j if _pf is None else jnp.asarray(_pf[1], dtype=jnp.int32),
            # Compressed pattern per Jacobian, decided on the HOST where the cells are concrete. `None`
            # for an entry means its `nse` moved, which the static `num_segments` cannot express -- the
            # caller must rebuild rather than swap.
            "plans": [pb(cells_p1_new) for pb in _plan_builders],
        }

    # Published the same way as `_fem_native_assembly_cells` above: the reconnecting march driver needs to
    # BUILD a bundle for the triangulation it just decided on, and it holds the domain, not this closure.
    domain._fem_native_topology_bundle = topology_bundle if dynamic_topology else None

    # A LOAD-PATH field (``freeze_path``) is a FrozenField whose nodal values vary per load step: split it
    # out of the compile-time frozen gather, keep only its per-cell connectivity, and let the load-step
    # driver deliver each step's nodal slice through ``args["__loadpath__"]`` (like ``__history__``).
    from ...trace import DerivedField as _DerivedField
    from ...trace import LoadPathField as _LoadPathField
    from ...trace import MeshVelocityField as _MeshVelocityField

    _path_nodes = {fid: n for fid, n in _frozen_nodes.items() if isinstance(n, _LoadPathField)}
    # The MESH velocity (`coord.d(t)` inside a weak form, rewritten by jno.fem) is likewise per-step data:
    # the moving-mesh driver delivers it each step. Split out here, registered below.
    _mv_nodes = {fid: n for fid, n in _frozen_nodes.items() if isinstance(n, _MeshVelocityField)}
    # A DERIVED field (`jno.derived`) carries values computed from the state itself, on the same channel.
    _derived_nodes = {fid: n for fid, n in _frozen_nodes.items() if isinstance(n, _DerivedField)}
    _frozen_nodes = {
        fid: n for fid, n in _frozen_nodes.items() if not isinstance(n, (_LoadPathField, _MeshVelocityField, _DerivedField))
    }

    # Per-cell gather of each frozen field's nodal slice (n_cell, n_local, 1) -- a compile-time constant
    # (no args threading, no jacfwd tangent), gathered on the frozen field's own FE space via the same
    # connectivity as the live state, so its shape-gradient contraction matches the trial gradient.
    _frozen_gathered: Dict[Any, Any] = {}
    for _fid, _fnode in _frozen_nodes.items():
        _ffidx = _frozen_field_basis_index(_fnode, fields, field_index)
        # A frozen field whose SOURCE is not one of THIS form's unknowns is a KNOWN COEFFICIENT FIELD --
        # the lagged velocity of a PCD auxiliary, a wall distance, an eddy viscosity. It has no assembled
        # basis of its own, so the helper resolved it to a live field with the same space. Register that
        # alias under its own key as well, exactly as a load-path field does below: the kernel resolves a
        # foreign field by space too, but its plain ``field_index`` lookups would otherwise miss the key.
        _fkey = getattr(_fnode, "field_key", None)
        if _fkey is not None and _fkey not in field_index:
            field_index[_fkey] = _ffidx  # alias: same nodes, same shape functions, no DOFs of its own
        _fconn = cells_f_j[_ffidx]  # (n_cell, n_local)
        _fvals = jnp.asarray(_fnode.values)
        # scalar frozen field (n_nodes,) -> per-cell (n_local, 1); VECTOR (n_nodes, vec) -> (n_local, vec).
        # The kernel interpolation ``shape_vals . cell_nodal`` handles either (the trailing axis is carried).
        _frozen_gathered[_fid] = (
            _fvals[_fconn].reshape(_fconn.shape[0], _fconn.shape[1], 1) if _fvals.ndim == 1 else _fvals[_fconn]
        )

    # Load-path fields are scalar P1 fields on the mesh vertices (a temperature history, say) that are not
    # among the solved unknowns, so they have no assembled basis of their own. They borrow the nodal basis
    # and vertex connectivity of a P1 Lagrange field already in the problem (both live on the same mesh
    # vertices): we alias the load-path field's key to that P1 field's index so the kernel resolves its
    # shape functions, and gather its per-cell nodal slice on the same connectivity. Values arrive per step
    # from args; a spec (the full frame stack) rides the driver's scan.
    _path_conn: Dict[Any, Any] = {}
    # Field index per load-path field, so the gather can resolve a RUNTIME connectivity: the ALE
    # march delivers the mesh velocity on this channel, and a reconnection renumbers the cells it
    # gathers through. Baked, this reads each cell's nodal slice from the wrong cell after a swap.
    _path_conn_fidx: Dict[Any, int] = {}
    path_specs: Dict[Any, Any] = {}
    if _path_nodes:
        _p1_idx = next(
            (i for i, f in enumerate(fields) if int(f["order"]) == 1 and str(f.get("space", "Lagrange")) == "Lagrange"),
            None,
        )
        if _p1_idx is None:
            raise NotImplementedError(
                "freeze_path(...): the load-path field is scalar P1 on the mesh vertices and borrows the "
                "nodal basis of a P1 Lagrange field in the problem, but this form has none. Give the primary "
                "unknown order=1 (P1)."
            )
        for _fid, _fnode in _path_nodes.items():
            # scalar and VECTOR load-path fields both borrow the P1 nodal basis (per-component interpolation
            # uses the same shape functions); the driver delivers the per-step slice (n_nodes[, vec]).
            field_index[_fnode.field_key] = _p1_idx  # resolve the load-path field's basis to the P1 field
            _path_conn[_fid] = cells_f_j[_p1_idx]  # scalar P1 vertex connectivity (n_cell, n_local)
            _path_conn_fidx[_fid] = _p1_idx
            path_specs[_fid] = {"name": _fnode.name, "frames": jnp.asarray(_fnode.path_frames), "n_steps": _fnode.n_steps}

    # The mesh velocity w lives on the mesh VERTICES (the driver delivers (X_n - X_c)/dt as (n_verts, dim)),
    # so it borrows a P1 Lagrange field's vertex basis and connectivity, as a load-path field does. The
    # compile-time zero is what the eager build (args=None, before any motion) sees; the driver's per-step
    # slice overrides it through `_add_loadpath_fields`. jno.fem only creates the node when the problem has
    # a geometry term, and a geometry problem solves only through the moving-mesh driver.
    if _mv_nodes:
        _p1_mv = next(
            (i for i, f in enumerate(fields) if int(f["order"]) == 1 and str(f.get("space", "Lagrange")) == "Lagrange"),
            None,
        )
        if _p1_mv is None:
            raise NotImplementedError(
                "jno.fem: a weak form reads the mesh velocity (`coord.d(t)`), which lives on the mesh vertices "
                "and borrows the vertex basis of a P1 Lagrange field -- but this problem has none. Give one "
                "field order=1 (a P1 pressure of a Taylor-Hood pair qualifies)."
            )
        for _fid, _fnode in _mv_nodes.items():
            field_index[_fnode.field_key] = _p1_mv
            _path_conn[_fid] = cells_f_j[_p1_mv]
            _path_conn_fidx[_fid] = _p1_mv
            _mvc = cells_f_j[_p1_mv]
            _frozen_gathered[_fid] = jnp.zeros((_mvc.shape[0], _mvc.shape[1], _fnode.num_components))

    # A DERIVED field (`jno.derived`) lives on a field of THIS problem -- that is what ``on=`` names -- so
    # unlike a load-path field it borrows no foreign P1 basis: it takes its own field's connectivity, and
    # any nodal Lagrange order works. Its values are computed from the state inside the residual by
    # ``_derived_args`` below and delivered on the same ``args["__loadpath__"]`` channel; the zero here is
    # what an eager build (args=None) sees before any state exists.
    derived_specs: Dict[Any, Any] = {}
    for _fid, _fnode in _derived_nodes.items():
        _didx = field_index.get(_fnode.on_field_key)
        if _didx is None:
            raise ValueError(
                f"jno.derived: on= names a field that is not among this form's fields {list(field_index)}. "
                "Point `on=` at a trial function of this problem (the derived values live on its nodes)."
            )
        _dconn = cells_f_j[_didx]
        _path_conn[_fid] = _dconn
        _frozen_gathered[_fid] = jnp.zeros((_dconn.shape[0], _dconn.shape[1], _fnode.num_components))

        _in_slices = []
        for _k in _fnode.input_keys:
            _ki = field_index.get(_k)
            if _ki is None:
                raise ValueError(
                    f"jno.derived: an `inputs=` field is not among this form's fields {list(field_index)}. "
                    "A derived field reads the unknowns of the form it is used in."
                )
            _in_slices.append((int(offs[_ki]), int(offs[_ki + 1]), int(vecs[_ki])))

        _n_out, _nc_out = int(n_nodes_f[_didx]), int(_fnode.num_components)
        _out_shape = (_n_out,) if _nc_out == 1 else (_n_out, _nc_out)
        # Purity + shape probe. ``eval_shape`` traces ABSTRACTLY, so a numpy/scipy ``fn`` raises here, at
        # build, naming the fix -- rather than somewhere unrecognisable inside a Newton step. (Skipped when
        # the rule declares ``params=[...]``: their values do not exist until the solve assembles the model,
        # so there is nothing concrete to probe with; such an ``fn`` is checked on its first evaluation.)
        if not _fnode.params:
            _probe_in = [
                jax.ShapeDtypeStruct((int(b - a),) if v == 1 else (int((b - a) // v), v), _frozen_gathered[_fid].dtype)
                for (a, b, v) in _in_slices
            ]
            try:
                _probe_out = jax.eval_shape(_fnode.fn, *_probe_in)
            except Exception as exc:  # noqa: BLE001 -- re-raised with the fix named
                raise ValueError(
                    f"jno.derived: the rule for {_fnode.name} is not traceable by JAX ({type(exc).__name__}: {exc}). "
                    "Write it in JAX (`jax.numpy`, not `numpy`/`scipy`), and precompute the host-side geometry "
                    "part ONCE outside the rule -- build ray tables / view factors / neighbour lists eagerly and "
                    "close over the arrays; only the part that depends on the state belongs inside `fn`."
                ) from exc
            if tuple(_probe_out.shape) != _out_shape:
                raise ValueError(
                    f"jno.derived: the rule for {_fnode.name} returns {tuple(_probe_out.shape)}, but `on=` has "
                    f"{_n_out} nodes, so it must return {_out_shape}. A derived field's values are NODAL, one "
                    "per node of the field it lives on."
                )
        derived_specs[_fid] = {
            "name": _fnode.name,
            "fn": _fnode.fn,
            "params": bool(_fnode.params),
            "every": _fnode.every,
            "in_slices": _in_slices,
            "out_shape": _out_shape,
        }

    if path_specs and not (_is_march and history_specs):
        # A load-path field's per-step slice is delivered by the load-step driver; without a march (a
        # `tau=` grid + step-history to drive it) it would never be supplied. Fail loud, name the fix.
        raise ValueError(
            "jno.fem: a `freeze_path(...)` load-path field requires a load-step march — build the domain "
            "with `domain(tau=(start, end, n))` and include step-history (a `.i(-1)` state advanced by "
            "`.evolves`, e.g. the plastic strain εₚ) so `fem.solve()` marches the load path and delivers "
            "each step's field slice. On a plain/steady domain the per-step values are never threaded."
        )

    def _add_loadpath_fields(loc, c, args):
        """Merge this load step's per-cell nodal slice for each load-path field into
        ``loc['frozen_fields']`` — so the FrozenField kernel path interpolates it to the quad points.
        The per-step nodal values come from the driver on ``args['__loadpath__']`` (like ``__history__``);
        without them (e.g. a non-march assembly) the field is simply absent, and a build-time guard has
        already required a march when a load-path field is present."""
        if not _path_conn or not isinstance(args, dict):
            return
        pbuf = args.get("__loadpath__")
        if not pbuf:
            return
        fz = dict(loc.get("frozen_fields", {}))
        _clf_dyn = _apply_topology(args)[1] if dynamic_topology else None
        for _fid, _conn in _path_conn.items():
            if _clf_dyn is not None and _fid in _path_conn_fidx:
                _conn = _clf_dyn[_path_conn_fidx[_fid]]
            if _fid in pbuf:
                _arr = jnp.asarray(pbuf[_fid])
                # scalar field: (n_nodes,) -> per-cell (n_local, 1); vector field (prev-state mass):
                # (n_nodes, vec) -> per-cell (n_local, vec). The kernel interpolation handles either.
                if _arr.ndim <= 1:
                    fz[_fid] = _arr.reshape(-1)[_conn[c]].reshape(_conn.shape[1], 1)
                else:
                    fz[_fid] = _arr[_conn[c]]
        loc["frozen_fields"] = fz

    def _derived_args(u_flat, args=None):
        """Each ``jno.derived`` field's nodal values, computed from the state and merged into
        ``args['__loadpath__']`` so ``_add_loadpath_fields`` gathers them like any per-step field.

        The state is read through ``stop_gradient``, and that is the whole semantics: the element Jacobian
        already cannot see args-borne data, and this makes the MATRIX-FREE tangent (``jax.linearize`` of
        this residual) agree with it exactly. Without it the assembled and matrix-free paths would solve
        different operators -- a silent inconsistency, not a performance detail. The converged root is
        unaffected: ``R(u) = 0`` does not depend on gradient markers.

        A value a DRIVER already put on the channel WINS -- that is what makes ``every="step"`` work: the
        stepper writes the field once from the previous step's state and this leaves it alone for the whole
        step. Absent a driver, every residual evaluation recomputes it (``every="residual"``).
        """
        if not derived_specs:
            return args
        lp = dict((args or {}).get("__loadpath__", {}) or {})
        uf = jax.lax.stop_gradient(jnp.asarray(u_flat).reshape(-1))
        for _fid, _spec in derived_specs.items():
            if _fid in lp:
                continue
            xs = [uf[a:b] if v == 1 else uf[a:b].reshape(-1, v) for (a, b, v) in _spec["in_slices"]]
            lp[_fid] = _spec["fn"](*xs, args or {}) if _spec["params"] else _spec["fn"](*xs)
        return {**(args or {}), "__loadpath__": lp}

    def _split_cell_local(local_vals):
        """Split a cell's gathered all-field local vector into per-field ``(n_local_i, vec_i)``."""
        return [local_vals[loc_seg[i] : loc_seg[i + 1]].reshape(n_local_f[i], vecs[i]) for i in range(len(fields))]

    def _gather_cell_local(u_blocks, c):
        """This cell's local DOFs across all fields, concatenated (matches ``cell_all_dofs[c]``)."""
        return jnp.concatenate([u_blocks[i][cells_f_j[i][c]].reshape(-1) for i in range(len(fields))])

    def _runtime_vals(c, t, args, dtype):
        """Cell ``c``'s runtime values for the kernel's volume_vars prefix, ordered
        ``[temporal..., runtime_param...]`` (region masks follow). Temporal + scalar parameters are
        single ``(1,)`` values (read back as scalars); a nodal FIELD parameter contributes this cell's
        local nodal slice ``(n_local,)`` which ``_runtime_parameter_value_from_internal_vars``
        interpolates to the quad points. Empty prefix when the form is autonomous and non-parametric."""
        tv = tuple(jnp.reshape(jnp.asarray(t, dtype=dtype), (-1,))[:1] for _ in temporal_tags)
        a = args or {}
        pv = []
        for name in runtime_parameter_tags:
            if name not in a:
                # Parameter not supplied for this assembly (e.g. the mass matrix, which references no
                # parameter): pack a zero placeholder of the right width. It is only ever read back if
                # the term actually contains the parameter node, in which case args carries its value.
                _w = (
                    int(cells_j.shape[1])  # P1 nodes per cell -- the space a field parameter lives on
                    if (name in _field_param_names and name not in _cell_field_names)
                    else _vector_param_sizes.get(name, 1)
                )
                pv.append(jnp.zeros((_w,), dtype))
                continue
            flat = jnp.reshape(jnp.asarray(a[name], dtype=dtype), (-1,))
            if name in _vector_param_sizes:
                # The whole vector, every cell alike; the kernel indexes it (a scalar placeholder broadcasts).
                pv.append(jnp.broadcast_to(flat, (_vector_param_sizes[name],)))
            elif name in _cell_field_names:
                # P0 -> this cell's single value. Width 1, so the kernel takes its scalar branch and
                # broadcasts it over the quad points -- which is what a per-element constant is.
                pv.append(jnp.reshape(flat[c], (1,)))
            elif name in _field_param_names:
                # Nodal field parameter -> this cell's P1 vertex values, the space the parameter is
                # defined on, independent of the fields whose terms mention it.
                pv.append(flat.reshape((-1,) + _field_vshape[name])[cells_j[c]])
            else:
                # A parameter that is on NO FE space is a scalar, broadcast over the cell. An array
                # here has no cell-to-value map, so `flat[:1]` would spread its FIRST entry over the
                # whole mesh -- silently, and the answer stays plausible: measured 361.19 K against
                # the 355.72 K the same 2789 values give when declared on P0. Refuse it instead.
                # (Shapes are static under trace, so this branch is decided at trace time.)
                if flat.shape[0] > 1:
                    raise ValueError(
                        f"jno.fem: the weak form uses parameter {name!r}, which carries "
                        f"{flat.shape[0]} values but is bound to no FE space, so nothing says which "
                        "value belongs to which element -- only the first would be used, for every "
                        "element. Declare it on a space instead: "
                        "`jno.np.parameter(d.unknown(space='P0').test())` for one value per ELEMENT "
                        "(the design variable of a density topology optimisation), or "
                        "`jno.np.parameter(u)` for one per NODE. A genuine scalar keeps shape (1,)."
                    )
                pv.append(flat[:1])
        return tv + tuple(pv)

    # -------------------------------------------------------------------------
    # Generic residual builder (volume + optional surface terms)
    # -------------------------------------------------------------------------

    # Surface connectivity (hoisted: shared by the residual and Jacobian builders).
    normals_j = jnp.asarray(normals_np)
    parent_j = jnp.asarray(conn.parent_cell, dtype=jnp.int32)
    lface_j = jnp.asarray(conn.local_face, dtype=jnp.int32)

    def _surface_normals(pts):
        """Outward unit facet normals for the current geometry ``pts``: the frozen static normals when no
        coordinates are trainable (fast path), else recomputed differentiably from the moved vertices."""
        if conn.n_bfaces == 0 or not _coord_specs:
            return normals_j
        return _face_normals_jax(pts, _facet_verts_j, _facet_sign_j)

    _follow_tags = set(getattr(domain, "_follow_normals", ()) or ())

    def _follow_field_index():
        """Which field carries the displacement that moves the surface.

        A follower normal is the normal of ``x = X + u``, so it needs to know which field ``u`` is.
        Exactly one field with one component per spatial dimension is unambiguous; anything else is
        refused rather than guessed, because guessing wrong here rotates every traction on that surface.
        """
        cand = [i for i in range(len(fields)) if int(vecs[i]) == dim]
        if len(cand) != 1:
            raise ValueError(
                "domain.variable(..., follow_normals=True) needs exactly one field with one component "
                f"per dimension to say which displacement moves the surface; this form has {len(cand)} "
                f"({[fields[i]['name'] for i in cand]}). Drop follow_normals=, or split the solve."
            )
        return cand[0]

    def _deformed_normals(pts, u_flat):
        """Facet normals of the DEFORMED surface ``x = X + u`` -- a FOLLOWER normal.

        The reference normal is right for a dead load (gravity still points down after the body tips);
        a follower normal is right for pressure and for contact, whose force is normal to the surfaces
        that are actually touching. The two agree to O(theta) and diverge as the surface rotates.

        **This belongs with finite-strain kinematics.** ``sym(grad u)`` is not rotation invariant -- a
        pure rotation by theta manufactures ``cos(theta) - 1`` of strain -- so following the normal in a
        small-strain form buys a better force direction on a materially wrong stress. Measured on a
        sheet-forming march at 38 degrees: 0.300 of spurious strain against a Green-Lagrange strain of
        1.9e-17. Use this with ``F = I + grad u`` and a PK stress, not with ``sym(grad u)``.
        """
        fidx = _follow_field_index()
        n_geom = int(pts.shape[0])  # the GEOMETRY points the facets index, not the boundary subset
        vt = vecs[fidx]
        un = jax.lax.dynamic_slice(u_flat, (offs[fidx],), (n_geom * vt,)).reshape(n_geom, vt)
        return _face_normals_jax(pts.at[:, :dim].add(un[:, :dim]), _facet_verts_j, _facet_sign_j)

    def _vol_loc(c, cell_sols, local_dtype, tfi, rnames, t=0.0, args=None, pts=None, cells=None, cells_f=None):
        """``(per, loc, w)`` of one volume term group on cell ``c``: the per-field cell data, the evaluation context
        and the quadrature weights. Shared by :func:`_vol_elem_res` and :func:`_vol_elem_diag`."""
        per, xq, meas, _J = _cell_fields(c, cell_sols, pts_j if pts is None else pts, cells, cells_f)
        # The `dom.cell_size` / `dom.cell_metric` geometry symbols a stabilized form reads.
        h_qp, G_qp = _cell_geometry_symbols(meas, _J)
        cell_masks = tuple(region_mask_arrays[_region_mask_index[r]][c] for r in rnames)
        loc = {
            "physical_quad_points": xq,
            "fields": per,
            "field_index": field_index,
            "tag": "fem_gauss",
            "surface": False,
            "domain_context": {**ctx, "cell_size": h_qp, "cell_metric": G_qp},
            "temporal_tags": temporal_tags,
            "runtime_parameter_tags": runtime_parameter_tags,
            "vector_parameter_tags": vector_parameter_tags,
            "region_mask_names": rnames,
            "volume_vars": _runtime_vals(c, t, args, local_dtype) + cell_masks,
            "trial_value_shape": fields[tfi]["value_shape"],
            "trial_vec": vecs[tfi],
        }
        if _uses_cellwise:
            # |K| is their sum, so `jno.np.cellwise` divides by the true cell measure.
            loc["quad_weights"] = qw_shared * meas
        if _field_param_names:
            # The field parameter's nodal slice is interpolated to the quad points with the P1 basis it
            # is defined on -- not the surrounding field's.
            # _runtime_parameter_value_from_internal_vars reads this top-level shape_vals.
            loc["shape_vals"] = _p1_shape_vals
        _nt = neural_local_table(_neural, args)
        if _nt is not None:  # trainable nets ride args (crux weights); frozen/placeholder -> stored module
            loc["neural_coefficients"] = _nt
        if _frozen_gathered:  # known-field (ui.freeze) per-cell nodal slices for this cell
            loc["frozen_fields"] = {fid: g[c] for fid, g in _frozen_gathered.items()}
        if history_specs and args is not None:
            # This cell's per-quad-point history slice (n_quad, depth, *shape), gathered from the buffers on
            # ``args`` -- a plain per-cell index, so ``jacfwd`` treats it as a frozen constant.
            hbuf = args.get("__history__") if isinstance(args, dict) else None
            if hbuf:
                loc["qp_history"] = {k: hbuf[k][c] for k in history_specs if k in hbuf}
        _add_loadpath_fields(loc, c, args)  # per-step load-path field slices -> loc["frozen_fields"]
        return per, loc, qw_shared * meas

    def _vol_elem_res(c, local_all, coeff, tfi, rnames, t=0.0, args=None, pts=None, cells=None, cells_f=None,
                      seeded=True, cell_sols=None):  # fmt: skip
        """Element residual of one volume term on cell ``c`` as a function of that cell's gathered
        all-field local DOFs ``local_all`` -> ``(n_test_dofs_tfi,)``. Driving the AD off this
        element-sized input (not the global state) is what keeps the per-cell Jacobian's intermediate
        O(n_local) instead of O(n_dofs). ``t`` / ``args`` carry the runtime time and parameters, packed
        per cell into volume_vars BEFORE the region masks (layout [temporal..., runtime_param...,
        region_mask...]). ``pts`` is the coordinate-parameter-scattered geometry (``None`` -> static mesh).
        ``cell_sols`` (per-field local vectors) stands in for ``local_all``: one input per field, which is how
        :func:`input_dependencies` tells the fields a term reads apart."""
        if cell_sols is None:
            cell_sols = _split_cell_local(local_all)
        else:
            local_all = cell_sols[0]  # only its dtype is read below
        per, loc, w = _vol_loc(c, cell_sols, local_all.dtype, tfi, rnames, t, args, pts, cells, cells_f)
        # One test field, one mask: every piece integrates against this same `loc` and has the same
        # (n_test,) layout, so their sum is the group's element residual.
        pieces = tuple(coeff) if isinstance(coeff, _FusedVolumeTerms) else (coeff,)
        # The TANGENT is forward over this SEEDED evaluation. Forward-over-reverse is symmetric only to
        # round-off (3e-17 measured), so its element block is averaged within the solver's symmetry gate
        # (``_symmetrise_own_block``) -- bitwise symmetric, as LDLᵀ and the eigs symmetry guard need.
        seeds = [p for p in (_seeded_piece(pc) for pc in pieces) if p is not None] if seeded and _seeding_pays(tfi) else []
        out = _seeded_element_residual(seeds, tfi, per, loc, w) if seeds else None
        plain = pieces if out is None else [pc for pc in pieces if _seeded_piece(pc) is None]
        for piece in plain:
            r = _integrate_term(domain, piece, loc, w)
            out = r if out is None else out + r
        return out

    # ---- the test function as a seeded trial field ---------------------------------------------------
    # A weak term is LINEAR in its test function: per quadrature point it is ``f·v + F:∇v (+ ...)``. The
    # evaluator used to carry the test basis through every product as an extra axis -- n_local x n_comp
    # one-hot columns for a vector field -- so each term was evaluated once per test DOF, mostly on
    # zeros. Evaluating the test function instead as a field with coefficients ``s``, ``v = Σ_a φ_a s_a``,
    # gives the integrand as a scalar per point, linear in ``s``, and the element residual is exactly its
    # gradient: ``r_a = ∂/∂s_a Σ_q w_q I(s)``. One reverse pass does the basis contraction for every
    # derivative of ``v`` the term reads. Measured on a 3-D residual-based VMS residual (P1/P1, 442k
    # DOFs, RTX 3070): 71.7 -> 53.6 ms, and 48.9 -> 34.6 ms for its mass residual.
    #
    # Only where linearity is PROVEN (``linear_degree(..., strict=True) == 1``): a test function under
    # ``stop_gradient``, a network, or a call the walk does not know keeps the per-DOF evaluation, which
    # is the same number for every linear term and the old number for anything else.
    #
    # Seeding pays only for a test field with SEVERAL components. Per DOF, a vector field's test basis is
    # n_local x n_comp one-hot columns, n_comp - 1 of every n_comp of them zero, and seeding removes that
    # waste; a scalar field has none to remove, and the reverse pass (forward-over-reverse in the tangent)
    # then only adds work. Measured on CPU and GPU over scalar and vector P1/P2 triangles and tetrahedra, an
    # SUPG advection-diffusion form, a St. Venant-Kirchhoff and a stabilised flow form: every seeded kernel
    # traces slower (10-25 % per program, which a rebuilt-per-call march pays on every call); the scalar
    # forms run no faster seeded on either device (the tangent of a scalar P2 tetrahedron is slower), while
    # the 3-D vector tangents run faster seeded on the GPU (vector P2 tetrahedron, stabilised flow).
    #
    # It also pays for a SUM-FACTORISED field (a Q_k quad or hex, k >= SUMFACT_MIN_DEGREE), scalar or not: the
    # seeded reverse pass runs back through the 1-D factors, one contraction per axis, where the per-DOF path
    # contracts the dense (n_quad, n_dof) test tables per cell -- O(k^(2d)), the cost sum factorisation exists
    # to avoid (`test_the_matrix_free_apply_is_one_contraction_per_axis_each_way`).
    def _seeding_pays(tfi):
        mode = _SEEDED_TEST[0]
        return mode if mode is not None else (int(vecs[tfi]) > 1 or _sumfact[tfi] is not None)

    def _seeded_element_residual(seeded, tfi, per, loc, w):
        """``r = ∂/∂s Σ_q w_q I(s)`` for the seeded pieces, or ``None`` if one of them does not reduce to a
        real scalar per quadrature point (the per-DOF path then takes every piece, and raises as before)."""
        from .fem_utils import _field_slot_or_none

        base = per[tfi]
        if any(_field_slot_or_none(loc, t) != tfi for _rw, tests in seeded for t in tests):
            return None  # a test basis other than this group's field: not this kernel's layout
        slot = len(per)
        index = {**loc["field_index"], _SEED_KEY: slot}

        def total(s):
            fd = _CellFieldData({**base, "cell_sol": s}, getattr(base, "_hess_fn", None))
            loc2 = {**loc, "fields": list(per) + [fd], "field_index": index}
            acc = 0.0
            for rewritten, _tests in seeded:
                val = _eval_integrand(domain, rewritten, loc2)
                if jnp.iscomplexobj(val) or jnp.ndim(val) == 0 or val.shape[0] != w.shape[0] or val.size != w.shape[0]:
                    raise _NotSeedable
                acc = acc + jnp.sum(val.reshape(-1) * w)
            return acc

        s0 = jnp.zeros(jnp.shape(base["cell_sol"]), jnp.result_type(base["cell_sol"], w))
        try:
            return jax.grad(total)(s0).reshape(-1)
        except _NotSeedable:
            return None

    def _vol_elem_C(
        c, local_all, coeff, tfi, rnames, t=0.0, args=None, pts=None, cells=None, cells_f=None, *, full=False
    ):  # fmt: skip
        """``(Cr, factors)``: one volume term's per-point bilinear coefficients on cell ``c`` in REFERENCE
        coordinates, ``Cr[comp, q, a, b]`` (trial slot ``a`` against test slot ``b``, slot 0 the value, ``1 + i``
        the derivative along ``ξ_i``; the quadrature weight and ``|det J|`` included), and the field's tensor
        factors. ``full=True``: every component pair, ``Cr[trial comp, test comp, q, a, b]``. ``None`` where the
        term is not read this way. See :func:`_vol_elem_diag`."""
        cell_sols = _split_cell_local(local_all)
        per, loc, w = _vol_loc(c, cell_sols, local_all.dtype, tfi, rnames, t, args, pts, cells, cells_f)
        base = per[tfi]
        if base.get("sumfact") is None or base.get("cell_sol") is None:
            return None
        from .fem_utils import _field_slot_or_none

        pieces = tuple(coeff) if isinstance(coeff, _FusedVolumeTerms) else (coeff,)
        seeds = [_seeded_piece(pc) for pc in pieces]
        if any(sd is None for sd in seeds) or any(
            _field_slot_or_none(loc, tt) != tfi for _rw, tests in seeds for tt in tests
        ):
            return None
        factors, Kq = base["sumfact"]
        cs = base["cell_sol"]
        dtype = jnp.result_type(cs, w)
        X0 = (jnp.asarray(factors.values(cs), dtype), jnp.asarray(factors.grads(cs, Kq), dtype))
        Y0 = (jnp.zeros_like(X0[0]), jnp.zeros_like(X0[1]))
        n_q, vec, dim = X0[1].shape
        slot = len(per)
        index = {**loc["field_index"], _SEED_KEY: slot}
        dummy = jnp.zeros(jnp.shape(cs), dtype)
        hess = getattr(base, "_hess_fn", None)

        def total(X, Y):
            trial = _CellFieldData({**base, "cell_sol": dummy, "sumfact": (_PointData(*X), Kq)}, hess)
            test = _CellFieldData({**base, "cell_sol": dummy, "sumfact": (_PointData(*Y), Kq)}, hess)
            fields_ = list(per)
            fields_[tfi] = trial
            loc2 = {**loc, "fields": fields_ + [test], "field_index": index}
            acc = 0.0
            for rewritten, _tests in seeds:
                val = _eval_integrand(domain, rewritten, loc2)
                if jnp.iscomplexobj(val) or jnp.ndim(val) == 0 or val.size != w.shape[0]:
                    raise _NotSeedable
                acc = acc + jnp.sum(val.reshape(-1) * w)
            return acc

        grad_Y = jax.grad(total, argnums=1)

        def column(dX):  # ∂²(Σ_q w_q I_q)/∂X∂Y along the trial tangent dX: (dV, dH)
            return jax.jvp(lambda X: grad_Y(X, Y0), (X0,), (dX,))[1]

        try:
            # one tangent per (component, value-or-gradient-direction): (vec * (1 + dim)) of them
            eye = jnp.eye(vec * (1 + dim), dtype=dtype).reshape(vec * (1 + dim), vec, 1 + dim)
            dU = jnp.broadcast_to(eye[:, None, :, 0], (eye.shape[0], n_q, vec))
            dG = jnp.broadcast_to(eye[:, None, :, 1:], (eye.shape[0], n_q, vec, dim))
            dV, dH = jax.vmap(column)((dU, dG))  # (T, n_q, vec), (T, n_q, vec, dim)
        except _NotSeedable:
            return None
        # C[trial comp k, test comp l, q, a, b]: trial slot a (value, ∂/∂x_d) against test slot b
        Ct = jnp.concatenate([dV[..., None], dH], axis=-1).reshape(vec, 1 + dim, n_q, vec, 1 + dim)
        C = jnp.transpose(Ct, (0, 3, 2, 1, 4))  # (vec, vec, n_q, 1+dim trial, 1+dim test)
        if not full:
            C = jnp.stack([C[k, k] for k in range(vec)])  # (vec, n_q, 1+dim, 1+dim): same component only
        # to reference coordinates: the physical gradient is ∂u/∂ξ · K (K = J⁻¹ per point)
        K = jnp.broadcast_to(factors.per_point(Kq)[:, 0], (n_q,) + tuple(jnp.shape(factors.per_point(Kq))[-2:]))
        tdim = int(K.shape[-2])
        T = jnp.zeros((n_q, 1 + tdim, 1 + dim), dtype).at[:, 0, 0].set(1.0).at[:, 1:, 1:].set(K)
        sub = "...qef" if full else "kqef"
        out = "...qab" if full else "kqab"
        return jnp.einsum(f"qae,{sub},qbf->{out}", T, C, T, precision=jax.lax.Precision.HIGHEST), factors

    def _vol_cell_sem(
        c, local_all, coeff, tfi, rnames, t, args, pts, cells, cells_f, mask_cell, phi_local
    ):  # fmt: skip
        """One volume term's contribution to the spectral-element preconditioners on cell ``c``, or ``None``:

        - ``(vec, 1 + tdim)`` separable coefficients, ``Σ_q Cr[k, k, q, a, a]`` (the reference cell's volume is 1, so
          this is the cell mean of the value and the axis-``a`` slot, ``|det J|`` and the metric included). An
          axis-aligned affine cell with a constant coefficient is exactly ``Σ_a c_a (M⊗..K..⊗M) + c_0 M⊗..⊗M`` in
          these numbers;
        - ``(n_v·vec, n_v·vec)`` the cell's block of the Q1 Galerkin coarse operator ``P̂ᵀ A P̂``, ``P̂ = mask · P``:
          the masked vertex functions (``phi_local`` ``(n_dof, n_v)`` at the element's nodes, ``mask_cell``
          ``(n_dof, vec)``) evaluated at the quadrature points by the tensor factors, against ``Cr``. Exact for this
          term (the coarse functions are in the fine space, and the rule is the fine one).

        See ``jno/utils/solver/sem_precond.py``."""
        got = _vol_elem_C(c, local_all, coeff, tfi, rnames, t, args, pts, cells, cells_f, full=True)
        if got is None:
            return None
        Cr, factors = got  # (vec, vec, n_q, 1 + tdim, 1 + tdim)
        vec, n_v = int(Cr.shape[0]), int(phi_local.shape[1])
        coeffs = jnp.stack(
            [jnp.stack([Cr[k, k, :, a, a].sum() for a in range(Cr.shape[-1])]) for k in range(vec)]
        )  # fmt: skip
        F = (phi_local[:, :, None] * mask_cell[:, None, :]).astype(Cr.dtype).reshape(phi_local.shape[0], n_v * vec)
        psi = jnp.concatenate([factors.values(F)[..., None], factors.ref_grads(F)], axis=-1).reshape(
            -1, n_v, vec, Cr.shape[-1]
        )  # (n_q, n_v, comp, slot): function (j, comp) lives in comp only
        Ce = jnp.einsum("klqab,qjka,qilb->iljk", Cr, psi, psi, precision=jax.lax.Precision.HIGHEST)
        return coeffs, Ce.reshape(n_v * vec, n_v * vec)

    def _vol_elem_diag(c, local_all, coeff, tfi, rnames, t=0.0, args=None, pts=None, cells=None, cells_f=None):
        """The diagonal of one volume term's own-field element block on cell ``c``, ``(n_test,)``, by sum
        factorisation; ``None`` where it does not apply (no tensor factors, a term that is not seeded).

        A weak term is, per quadrature point, a bilinear form in the trial field's value and gradient there and the
        test function's: ``I_q = X_q^T C_q Y_q`` (for a nonlinear term, its linearisation at the state). The
        diagonal entry of node ``n`` is ``Σ_q w_q ψ_n(q)^T C_q ψ_n(q)`` with ``ψ_n = (φ_n, ∇φ_n)``. ``C_q`` is
        read off the integrand itself, ``(1 + dim)·vec`` forward-over-reverse passes of the POINTWISE integrand with
        the field's point data put in directly. In reference coordinates every product ``ψ_a ψ_b`` is a product of
        1-D tables per axis (``B∘B``, ``B∘D``, ``D∘D``), so the sum over the points is one contraction per axis per
        pair: ``O((1 + d)² k^(d+1))`` per cell, where differentiating the element residual for every local DOF
        costs ``O(k^(2d+1))`` (measured at Q8, 2M DOFs: most of a matrix-free build). A term that reads the field
        some other way (a second derivative) is caught by the caller, which checks this against that exact pass."""
        got = _vol_elem_C(c, local_all, coeff, tfi, rnames, t, args, pts, cells, cells_f)
        if got is None:
            return None
        Cr, factors = got
        vec, tdim, dtype = int(Cr.shape[0]), int(Cr.shape[-1]) - 1, Cr.dtype
        B, D = factors.B, factors.D

        def table(slot_, axis):
            return D[axis] if slot_ == axis + 1 else B[axis]

        def lex_points(flat):  # (n_q,) in the rule's order -> the lexicographic point tensor
            if factors.quad is not None:
                flat = jnp.zeros_like(flat).at[jnp.asarray(factors.quad)].set(flat)
            return flat.reshape(factors.m)

        out = []
        for k in range(vec):
            acc = 0.0
            for a in range(1 + tdim):
                for b in range(1 + tdim):
                    Tq = lex_points(Cr[k, :, a, b])
                    for axis in range(tdim):
                        F = jnp.asarray(table(a, axis) * table(b, axis), dtype)  # (m, p)
                        Tq = factors._along(F.T, Tq, axis)
                    acc = acc + Tq
            out.append(jnp.zeros((int(np.prod(factors.p)),), dtype).at[jnp.asarray(factors.dof)].set(acc.reshape(-1)))
        return jnp.stack(out, axis=-1).reshape(-1)  # node-major, as the test DOFs are laid out

    def _vol_readout_loc(c, local_all, t=0.0, args=None, pts=None, rnames=()):
        """The per-cell ``loc`` a TEST-FREE volume expression is evaluated in, plus the geometric measure
        ``meas`` at the quadrature points.

        Shared by the two things that consume a test-free formula: the state readout, which *evaluates* it
        per quadrature point, and the functional, which *integrates* it. Everything up to that final
        reduction is identical -- and identical to :func:`_vol_elem_res` bar the test field -- so one
        builder is what stops the three drifting apart.

        ``pts`` is the coordinate-parameter-scattered geometry (``None`` -> static mesh); pass it and
        ``∂/∂X`` flows through ``|det J|``. ``rnames`` are the region masks restricting a sub-domain
        integral, exactly as in :func:`_vol_elem_res`."""
        cell_sols = _split_cell_local(local_all)
        per, xq, meas, _J = _cell_fields(c, cell_sols, pts_j if pts is None else pts)
        h_qp, G_qp = _cell_geometry_symbols(meas, _J)
        loc = {
            "physical_quad_points": xq,
            "fields": per,
            "field_index": field_index,
            "tag": "fem_gauss",
            "surface": False,
            "domain_context": {**ctx, "cell_size": h_qp, "cell_metric": G_qp},
            "temporal_tags": temporal_tags,
            "runtime_parameter_tags": runtime_parameter_tags,
            "vector_parameter_tags": vector_parameter_tags,
            "region_mask_names": rnames,
            "volume_vars": _runtime_vals(c, t, args, local_all.dtype) + tuple(_region_mask_array(r)[c] for r in rnames),
            "trial_value_shape": fields[0]["value_shape"],
            "trial_vec": vecs[0],
        }
        if _uses_cellwise:
            # |K| is their sum, so `jno.np.cellwise` divides by the true cell measure.
            loc["quad_weights"] = qw_shared * meas
        if _field_param_names:
            loc["shape_vals"] = _p1_shape_vals
        _nt = neural_local_table(_neural, args)
        if _nt is not None:
            loc["neural_coefficients"] = _nt
        if _frozen_gathered:
            loc["frozen_fields"] = {fid: g[c] for fid, g in _frozen_gathered.items()}
        if history_specs and args is not None:
            hbuf = args.get("__history__") if isinstance(args, dict) else None
            if hbuf:
                loc["qp_history"] = {k: hbuf[k][c] for k in history_specs if k in hbuf}
        _add_loadpath_fields(loc, c, args)  # per-step load-path field slices -> loc["frozen_fields"]
        return loc, meas

    def _vol_elem_readout(c, local_all, formula, t=0.0, args=None, pts=None):
        """Per-quadrature-point VALUE of an evolution formula on cell ``c`` -> ``(n_quad, *value_shape)``.

        The formula carries NO test function, so it is *evaluated* at the quad points rather than
        integrated -- this is the internal-state update the load-step march applies after each solve.
        Reverse-mode differentiable in ``local_all`` (the solved DOFs) and the history buffers. ``pts``
        is the moved geometry under coordinate parameters (the caller scatters it once per call)."""
        loc, _meas = _vol_readout_loc(c, local_all, t, args, pts)
        return _eval_integrand(domain, formula, {**loc, "__state_readout__": True})

    def _vol_elem_functional(c, local_all, formula, rnames=(), t=0.0, args=None, pts=None):
        """``∫_K F dΩ`` over cell ``c`` -> ``(1,)``, for a test-free ``formula``.

        The same integration the residual performs, minus the test function: with no test index the
        integrand is one value per quadrature point, so ``_integrate_term`` contracts it against
        ``w · |det J|`` to a single number per cell rather than an element block. Differentiable in the
        solved DOFs, in the runtime parameters, and -- once ``pts`` is threaded -- in the mesh."""
        loc, meas = _vol_readout_loc(c, local_all, t, args, pts, rnames)
        return _integrate_term(domain, formula, loc, qw_shared * meas)

    def state_readout(u_flat, t=0.0, args=None):
        """Advance every buffered state one load step: evaluate each key's readout formula at the
        quadrature points, given the just-solved ``u_flat`` and the current history buffers (on
        ``args['__history__']``). Returns ``{history_key: (n_cells, n_quad, *value_shape)}`` — the value
        that becomes each state's ``.i(-1)`` at the NEXT step. The load-step march rolls these into the
        depth buffers.

        A state declared ``state.evolves(f, region=...)`` is advanced only on that region's cells; on the
        rest its next value is the value it already has, read straight back out of slot 0 of the incoming
        buffer. Freezing rather than zeroing is what lets a zero-initialised plastic strain leave the
        unrestricted region elastic without a second constitutive branch, and it keeps the formula from
        ever being evaluated on cells carrying another material's constants."""
        args = _derived_args(u_flat, args)  # an `.evolves` formula may read a jno.derived field
        local_all = u_flat[cell_all_dofs]  # (n_cell, n_local_all)
        out: Dict[Any, Any] = {}
        for key, formula in readout_formulas.items():
            if key not in history_specs:  # VOLUME states only; surface states advance in surface_state_readout
                continue
            # Chunked exactly like the residual/jacobian element maps -- a plain ``jax.vmap`` leaves the
            # batched intermediate uncapped, and a coupled form gathers every field's DOFs into one
            # ``local_all`` row, so the readout's per-cell working set grows with the field count. It also
            # runs inside the march's differentiated scan, so those intermediates are retained for the
            # backward pass. One test-DOF's worth of cost per cell is the honest proxy: the readout carries
            # no test function, so there is no element block -- only the per-quadrature-point value.
            # a moving mesh (coordinate parameters): the state is read where the quad points now are
            _pts_ro = _apply_coord_params(pts_j, args) if _coord_specs else None
            nxt = _elem_map(
                lambda c, la, _f=formula, _p=_pts_ro: _vol_elem_readout(c, la, _f, t, args, _p),
                (jnp.arange(n_cells), local_all),
                _cell_chunk(n_cells, 1, cell_all_dofs.shape[1]),
            )
            _mask = readout_masks.get(key)
            if _mask is not None:
                hb = (args or {}).get("__history__") if isinstance(args, dict) else None
                prev = None if hb is None else hb.get(key)
                if prev is not None:
                    # slot 0 IS this state's `.i(-1)` (see `_roll_buffer`), so writing it back leaves the
                    # cell exactly where it was -- bit-identical, not merely close.
                    keep = jnp.asarray(prev)[:, :, 0, ...]
                    m = jnp.asarray(_mask).reshape((-1,) + (1,) * (nxt.ndim - 1))
                    nxt = jnp.where(m, nxt, keep)
            out[key] = nxt
        return out

    # Which entries of a gap table a re-pairing may replace. `faces` (which facets are secondary),
    # `field` and `secondary` are properties of the DECLARATION and never move; everything else is the
    # pairing itself -- which main nodes each quadrature point reads, with what weights, at what initial
    # separation -- and that is exactly what `fem.solve(contact=...)` recomputes from the deformed
    # configuration. Threading the values (rather than rebuilding the operator) keeps the shapes fixed,
    # so a re-paired round reuses the compiled residual instead of retracing it.
    _GAP_REPAIRED = ("ids", "w", "ids_full", "w_full", "g0_full")

    def _gap_tb(key, args=None):
        """A gap's tables, with any re-paired values from ``args["__gap_tables__"]`` taking precedence."""
        tb = _gap_tables[key]
        live = args.get("__gap_tables__") if isinstance(args, dict) else None
        upd = (live or {}).get(key)
        return {**tb, **upd} if upd else tb

    def _gap_gather(u_flat, key, args=None):
        """``u_m . Phi`` at every secondary-face quadrature point: ``(n_secondary_faces, n_q, vec)``.

        Done GLOBALLY, outside the per-face vmap, because the main nodes live on the other body's
        cells -- they are not in the secondary face's parent-cell DOF slice. A plain weighted gather, so
        ``jax.linearize`` (the default JFNK path) picks up the main coupling in the tangent exactly,
        with no assembled Jacobian block needed. (The ASSEMBLED tangent builds its own explicit
        nonlocal blocks from these same tables -- see the gap emission in `_make_jacobian`.)
        """
        tb = _gap_tb(key, args)
        fidx, vt = tb["field"], vecs[tb["field"]]
        dofs = offs[fidx] + tb["ids"][..., None] * vt + jnp.arange(vt)  # (n_s, n_q, k, vec)

        def _full(a):
            # Scattered up to ALL boundary faces so a region's slice is a plain index -- the gap's own face
            # list and a term's ``surface_work`` face list are built separately, and assuming they agree in
            # order would be exactly the kind of silent mismatch this file keeps warning about.
            return jnp.zeros((conn.n_bfaces,) + a.shape[1:], a.dtype).at[tb["faces"]].set(a)

        live = isinstance(args, dict) and key in (args.get("__gap_tables__") or {})
        cons = _gap_cons.get(key) if live else None
        if cons is None:
            return (_full(jnp.einsum("sqk,sqkv->sqv", tb["w"], u_flat[dofs])),)
        # CONSISTENT: a re-paired table fixes WHICH main facet each point reads; where on that facet is the
        # closest point to the deformed secondary point, as a function of the state. With the weights frozen
        # instead, the converged state is the same (it is a fixed point of the search) but the gap's
        # derivative missed the sliding term, `n . t_m d(xi)/du`, which is as large as the secondary normal
        # is tilted against the main surface: Newton's tangent and every gradient through a contact march
        # were wrong by it. Inactive slots (nothing in range) stay inactive.
        nn = cons["X"].shape[0]
        ud = u_flat[offs[fidx] : offs[fidx] + nn * vt].reshape(nn, vt)[:, :dim]
        act = jnp.sum(tb["w"], axis=-1) > 0.0
        um, d0, w = _cons_point(key, ud[cons["sd"]], u_flat[dofs], cons["Xq"], cons["Nq"], tb["ids"], act)
        return (_full(um), _full(d0), _full(w))

    def _cons_point(key, us, Um, Xq, Nq, ids, act):
        """The consistent gap's ``(u_m . Phi, Phi(X) - X_q, Phi)`` at each secondary quadrature point, from
        the secondary parent cell's nodal displacements ``us`` (``(..., n_loc, dim)``) and the paired main
        facet's nodal values ``Um`` (``(..., n_q, k, vec)``). ONE function for the residual (batched over the
        faces) and the assembled tangent (per face, differentiated in ``us`` and ``Um``), so the two
        linearize the same gap."""
        from .contact_search import closest_point_weights

        cons = _gap_cons[key]
        X = cons["X"]
        xq = Xq + jnp.einsum("...qa,...ad->...qd", Nq, us)  # deformed secondary point
        nv = 2 if dim == 2 else 3
        w = closest_point_weights(xq, X[ids[..., :nv]] + Um[..., :nv, :dim], cons["k"]).astype(Um.dtype)
        w = jnp.where(act[..., None], w, 0.0)  # an inactive slot (nothing in range) stays inactive
        um = jnp.einsum("...qk,...qkv->...qv", w, Um)
        d0 = jnp.einsum("...qk,...qkd->...qd", w, X[ids]) - Xq  # reference offset Phi(X) - X_q
        return um, d0, w

    def _cons_inputs(key, fids, u_flat, args):
        """Per-face inputs of :func:`_cons_point` for the boundary faces ``fids``, for the assembled
        tangent: ``(Um, Xq, Nq, ids, act)``, each with a leading face axis."""
        tb = _gap_tb(key, args)
        cons, fidx = _gap_cons[key], tb["field"]
        vt = vecs[fidx]
        full = lambda a: jnp.zeros((conn.n_bfaces,) + a.shape[1:], a.dtype).at[tb["faces"]].set(a)[fids]  # noqa: E731
        ids = tb["ids_full"][fids]
        Um = u_flat[offs[fidx] + ids[..., None] * vt + jnp.arange(vt)]
        return Um, full(cons["Xq"]), full(cons["Nq"]), ids, jnp.sum(tb["w_full"][fids], axis=-1) > 0.0

    def _gaps_in(expr, region):
        """Gap keys whose SECONDARY face is ``region`` and which ``expr`` actually reads.

        A plain Neumann load on the secondary face is an *external* force and must not be mirrored onto
        the main body -- only a traction written in terms of the gap is an interface traction.
        """
        from ...trace import Variable
        from .solver_helper import iter_children

        def _refs(node, tag):
            if isinstance(node, Variable) and getattr(node, "tag", None) == tag:
                return True
            return any(_refs(c, tag) for c in iter_children(node) or ())

        # A form may read the interface through the gap, the slide, or both -- all three must engage
        # the same table, so match either symbol's tag.
        return [
            k
            for k, tb in _gap_tables.items()
            if tb["secondary"] == region and (_refs(expr, k) or _refs(expr, "slide_" + tb["secondary"]))
        ]

    def _contact_reaction(R, keys, fids, lv, gslice, bcoeff, btfi, region, t, args, pts_dyn, normals_dyn):
        """Add the equal-and-opposite interface traction to the MAIN body's DOFs.

        The secondary face carries ``R_a = sum_q w_q tau_q . N_a(x_q)``. The main's share is the same
        integrand tested against its projected trace, so it is ``-sum_q w_q tau_q . Phi_b(x_q)`` with
        ``Phi`` the mortar weights the gap already built. Testing against ``eye(n_q)`` returns the
        weighted traction ``w_q tau_q`` per quadrature point, which is what the scatter needs: the
        contributing main node varies *with the quadrature point* (a secondary facet may overlap several
        main facets), so this is a per-``(q, b)`` scatter and not a nodal shape-table contraction.

        Without this the main body feels nothing -- contact against a rigid obstacle, and a two-body
        problem that violates Newton's third law. See ``plans/contact-main-reaction.md``.
        """
        n_q = int(np.asarray(face_tables_per_field[btfi][4]).shape[0])
        tau = _elem_map(
            lambda fi, la, gp: _surf_elem_res(
                fi, la, bcoeff, btfi, region, t, args, pts_dyn, normals_dyn, gp, test_vals=jnp.eye(n_q, dtype=lv.dtype)
            ),
            (fids, lv, gslice),
            _cell_chunk(int(fids.shape[0]), n_q * vecs[btfi], cell_all_dofs.shape[1]),
        )
        for k in keys:
            tb = _gap_tb(k, args)
            fidx, vt = tb["field"], vecs[tb["field"]]
            if fidx != btfi:
                raise NotImplementedError(
                    f"u.gap({tb['secondary']!r}): the traction term tests a different field than the gap's "
                    f"({fields[btfi]['name']!r} vs {fields[fidx]['name']!r}). The reaction on the main "
                    "body is only defined for a traction tested against the contacting field."
                )
            tau_f = tau.reshape(tau.shape[0], n_q, vt)
            # the consistent gap's live weights when it has them: the reaction must use the gap's own Phi
            w_f = gslice[k][3] if len(gslice[k]) > 2 else tb["w_full"][fids]  # (n_face, n_q, k)
            ids_f = tb["ids_full"][fids]
            dofs = offs[fidx] + ids_f[..., None] * vt + jnp.arange(vt)  # (n_face, n_q, k, vec)
            R = R.at[dofs.reshape(-1)].add(-jnp.einsum("fqk,fqv->fqkv", w_f, tau_f).reshape(-1))
        return R

    def _gap_slices(region, fids, gap_um, args=None):
        """``{key: (g0, u_m)}`` for every gap whose SECONDARY face is this region, aligned with ``fids``;
        ``(g0, u_m, d0, w)`` for a consistent (re-paired) one -- see :func:`_gap_gather`."""
        return {
            k: (_gap_tb(k, args)["g0_full"][fids],) + tuple(a[fids] for a in gap_um[k])
            for k in _gap_tables
            if _gap_tables[k]["secondary"] == region
        } or None

    def _pack_gaps(loc, per_f, n_vec, gaps):
        """Write each contact gap's per-quadrature-point value into ``loc["domain_context"]``.

        Two symbols, ONE packed relative displacement ``D = u_s - u_m . Phi``:
        ``u.gap`` -> ``g = g0 - n . D`` (scalar), ``u.slide`` -> ``s = D - (n . D) n`` (vector, global
        frame). Splitting the computation would let the normal and tangential reads disagree about the
        geometry; sharing it makes that impossible.

        Shared by the residual and by the surface-state readout, so an augmented-Lagrangian update
        ``lam.evolves(max(0, lam.i(-1) - c*g))`` -- or a friction slip update -- sees exactly the values
        the traction term saw. If the two drifted apart the state would converge to the wrong traction,
        and nothing would report it.
        """
        for _k, (_g0_f, _um_f, *_cons) in (gaps or {}).items():
            _gfi = _gap_tables[_k]["field"]
            _us = per_f[_gfi]["shape_vals"] @ per_f[_gfi]["cell_sol"]  # (n_q, vec)
            _jump = _us.reshape(_us.shape[0], -1) - _um_f.reshape(_um_f.shape[0], -1)
            # Explicit shape check: `jnp.einsum("d,qd->q", n, jump)` silently BROADCASTS a size-1
            # component axis, so a scalar field would contract to `sum(n) * jump` -- right only when the
            # normal happens to sum to 1, wrong on any tilted interface, and never an error.
            if _jump.shape[1] != n_vec.shape[-1]:
                raise ValueError(
                    f"u.gap: the field has {_jump.shape[1]} component(s) but the interface normal has "
                    f"{n_vec.shape[-1]}. A normal gap needs a vector field with one component per "
                    "dimension -- use d.unknown.vector(dim)."
                )
            # `n_vec` is (dim,) on a straight facet and (n_q, dim) on a curved one; `atleast_2d`
            # makes both broadcast against `_jump` (n_q, vec) without a shape branch.
            _nrm2 = jnp.atleast_2d(n_vec)
            _jn = (_jump * _nrm2).sum(axis=1)  # n . D, the normal component of the relative displacement
            if _cons:
                # consistent gap: g0 = n . (Phi(X) - X_q) at the CURRENT closest point, contracted with the
                # normal this residual uses, so g = n . (Phi(x) - x_q) exactly; inactive slots keep OPEN_GAP
                _g0_f = jnp.where(_g0_f < 0.5 * OPEN_GAP, (_cons[0] * _nrm2).sum(axis=-1), _g0_f)
            # `(n_q, 1)`, a per-point SCALAR: the gap Variable is declared `dim=[0, 1]`, and the evaluator
            # slices that off the LAST axis. Stored as `(n_q,)` the slice took the first quadrature point,
            # so every face read its first point's gap at all of its points -- silently: a face half in
            # contact was all open or all closed by where its first point sat (on main since the gap landed).
            loc["domain_context"][_k] = (_g0_f - _jn)[:, None]
            # `u.slide` is the SAME relative displacement read tangentially -- one packed quantity, two
            # reads, so the normal and tangential parts cannot disagree about the geometry. Only for a
            # slide the form actually declared: see `_declared_slides` above for why not unconditionally.
            _sk = "slide_" + _gap_tables[_k]["secondary"]
            if _sk in _declared_slides:
                loc["domain_context"][_sk] = _jump - _jn[:, None] * _nrm2

    def _facet_geometry(c, k, pts_src, cells=None, cells_f=None):
        """``(J, K, xq)`` for facet ``k`` of cell ``c`` -- one per quadrature point when the cell's
        map is not affine.

        A simplex cell has a single Jacobian, formed from its edge vectors. A tensor-product cell
        does not: its map is bi/trilinear, so J is evaluated the same way the volume path evaluates
        it, by contracting the GEOMETRY basis gradients (tabulated here at the facet's quadrature
        points) against the cell's vertices. The geometry connectivity is the assembly one, which is
        in basix vertex order -- the same array the basis was tabulated against.
        """
        if _tensor_product:
            gverts = pts_src[(cells_f_j if cells_f is None else cells_f)[_geom_field][c]]  # (n_geom, dim), basix order
            _, fd_g, _, _, _ = face_tables_per_field[_geom_field]
            Jq = jnp.einsum("ad,qan->qdn", gverts, fd_g[k])  # (n_q, dim, dim)
            xq = face_tables_per_field[_geom_field][0][k] @ gverts  # (n_q, dim): x = sum_a N_a x_a
            return Jq, small_inv(Jq), xq
        verts = pts_src[(cells_j if cells is None else cells)[c]]
        Jc = jnp.stack([verts[i + 1] - verts[0] for i in range(dim)], axis=1)  # (dim, dim)
        return Jc, small_inv(Jc), None  # xq is formed by the caller from its own facet points

    def _surf_elem_res(
        fi,
        local_all,
        bcoeff,
        btfi,
        region,
        t=0.0,
        args=None,
        pts=None,
        normals=None,
        gaps=None,
        test_vals=None,
        cells=None,
        cells_f=None,
        parent=None,
        lface=None,
    ):
        """Element residual of one surface term on boundary face ``fi`` as a function of the parent
        cell's gathered all-field local DOFs ``local_all`` -> ``(n_test_dofs_btfi,)``. ``pts`` / ``normals``
        are the coordinate-parameter-scattered geometry and its facet normals (``None`` -> static mesh).

        ``test_vals`` substitutes the test field's shape table (the trial values keep the real one). The
        contact reaction passes ``eye(n_q)``, which makes the return the per-quadrature-point weighted
        traction ``w_q * tau_q`` instead of a nodal residual -- see :func:`_contact_reaction`."""
        # A reconnection renumbers cells, so BOTH the parent element of this face and which local edge
        # of it the face is move -- with every shape unchanged. Read them from the runtime bundle when
        # there is one; `None` keeps the baked arrays, i.e. bit-identical to before.
        c = (parent_j if parent is None else parent)[fi]
        k = (lface_j if lface is None else lface)[fi]
        n_vec = (normals_j if normals is None else normals)[fi]  # (dim,) outward unit normal
        cell_sols = _split_cell_local(local_all)
        _pts_src = pts_j if pts is None else pts
        verts = _pts_src[(cells_j if cells is None else cells)[c]]
        J, K, _xq_tp = _facet_geometry(c, k, _pts_src, cells, cells_f)
        if _curved_facet:
            # A hexahedron's facet is a bilinear SURFACE: its normal turns across the facet, so one
            # frozen vector per facet is not enough. Nanson's formula gives it at each quadrature
            # point from the same physical tangents the area element already forms. Straight facets
            # (simplices, and a quad's edges) keep the per-facet vector -- it is exact there, and
            # leaving its shape alone keeps every existing consumer untouched.
            n_vec = _facet_nanson_normal(J, face_tables_per_field[btfi][3][k], _facet_sign_j[fi])

        # All-field surface data (needed for coupled Robin terms).
        per_f = []
        for i in range(len(fields)):
            fp_i, fd_i, _, _, _ = face_tables_per_field[i]
            _phi_i = fp_i[k]
            _dphi_i = jnp.einsum(_GSPEC(K), fd_i[k], K)
            if _cblk[i] > 1:
                # The SAME enrichment the volume path applies in `_cell_fields`, on the facet's own
                # quadrature points. Without it a surface term emits `n_local` test rows while the
                # assembler's static pattern has already allocated `n_local * blk` of them, and the
                # mismatch surfaces far away as a broadcast error inside the Jacobian's scatter.
                # A traction is the common case, so `space="cover"` was unusable with any applied
                # load -- volume terms and Dirichlet conditions alone happened to avoid it.
                _cn = cells_j[c]
                _, _, _qp_i, _, _ = face_tables_per_field[i]
                _xq_i = _xq_tp if _xq_tp is not None else verts[0] + _qp_i[k] @ J.T
                _phi_i, _dphi_i = expand_cover(_phi_i, _dphi_i, _xq_i, _pts_src[_cn], _cover_scale_j[_cn])
            per_f.append(
                {
                    "shape_vals": _phi_i,
                    "shape_grads": _dphi_i,
                    "cell_sol": cell_sols[i],
                    "space": "Lagrange",
                }
            )

        _, _, fp_qp, fp_tangs, face_w = face_tables_per_field[btfi]
        jac_f = _facet_area_element(J, fp_tangs[k])  # physical edge length (2D) / face area (3D)
        xq_f = _xq_tp if _xq_tp is not None else verts[0] + fp_qp[k] @ J.T  # (n_q, dim)
        loc = {
            "physical_quad_points": xq_f,
            "fields": per_f,
            "field_index": field_index,
            "tag": f"gauss_{region}",
            "surface": True,
            "domain_context": {**ctx, f"n_{region}": n_vec},
            "temporal_tags": temporal_tags,
            "runtime_parameter_tags": runtime_parameter_tags,
            "vector_parameter_tags": vector_parameter_tags,
            "region_mask_names": (),
            "volume_vars": _runtime_vals(c, t, args, local_all.dtype),
            # This face's 0/1 value for every tag the boundary terms reference, so `TagMask` resolves
            # to a scalar here exactly as `RegionMask` does per cell. `fi` is the global face id.
            "tag_masks": {_t: _arr[fi] for _t, _arr in _tag_mask_arrays.items()},
            "trial_value_shape": fields[btfi]["value_shape"],
            "trial_vec": vecs[btfi],
        }
        # Contact gap g = g0 - n . (u_s - u_m . Phi) at this face's quadrature points. ``gaps`` carries
        # this face's frozen g0 and its already-gathered main values -- see :func:`_gap_gather`.
        _pack_gaps(loc, per_f, n_vec, gaps)
        if test_vals is not None:
            loc["test_shape_vals"] = {btfi: test_vals}
        if _field_param_names:
            loc["shape_vals"] = _p1_face_phi[k]  # P1 at this facet's quadrature points
        _nt = neural_local_table(_neural, args)
        if _nt is not None:
            loc["neural_coefficients"] = _nt
        if _frozen_gathered:  # known-field (ui.freeze) per-cell nodal slices for the parent cell
            loc["frozen_fields"] = {fid: g[c] for fid, g in _frozen_gathered.items()}
        # Per-step fields (load path, previous state, mesh velocity) on the parent cell, as in the volume.
        # Without this a surface term reading one raised: the channel reached volume kernels only.
        _add_loadpath_fields(loc, c, args)
        if surface_history_specs and args is not None:
            # This face's per-quad-point surface-history slice (n_quad_surf, depth, *shape), gathered from
            # the buffers on ``args`` by the global boundary-face id -- a per-face constant, so ``jacfwd``
            # treats it as frozen (the tangent is ``∂t_fric/∂u`` with the slip history held, exactly like
            # the volume return map holds the plastic strain).
            sbuf = args.get("__surface_history__") if isinstance(args, dict) else None
            if sbuf:
                loc["qp_history"] = {k: sbuf[k][fi] for k in surface_history_specs if k in sbuf}
        # The test function as a seeded field, under the SAME rule as the volume path (`_vol_elem_res`):
        # carried as extra basis axes, a test-derived scalar cannot meet a constant tensor --
        # `tr(eps(phi)) * I` in a Nitsche term's `n . sigma(eps(phi)) . n` raised a broadcast error here
        # while the same expression assembles in a volume term. Not when `test_vals` replaces the test
        # table: the contact reaction reads a per-quadrature-point layout from it, not a nodal residual.
        if test_vals is None and _seeding_pays(btfi):
            seed = _seeded_piece(bcoeff)
            if seed is not None:
                out = _seeded_element_residual([seed], btfi, per_f, loc, face_w * jac_f)
                if out is not None:
                    return out
        return _integrate_term(domain, bcoeff, loc, face_w * jac_f)

    def _surf_readout_loc(fi, local_all, region, t=0.0, args=None, pts=None, normals=None, gaps=None):
        """The per-face ``loc`` a TEST-FREE surface expression is evaluated in, plus the facet quadrature
        weights ``w · |dS|``.

        The surface twin of :func:`_vol_readout_loc`, and the same ``loc`` :func:`_surf_elem_res` builds bar
        the test field: fields restricted to the facet, the outward normal, per-face surface history.
        ``pts`` / ``normals`` are the coordinate-parameter-scattered geometry (``None`` -> static mesh), so a
        functional over a moving boundary differentiates in the mesh."""
        c = parent_j[fi]
        k = lface_j[fi]
        n_vec = (normals_j if normals is None else normals)[fi]
        cell_sols = _split_cell_local(local_all)
        _pts_src = pts_j if pts is None else pts
        verts = _pts_src[cells_j[c]]
        J, Kmat, _xq_tp = _facet_geometry(c, k, _pts_src)
        if _curved_facet:
            # Matches _surf_elem_res: a bilinear facet's normal turns across it, so the frozen per-facet
            # vector is wrong there. Straight facets keep it, where it is exact.
            n_vec = _facet_nanson_normal(J, face_tables_per_field[0][3][k], _facet_sign_j[fi])
        per_f = []
        for i in range(len(fields)):
            fp_i, fd_i, _, _, _ = face_tables_per_field[i]
            per_f.append(
                {
                    "shape_vals": fp_i[k],
                    "shape_grads": jnp.einsum(_GSPEC(Kmat), fd_i[k], Kmat),
                    "cell_sol": cell_sols[i],
                    "space": "Lagrange",
                }
            )
        _, _, fp_qp, fp_tangs, face_w = face_tables_per_field[0]
        jac_f = _facet_area_element(J, fp_tangs[k])  # physical edge length (2D) / face area (3D)
        xq_f = _xq_tp if _xq_tp is not None else verts[0] + fp_qp[k] @ J.T
        loc = {
            "physical_quad_points": xq_f,
            "fields": per_f,
            "field_index": field_index,
            "tag": f"gauss_{region}",
            "surface": True,
            "domain_context": {**ctx, f"n_{region}": n_vec},
            "temporal_tags": temporal_tags,
            "runtime_parameter_tags": runtime_parameter_tags,
            "vector_parameter_tags": vector_parameter_tags,
            "region_mask_names": (),
            "volume_vars": _runtime_vals(c, t, args, local_all.dtype),
            "trial_value_shape": fields[0]["value_shape"],
            "trial_vec": vecs[0],
        }
        _pack_gaps(loc, per_f, n_vec, gaps)  # so an AL multiplier update can read the same gap
        if _field_param_names:
            loc["shape_vals"] = _p1_face_phi[k]  # P1 at this facet's quadrature points
        _nt = neural_local_table(_neural, args)
        if _nt is not None:
            loc["neural_coefficients"] = _nt
        if _frozen_gathered:
            loc["frozen_fields"] = {fid: g[c] for fid, g in _frozen_gathered.items()}
        _add_loadpath_fields(loc, c, args)  # per-step field slices, as in `_surf_elem_res`
        if surface_history_specs and args is not None:
            sbuf = args.get("__surface_history__") if isinstance(args, dict) else None
            if sbuf:
                loc["qp_history"] = {kk: sbuf[kk][fi] for kk in surface_history_specs if kk in sbuf}
        return loc, face_w * jac_f

    def _surf_elem_readout(fi, local_all, formula, region, t=0.0, args=None, gaps=None, pts=None, normals=None):
        """Per-quad-point VALUE of a surface evolution formula on boundary face ``fi`` -> (n_q, *shape).

        The formula carries no test function, so it is *evaluated*, not integrated -- the advance for a
        surface state (a slip). ``pts`` / ``normals``: the moved geometry under coordinate parameters."""
        loc, _w = _surf_readout_loc(fi, local_all, region, t, args, pts, normals, gaps=gaps)
        return _eval_integrand(domain, formula, {**loc, "__state_readout__": True})

    def _surf_elem_functional(fi, local_all, formula, region, t=0.0, args=None, pts=None, normals=None, gaps=None):
        """``∫_F F ds`` over boundary face ``fi`` -> ``(1,)``, for a test-free ``formula``.

        The surface twin of :func:`_vol_elem_functional`: the facet integration ``_surf_elem_res`` performs,
        contracted against ``w · |dS|`` to one number per face instead of an element block."""
        loc, w = _surf_readout_loc(fi, local_all, region, t, args, pts, normals, gaps)
        return _integrate_term(domain, formula, loc, w)

    def surface_state_readout(u_flat, t=0.0, args=None):
        """Advance each SURFACE state one load step: evaluate its evolves formula on its region's faces.

        Returns ``{key: (n_bfaces, n_quad_surf, *value_shape)}`` -- the region's faces filled, every other
        boundary face zero (unused). The march rolls these into the surface depth buffers."""
        args = _derived_args(u_flat, args)  # an `.evolves` formula may read a jno.derived field
        out: Dict[Any, Any] = {}
        for key, spec in surface_history_specs.items():
            formula = readout_formulas.get(key)
            region = _surf_read_regions[key]
            faces = _surf_region_faces.get(region)
            full = jnp.zeros(
                (int(spec["shape"][0]), int(spec["shape"][1])) + tuple(spec["value_shape"]), dtype=u_flat.dtype
            )
            if formula is None or faces is None or len(faces) == 0:
                out[key] = full
                continue
            fids = jnp.asarray(faces, dtype=jnp.int32)
            lv = u_flat[cell_all_dofs[parent_j[fids]]]  # (n_face_R, n_local_all)
            # An augmented-Lagrangian update `lam.evolves(max(0, lam.i(-1) - c*g))` reads the gap here,
            # so the same main-side gather the residual uses has to reach the readout.
            gsl = _gap_slices(region, fids, {k: _gap_gather(u_flat, k, args) for k in _gap_tables}, args)
            _pts_ro = _apply_coord_params(pts_j, args) if _coord_specs else None
            _nrm_ro = _surface_normals(_pts_ro) if _pts_ro is not None else None
            vals = jax.vmap(
                lambda fi, la, gp, _f=formula, _r=region, _p=_pts_ro, _n=_nrm_ro: _surf_elem_readout(
                    fi, la, _f, _r, t, args, gp, _p, _n
                )
            )(fids, lv, gsl if gsl else {})
            # Normalize to the state's declared per-face shape (n_faces, n_quad_surf, *value_shape): a
            # scalar update written with `inner(dir, u.bind(...), 1)` keeps a spurious trailing size-1 axis
            # (harmless in the residual, where it contracts with the test) that must be squeezed here.
            vals = vals.reshape((fids.shape[0], int(spec["shape"][1])) + tuple(spec["value_shape"]))
            out[key] = full.at[fids].set(vals)
        return out

    def _classify_one(coeff, where: str) -> List[Tuple[Any, int]]:
        """``[(coeff, test_field_idx), ...]`` for one lowered term. Normally one entry; a term that
        welds several test fields inside a product (the real part of a ``complex=True`` form, e.g.
        ``c·(u_r·w_r − u_i·w_i)``) is distributed over its sums into single-test sub-terms, so one
        complex form lowers onto the coupled blocks."""
        from ...trace import BinaryOp, Literal
        from .fem_utils import _expand_product_terms, _is_structural_zero, _test_field_keys

        tfi = _test_field_index(coeff, field_index)
        if tfi is not None:
            return [(coeff, tfi)]
        if _is_structural_zero(coeff):
            return []  # the `0` that builtin sum() seeds with: no block owns it, nothing to assemble
        expanded = _expand_product_terms(coeff)
        if len(expanded) > 1:
            split: List[Tuple[Any, int]] = []
            for s, sub in expanded:
                sub_signed = sub if s >= 0 else BinaryOp("*", Literal(-1.0), sub)
                if _is_structural_zero(sub_signed):
                    continue
                sfi = _test_field_index(sub_signed, field_index)
                if sfi is None:
                    split = None
                    break
                split.append((sub_signed, sfi))
            if split is not None:
                return split
        # Say which of the two ambiguities this is: they have different fixes, and the old message
        # asserted "exactly one" even when the sub-term carried none.
        n_test = len(_test_field_keys(coeff))
        if n_test == 0:
            raise ValueError(
                f"jno.fem (native): a {where} weak-form sub-term carries no test field, so there is no "
                f"equation block to assemble it into -- {coeff!r}. Every additive piece of a weak form "
                "pairs with a test function: a source term is `-f * v`, not `-f`."
            )
        raise ValueError(
            f"jno.fem (native): a {where} weak-form sub-term welds {n_test} test fields and could not be "
            f"distributed into single-test pieces -- {coeff!r}. Each additive term must carry exactly one "
            "test field (it determines the equation block)."
        )

    _preprocess_cache: Dict[Tuple[int, int], Tuple[Any, Any, Any, Any]] = {}

    def _preprocess_terms(terms, bterms):
        """``(typed_with_masks, surface_work)``: lower each additive sub-term to
        ``(coeff, test_field_idx[, mask_names])`` and bucket boundary faces per region.

        Memoized because ``_make_residual`` and ``_make_jacobian`` are always built from the SAME term
        list back to back (``:2148``/``:2149``, and likewise for the mass and spatial pairs), so this
        ran twice per build for one answer. The second run is not cheap: the region loop below is a
        pure-Python double loop over every boundary facet and its nodes, i.e. it grows with the mesh.

        The cache is local to this ``assemble_fem_native`` call, so it cannot go stale across builds --
        it is thrown away with the closure. Keyed on the identity of the term containers, which is
        what "the same list, twice" means; a caller that mutated ``terms`` between the two calls would
        defeat it, but that would be a bug in its own right (the residual and the Jacobian must come
        from one form).

        Each entry PINS the containers it was keyed on, and a hit must be the SAME objects: an id is only
        unique while its object lives, and a build passes short-lived lists here. Without the pin, a list
        freed after its pass handed its id to a later, different one, which then got the first list's
        lowered terms -- a wrong operator with nothing to flag it. Measured on a 3-D enrichment loop
        (``adapt=jno.solve.enrich``): the p-adaptive solution's energy came out 0.119 against a correct
        1.763, and which runs hit it depended on allocation history (prior builds, import order)."""
        _ck = (id(terms), id(bterms))
        _hit = _preprocess_cache.get(_ck)
        if _hit is not None and _hit[0] is terms and _hit[1] is bterms:
            return _hit[2], _hit[3]
        typed: List[Tuple[Any, int]] = []
        for bare in terms:
            for sign, sub in _split_additive_terms(domain, bare):
                coeff = _lower_statefield_to_trial(_apply_sign(domain, sign, sub), {})
                typed.extend(_classify_one(coeff, "volume"))
        typed_with_masks = [(coeff, tfi, tuple(sorted(_collect_region_mask_names(coeff)))) for coeff, tfi in typed]
        # Fuse the pieces that share (test field, region mask): one kernel, one tangent pattern per group
        # rather than per piece (see `_FusedVolumeTerms`). Grouped in first-appearance order, so the
        # block order every consumer below iterates is deterministic.
        #
        # ...and by whether the compiled-kernel cache can key the piece by CONTENT (`_content_keyable`).
        # A piece it cannot (a trainable parameter or a net in the coefficient) would make the whole fused
        # kernel unkeyable, so a rebuild of a parametric form shared NO kernel -- measured 0 content hits
        # where the unfused pieces got 6, i.e. the plain load term recompiled on every rebuild.
        _groups: Dict[Tuple[int, Tuple[str, ...], bool], List[Any]] = {}
        for coeff, tfi, rn in typed_with_masks:
            _groups.setdefault((tfi, rn, _content_keyable(coeff)), []).append(coeff)
        typed_with_masks = [
            (cs[0] if len(cs) == 1 else _FusedVolumeTerms(cs), tfi, rn) for (tfi, rn, _k), cs in _groups.items()
        ]

        surface_work: List[Tuple[str, np.ndarray, List[Tuple[Any, int]]]] = []
        if bterms and conn.n_bfaces > 0:
            for region, bexprs in bterms.items():
                face_ids = _region_faces(region)
                if len(face_ids) == 0:
                    continue
                btyped = []
                for bexpr in bexprs:
                    for sign, sub in _split_additive_terms(domain, bexpr):
                        bcoeff = _lower_statefield_to_trial(_apply_sign(domain, sign, sub), {})
                        btyped.extend(_classify_one(bcoeff, f"boundary ({region!r})"))
                surface_work.append((region, np.asarray(face_ids, dtype=np.int32), btyped))
        _preprocess_cache[_ck] = (terms, bterms, typed_with_masks, surface_work)
        return typed_with_masks, surface_work

    # --- element-loop chunking -----------------------------------------------------------------
    # A single `vmap` over every cell materialises the whole batched intermediate at once, and on a 3-D
    # mesh that intermediate -- not the assembled operator -- is what sets the memory ceiling. Measured
    # on a 31k-DOF 3-D nonlinear problem: the jacfwd tangent tensor `f64[n_cells, 4, 4, 4]` was 82.2 MiB
    # against a 6.8 MiB operator, and the residual's own temp (182 MiB) is the unit every other cost is
    # a multiple of -- each Krylov matvec, and the linearization the matrix-free inner solve holds live.
    #
    # `lax.map(..., batch_size=C)` vmaps C cells at a time and scans over the chunks, so the batched
    # intermediate is capped at C cells regardless of mesh size. Remainders are handled (verified at
    # several non-dividing C) and gradients match the unchunked form exactly.
    # An explicit `jno.fem(chunk=...)` is captured HERE, once, rather than read when the closures run:
    # they are called at solve time, long outside the scope that set it. The policy itself lives in
    # `fem_utils` so the non-nodal assembler applies exactly the same one.
    _chunk_setting = _CHUNK_OVERRIDE[0]
    _CHUNK_CONSUMED[0] = True

    def _cell_chunk(n_items: int, n_test: int, n_local: int):
        return cell_chunk(n_items, n_test, n_local, _chunk_setting)

    # A residual whose fields are all sum-factorised holds no (n_quad, n_dof) table and no element block: per
    # cell it keeps a few dozen arrays of ``n_quad x components x dim`` numbers (values, gradients, fluxes and
    # their tangents). Its chunks are sized by that, not by the Jacobian's ``n_local**3``.
    _sf_residual_bytes = (
        _SUMFACT_RESIDUAL_ARRAYS * int(qw_shared.shape[0]) * sum(vecs) * dim * 8
        if all(sf is not None for sf in _sumfact)
        else None
    )

    def _residual_chunk(n_items: int, n_test: int, n_local: int):
        """Cells per chunk of a residual pass. A sum-factorised one runs as ONE pass over every cell while that
        fits a quarter of the device (:func:`whole_pass_budget_bytes`): any split puts the cells in a sequential
        ``lax.map``, and that cost more than all the arithmetic. Measured, Q8 Laplacian, 4096 hexahedra, 2.1M
        DOFs, RTX 3070: 10.3 ms per apply in one pass (device peak 736 MB), 16.7 ms in the 6 chunks the
        element-block policy chose (466 MB), 19.7 ms in 2; a hand-written kernel takes 5.5 ms."""
        if _sf_residual_bytes is None:
            return _cell_chunk(n_items, n_test, n_local)
        if _chunk_setting is None and n_items * _sf_residual_bytes <= whole_pass_budget_bytes():
            return None
        return cell_chunk(n_items, n_test, n_local, _chunk_setting, per_bytes=_sf_residual_bytes)

    _elem_map = elem_map

    if dynamic_topology and any(int(f["order"]) != 1 for f in fields):
        raise NotImplementedError(
            "assemble_fem_native(dynamic_topology=True): P1 fields only. A higher-order field carries nodes "
            "on EDGES, and a reconnection re-decides the edges -- so the node set itself changes and the "
            "shapes with it, which a runtime bundle cannot express. This needs a rebuild."
        )
    if dynamic_topology and (_gap_tables or _surf_region_faces):
        raise NotImplementedError(
            "assemble_fem_native(dynamic_topology=True): contact gaps and surface STATE readouts are not "
            "threaded to the runtime connectivity (`_contact_reaction`, `_surf_elem_readout` still read the "
            "baked `parent_cell` / `local_face`). A reconnection renumbers those, so they would address the "
            "wrong elements with every shape still matching -- refused rather than answered wrongly."
        )

    def _point_positions(pe, args):
        """``(n, dim)`` point coordinates of a point evaluation, from numbers, arrays or parameters."""
        from ..._fem import _point_value

        cs = [jnp.reshape(_point_value(c, args), (-1,)) for c in pe.coords]
        if len(cs) != dim:
            raise ValueError(f"jno.fem: {pe!r} gives {len(cs)} coordinate(s) on a {dim}-D mesh.")
        n = max(int(c.shape[0]) for c in cs)
        if any(int(c.shape[0]) not in (1, n) for c in cs):
            raise ValueError(
                f"jno.fem: the coordinate arrays of {pe!r} have different lengths {[int(c.shape[0]) for c in cs]}."
            )
        return jnp.stack([jnp.broadcast_to(c, (n,)) for c in cs], axis=1)

    def _point_load(pcoef, pe, args, pts_dyn):
        """``(cell, c_i N_a(p_i))`` of one point term: the elements holding the points and the loads."""
        from ..._fem import _point_value

        pos = _point_positions(pe, args)
        coef = jnp.broadcast_to(jnp.reshape(_point_value(pcoef, args), (-1,)), (pos.shape[0],))
        cell, N = _point_shape(pos, pts_dyn)
        return cell, coef[:, None] * N

    # --- DOFs held at 0 outside their field's region (`d.unknown(..., region=R)`) ------------------------
    # Such a field numbers its DOFs on the whole mesh and pins those outside R (`_region_field_pins`), so
    # after the Dirichlet elimination each is an identity row and column. Two things follow, both exact:
    # a cell where every DOF of the TEST field is pinned contributes only to pinned rows, so its block
    # need not be computed; and an entry in a pinned row or column is zeroed by the elimination, so it
    # need not be STORED. Without the second, every pinned DOF kept its whole cell-block pattern as
    # explicit zeros, and every consumer of the stored pattern (the LU's ordering and fill, the device
    # matvec, the scatter) paid for it: 93% of a coupled flow-and-heat tangent's stored entries.
    # Static connectivity only: a runtime triangulation moves the cells these sets are taken from.
    _dead_cache: Dict[str, Any] = {}

    def _dead_dofs():
        """Bool ``(total,)`` of the pinned outside DOFs, or ``None`` when there are none."""
        if "dead" not in _dead_cache:
            dead = None
            if not dynamic_topology and any(f.get("region") is not None for f in fields):
                dead = np.zeros(int(total), dtype=bool)
                dead[np.asarray([p for p, _v in _region_field_pins()], dtype=np.int64)] = True
                dead = dead if dead.any() else None
            _dead_cache["dead"] = dead
        return _dead_cache["dead"]

    def _live_cells(tfi):
        """The cells holding a free DOF of test field ``tfi`` (int32), or ``None`` for every cell."""
        key = ("cells", int(tfi))
        if key not in _dead_cache:
            dead, cells = _dead_dofs(), None
            if dead is not None:
                live = ~dead[np.asarray(cdofs[tfi])].all(axis=1)
                cells = None if live.all() else np.flatnonzero(live).astype(np.int32)
            _dead_cache[key] = cells
        return _dead_cache[key]

    def _drop_dead(plan):
        """``plan`` without the slots in a pinned row or column; their raw triplets scatter out of range,
        which ``segment_sum`` drops."""
        dead = _dead_dofs()
        if plan is None or dead is None:
            return plan
        idx, inv, nse = plan
        keep = ~(dead[idx[:, 0]] | dead[idx[:, 1]])
        if keep.all():
            return plan
        n_keep = int(keep.sum())
        pos = np.where(keep, np.cumsum(keep) - 1, n_keep).astype(np.int32)
        return (np.ascontiguousarray(idx[keep]), pos[inv], n_keep)

    _term_cols_cache: Dict[Any, Any] = {}

    def _term_cols(coeff, tfi, rnames):
        """``(columns, own)`` of a volume term's tangent: the positions, in the cell's all-field local vector,
        of the DOFs of every field the term reads (int32, field order), and where the test field's own block
        sits among them (``None`` when the term does not read it).

        The fields come from :func:`input_dependencies` over the term's element residual with one input per
        field, which never leaves out a field the residual can depend on. A runtime triangulation keeps every
        column (its host plan is built per triangulation from the full layout), and so does a term whose
        element residual cannot be traced here for the analysis (it then costs columns, not correctness)."""
        key = (id(coeff), int(tfi), rnames)
        hit = _term_cols_cache.get(key)
        if hit is not None and hit[0] is coeff:
            return hit[1]
        deps = list(range(len(fields)))
        if not dynamic_topology:
            sols0 = [jnp.zeros((n_local_f[i], vecs[i]), dtype=jnp.result_type(float)) for i in range(len(fields))]
            try:
                deps = [
                    i - 1
                    for i in input_dependencies(
                        lambda c, *sl: _vol_elem_res(
                            c, None, coeff, tfi, rnames, 0.0, None, None, None, None, seeded=True, cell_sols=list(sl)
                        ),
                        jnp.asarray(0, jnp.int32),
                        *sols0,
                    )
                    if i >= 1
                ]
            except Exception:  # noqa: BLE001 -- not traceable without runtime args: keep every column
                deps = list(range(len(fields)))
        cols = (
            np.concatenate([np.arange(loc_seg[i], loc_seg[i + 1]) for i in deps]).astype(np.int32)
            if deps
            else np.zeros(0, np.int32)
        )
        own = None
        if tfi in deps:
            lo = sum(loc_seg[i + 1] - loc_seg[i] for i in deps if i < tfi)
            own = (int(lo), int(lo + loc_seg[tfi + 1] - loc_seg[tfi]))
        out = (cols, own)
        _term_cols_cache[key] = (coeff, out)
        return out

    def _make_residual(terms, bterms=None):
        """Build the free global residual ``R(u_flat) -> (total,)`` (volume + optional surface).

        ``bterms`` is an optional ``{region: [exprs]}`` dict for surface (Neumann/Robin) terms; pass
        ``None`` (the default) to assemble volume terms only — used for the transient mass matrix,
        where boundary contributions must not appear."""
        typed_with_masks, surface_work = _preprocess_terms(terms, bterms)
        point_work = list(_point_terms) if bterms is not None else []

        def residual(u_flat, t=0.0, args=None):
            args = _derived_args(u_flat, args)  # jno.derived fields: nodal values from the frozen state
            R = jnp.zeros(total, dtype=u_flat.dtype)
            # Connectivity and geometry resolve the same way, out of the same `args`: both are values this
            # evaluation may be HANDED, rather than ones the compiled program was built around.
            cl_d, clf_d, cd_d, cad_d, par_d, lf_d = _apply_topology(args)
            local_all = _gather_rows_jit(u_flat, cad_d)  # (n_cell, n_local_all)
            pts_dyn = _apply_coord_params(pts_j, args)  # trainable coords -> differentiable geometry

            _emesh = _element_mesh()  # an eager multi-device solve splits the cells (sharding.py)
            Rp = None if _emesh is None else _element_partials(_emesh, total, u_flat.dtype)
            for coeff, tfi, rnames in typed_with_masks:
                kernel = lambda c, la, _e=coeff, _t=tfi, _r=rnames: _vol_elem_res(  # noqa: E731
                    c, la, _e, _t, _r, t, args, pts_dyn, cl_d, clf_d
                )
                lc = _live_cells(tfi)  # None: every cell
                cells_t = jnp.asarray(_all_cells_np) if lc is None else jnp.asarray(lc)
                rows_t = cd_d[tfi] if lc is None else cd_d[tfi][lc]
                if _emesh is None:
                    R = _elem_map(
                        kernel,
                        (cells_t, local_all if lc is None else local_all[lc]),
                        _residual_chunk(int(cells_t.shape[0]), cd_d[tfi].shape[1], cad_d.shape[1]),
                        scatter=(R, rows_t),
                    )
                else:
                    Rp = _sharded_element_add(
                        Rp,
                        rows_t,
                        # indices, not gathered values: each device gathers only its own cells' DOFs
                        lambda xs, _k=kernel, _t=tfi: _elem_map(
                            _k,
                            (xs[0], u_flat[xs[1]]),
                            _residual_chunk(int(xs[0].shape[0]), cd_d[_t].shape[1], cad_d.shape[1]),
                        ),
                        (cells_t, cad_d if lc is None else cad_d[lc]),
                        _emesh,
                    )
            if Rp is not None:
                R = _reduce_partials(R, Rp)  # the evaluation's one all-reduce

            normals_dyn = _surface_normals(pts_dyn)  # differentiable facet normals under coordinate motion
            # A region tagged `follow_normals=True` uses the DEFORMED surface's normal instead: the
            # traction then rotates with the surface (a follower load) rather than staying put (a dead
            # load). Computed once, alongside, so an unmarked region is bit-identical to before.
            normals_fol = _deformed_normals(pts_dyn, u_flat) if _follow_tags else None
            _nrm_for = lambda _r: normals_fol if _r in _follow_tags else normals_dyn
            # Main-side values for every contact gap, gathered ONCE over the whole secondary face: the
            # nodes read live on the other body's cells, so this cannot happen inside the per-face map.
            gap_um = {k: _gap_gather(u_flat, k, args) for k in _gap_tables}
            for region, face_ids, btyped in surface_work:
                fids = jnp.asarray(face_ids, dtype=jnp.int32)
                pcells = par_d[fids]
                lv = u_flat[cad_d[pcells]]  # (n_face, n_local_all)
                gslice = _gap_slices(region, fids, gap_um, args)  # {key: (g0, u_m)} for THIS region's faces
                for bcoeff, btfi in btyped:
                    contribs = _elem_map(
                        lambda fi, la, gp, _e=bcoeff, _t=btfi, _r=region: _surf_elem_res(
                            fi,
                            la,
                            _e,
                            _t,
                            _r,
                            t,
                            args,
                            pts_dyn,
                            _nrm_for(_r),
                            gp,
                            cells=cl_d,
                            cells_f=clf_d,
                            parent=par_d,
                            lface=lf_d,
                        ),
                        (fids, lv, gslice),
                        _cell_chunk(int(fids.shape[0]), cd_d[btfi].shape[1], cad_d.shape[1]),
                    )
                    R = R.at[cd_d[btfi][pcells].reshape(-1)].add(contribs.reshape(-1))
                    _rk = _gaps_in(bcoeff, region)
                    if _rk:
                        R = _contact_reaction(
                            R,
                            _rk,
                            fids,
                            lv,
                            gslice,
                            bcoeff,
                            btfi,
                            region,
                            t,
                            args,
                            pts_dyn,
                            _nrm_for(region),
                        )
            # point loads: c_i * v(p_i) -> c_i N_a(p_i) on the DOFs of the element holding p_i. Not part of
            # a volume-only build (`bterms is None`: the transient mass matrix), like the surface terms.
            for pcoef, pe in point_work if not (args and args.get(_NO_POINTS)) else ():
                cell_, w_ = _point_load(pcoef, pe, args, pts_dyn)
                R = R.at[cd_d[0][cell_].reshape(-1)].add(w_.reshape(-1))
            return R

        return residual

    def _make_functional(terms, bterms=None):
        """Build the scalar functional ``F(u_flat, t, args) -> ()`` of TEST-FREE expressions.

        This is the reduction a weak term does not have. A term carrying a test function integrates to one
        value per test DOF and scatters into a residual vector; an expression *without* one is an energy or
        stress density, so each element contributes a single number ``∫_K F dΩ`` and the answer is their
        sum. ``terms`` are volume integrands and ``bterms`` a ``{region: [exprs]}`` dict of surface ones --
        the same two buckets :func:`_make_residual` takes, so the region resolution upstream is shared.

        It integrates on the SAME quadrature the operator was assembled with, which is what makes
        ``∫ σ(u):ε(u) dΩ`` equal ``u·(Ku)`` exactly rather than to within a quadrature error nothing
        reports. Differentiable in ``u_flat``, in the runtime parameters, and in the mesh -- ``pts_dyn`` is
        threaded so ``∂/∂X`` flows through ``|det J|`` and through the facet area element."""

        def functional(u_flat, t=0.0, args=None):
            local_all = u_flat[cell_all_dofs]  # (n_cell, n_local_all)
            pts_dyn = _apply_coord_params(pts_j, args)  # trainable coords -> differentiable geometry
            out = jnp.zeros((), dtype=u_flat.dtype)

            for expr in terms or ():
                # n_test = 1 in the chunk estimate: there is no element block here, only one number per
                # cell, so a test-DOF's worth of cost is the honest proxy (as in `state_readout`).
                # a region-attached coefficient (`.attach`) restricts each value to its region's cells, as in
                # the weak form: the integrand's masks go in with it
                rn = tuple(sorted(_collect_region_mask_names(_lower_statefield_to_trial(expr, {}))))
                per_cell = _elem_map(
                    lambda c, la, _e=expr, _r=rn: _vol_elem_functional(c, la, _e, _r, t, args, pts_dyn),
                    (jnp.arange(n_cells), local_all),
                    _cell_chunk(n_cells, 1, cell_all_dofs.shape[1]),
                )
                out = out + jnp.sum(per_cell)

            if bterms:
                normals_dyn = _surface_normals(pts_dyn)  # differentiable facet normals under coord motion
                gap_um = {k: _gap_gather(u_flat, k) for k in _gap_tables}
                for region, exprs in bterms.items():
                    face_ids = _region_faces(region)
                    if len(face_ids) == 0:
                        continue
                    fids = jnp.asarray(face_ids, dtype=jnp.int32)
                    lv = u_flat[cell_all_dofs[parent_j[fids]]]  # (n_face, n_local_all)
                    gslice = _gap_slices(region, fids, gap_um)  # {key: (g0, u_m)} for THIS region's faces
                    for expr in exprs:
                        per_face = _elem_map(
                            lambda fi, la, gp, _e=expr, _r=region: _surf_elem_functional(
                                fi, la, _e, _r, t, args, pts_dyn, normals_dyn, gp
                            ),
                            (fids, lv, gslice),
                            _cell_chunk(int(fids.shape[0]), 1, cell_all_dofs.shape[1]),
                        )
                        out = out + jnp.sum(per_face)
            return out

        return functional

    def _make_jacobian(terms, bterms=None):
        _NSE0: List[Any] = [None]  # this Jacobian's nonzero count, fixed by its first pattern
        """Build the dense Jacobian ``J(u_flat) -> (total, total)`` by *per-element* forward-mode AD.

        Each cell's (and boundary face's) element matrix is ``jacfwd`` of its element residual w.r.t.
        that element's local DOFs — an ``(n_test, n_local)`` block — then scatter-added into the global
        matrix. The AD never sees the global state, so the intermediate is element-sized; this is what
        a single global ``jacfwd(residual)`` cannot do (it materialises an ``O(n_dofs × n_cells)``
        tangent tensor and OOMs on any non-trivial mesh). The dense result is entry-for-entry
        identical to that global ``jacfwd``, just assembled within a per-element memory budget."""
        typed_with_masks, surface_work = _preprocess_terms(terms, bterms)
        # Each volume term's tangent is taken against the fields it READS (`_term_cols`), not every field of
        # the cell: the columns of a field it does not read are zero for every state, so they are neither
        # computed nor stored. A term that reads no unknown (a load) has no tangent block at all.
        # `typed_with_masks` below is the tangent's term list: (coeff, test field, mask, columns, own block).
        typed_with_masks = [t + _term_cols(*t) for t in typed_with_masks]
        typed_with_masks = [t for t in typed_with_masks if t[3].shape[0] > 0]

        # --- hoist the (row, col) pattern out of the trace -------------------------------------
        # The triplet INDICES come exclusively from host-static mesh connectivity (`cdofs`,
        # `cell_all_dofs`, `parent_j`, `face_ids`) and the term list; only the element blocks `Ke`
        # depend on `u_flat`/`t`/`args`. So the pattern -- and therefore the compressed nonzero count
        # -- is the same at every state, time and parameter value this is ever traced at.
        #
        # Building it once here is what lets the TRACED assemblies compress: `sum_duplicates` needs a
        # static `nse` under jit, and inferring one requires concrete indices it does not have inside
        # the trace. This mirrors `fem_nonnodal._make_sparse_assembler`, which already hoists its
        # `_vol_idx` the same way. Order must match the append order in `jacobian` exactly.
        def _gap_key_of(region):
            """The (single) gap key whose SECONDARY face is this region, or ``None``."""
            ks = [k for k in _gap_tables if _gap_tables[k]["secondary"] == region]
            return ks[0] if ks else None

        _gap_static_cache: Dict[Any, Any] = {}
        _gap_static_for = [None]  # the `__gap_tables__` payload `_gap_static_cache` was built from

        def _pairing_of(args):
            """The pairing payload in ``args``, or ``None`` for the build-time (frozen) pairing.

            Used as a cache TAG by identity: ``fem.solve(contact=...)`` hands down one payload object
            per round and reuses it for every residual/Jacobian evaluation within that round, so
            identity is exactly "the pairing this evaluation belongs to". Comparing by ``is`` also
            avoids hashing arrays.
            """
            return args.get("__gap_tables__") if isinstance(args, dict) else None

        def _gap_static_impl(region, face_ids, btfi, args=None):
            """Concrete index/weight geometry of a region's gap blocks, for the pairing in ``args`` —
            shared by the pattern hoist and the traced assembly so the two cannot drift. The three
            nonlocal blocks, flat index arrays in emission order:

            * ``(s,m)``: secondary test rows x main columns (one column per (q, mortar-node, comp));
            * ``(m,s)``: reaction rows (main dofs, one per (q, mortar-node, comp)) x parent-local cols;
            * ``(m,m)``: reaction rows x main columns.

            Re-pairing changes WHICH main node each quadrature point reads, so these indices move with
            it. Their SHAPES do not: ``(n_face, n_q, K)`` is fixed by the declaration, so the block's
            entry count is invariant and only the values differ — which is what lets the compressed
            pattern be rebuilt per pairing instead of the whole path being refused.
            """
            live = _pairing_of(args)
            if _gap_static_for[0] is not live:
                _gap_static_cache.clear()
                _gap_static_for[0] = live
            k = _gap_key_of(region)
            cache_key = (region, int(btfi))
            hit = _gap_static_cache.get(cache_key)
            if hit is not None:
                return hit
            tb = _gap_tb(k, args)
            fidx_m, vt = tb["field"], vecs[tb["field"]]
            fids_np = np.asarray(face_ids, dtype=np.int64)
            ids_f = np.asarray(tb["ids_full"])[fids_np]  # (n_face, n_q, K)
            n_face, n_q, K = ids_f.shape
            pc = np.asarray(parent_j)[fids_np]
            rows_test = np.asarray(cdofs[btfi])[pc]  # (n_face, n_test)
            n_test = rows_test.shape[1]
            dof_m = (np.asarray(offs[fidx_m]) + ids_f[..., None] * vt + np.arange(vt)).astype(np.int64)
            nqKv = n_q * K * vt
            dof_m_flat = dof_m.reshape(n_face, nqKv)
            cols_parent = np.asarray(cell_all_dofs)[pc]  # (n_face, n_local_all)
            n_local = cols_parent.shape[1]
            sh_sm = (n_face, n_test, n_q, K, vt)
            rows_sm = np.broadcast_to(rows_test[:, :, None, None, None], sh_sm).reshape(-1)
            cols_sm = np.broadcast_to(dof_m[:, None, :, :, :], sh_sm).reshape(-1)
            sh_ms = (n_face, nqKv, n_local)
            rows_ms = np.broadcast_to(dof_m_flat[:, :, None], sh_ms).reshape(-1)
            cols_ms = np.broadcast_to(cols_parent[:, None, :], sh_ms).reshape(-1)
            sh_mm = (n_face, nqKv, nqKv)
            rows_mm = np.broadcast_to(dof_m_flat[:, :, None], sh_mm).reshape(-1)
            cols_mm = np.broadcast_to(dof_m_flat[:, None, :], sh_mm).reshape(-1)
            out = {
                "rows_sm": jnp.asarray(rows_sm, dtype=jnp.int32),
                "cols_sm": jnp.asarray(cols_sm, dtype=jnp.int32),
                "rows_ms": jnp.asarray(rows_ms, dtype=jnp.int32),
                "cols_ms": jnp.asarray(cols_ms, dtype=jnp.int32),
                "rows_mm": jnp.asarray(rows_mm, dtype=jnp.int32),
                "cols_mm": jnp.asarray(cols_mm, dtype=jnp.int32),
                "n_q": n_q,
                "K": K,
                "vt": vt,
                "key": k,
            }
            _gap_static_cache[cache_key] = out
            return out

        def _gap_static(region, face_ids, btfi, args=None):
            # Built from the pairing's CONCRETE tables and cached across calls, so it must be concrete even when
            # its first call is inside a trace (a compiled Newton solve assembles the tangent inside its loop):
            # staged there, the cached arrays would be that trace's tracers and leak into the next one.
            with jax.ensure_compile_time_eval():
                return _gap_static_impl(region, face_ids, btfi, args)

        _pattern_cache: Dict[str, Any] = {"tag": object(), "val": None}

        def _pattern_impl(args=None):
            """``(idx_static, plan, blk_sizes)`` for the pairing in ``args``.

            The sparsity pattern is derived from the pairing's concrete node ids, so it moves when the
            pairing does. It is rebuilt once per pairing rather than per evaluation -- the driver hands
            down one payload object per round, so the tag below changes exactly when the pattern must.
            Sizes are invariant across pairings (see ``_gap_static``), so the compressed plan keeps its
            static ``nse`` and the traced assembly is unaffected.
            """
            live = _pairing_of(args)
            # A call carrying a runtime CONNECTIVITY bundle must never be served from the cache: the cache
            # keys on the contact pairing, which does not move when the triangulation does, so a cached
            # entry would hand back the pattern of a different mesh. (Measured: with the build-time entry
            # cached, the bundle call returned the baked pattern and the assembled Jacobian went wrong by
            # 2.9e-2 while every shape still matched.)
            _has_bundle = dynamic_topology and bool(args) and TOPOLOGY_ARG in args
            if not _has_bundle and _pattern_cache["val"] is not None and _pattern_cache["tag"] is live:
                return _pattern_cache["val"]
            # The pattern as BLOCKS -- an element block is (cell rows) x (cell columns), never expanded into
            # its raw triplets: those are ~280 per DOF on a 3-D vector problem, and materialising them (rows,
            # columns, stack, host copy, sort) was the build's host-memory peak (`compress_plan_blocks`).
            # int32 numpy: index metadata for the host-side plan, never differentiated.
            _blocks = []
            _cdofs32 = [np.asarray(_c, dtype=np.int32) for _c in cdofs]
            _cad32 = np.asarray(cell_all_dofs, dtype=np.int32)
            for _coeff_s, _tfi_s, _rn_s, _sel_s, _own_s in typed_with_masks:
                _lc = _live_cells(_tfi_s)
                _cs = _cad32[:, _sel_s]
                _blocks.append(
                    ("outer", _cdofs32[_tfi_s], _cs) if _lc is None else ("outer", _cdofs32[_tfi_s][_lc], _cs[_lc])
                )
            for _region_s, _face_ids_s, _btyped_s in surface_work:
                _pc = np.asarray(parent_j, dtype=np.int64)[np.asarray(_face_ids_s, dtype=np.int64)]
                _fcols = _cad32[_pc]
                for _bcoeff_s, _btfi_s in _btyped_s:
                    _blocks.append(("outer", _cdofs32[_btfi_s][_pc], _fcols))
                    # The gap's nonlocal blocks, in the SAME append order the traced assembly emits
                    # them: (s,m) always when the region carries a gap; (m,s) and (m,m) when this term
                    # also drives the main-side reaction. Inactive contact contributes zeros in DATA.
                    if _gap_key_of(_region_s) is not None:
                        _gs = _gap_static(_region_s, _face_ids_s, _btfi_s, args)
                        # possibly TRACED (a compiled contact march): the plan builder then raises in its
                        # `try` below and the in-trace fallback takes over, as before
                        _blocks.append(("flat", _gs["rows_sm"], _gs["cols_sm"]))
                        if _gaps_in(_bcoeff_s, _region_s):
                            _blocks.append(("flat", _gs["rows_ms"], _gs["cols_ms"]))
                            _blocks.append(("flat", _gs["rows_mm"], _gs["cols_mm"]))
            _blk_sizes = [_block_len(b) for b in _blocks]  # per-term flat lengths, in append order
            if dynamic_topology:
                b = (args or {}).get(TOPOLOGY_ARG)
                _pl = (b or {}).get("plans", [None] * (_my_plan_idx + 1))[_my_plan_idx] if b else None
                if _pl is not None:
                    # The driver compressed this triangulation's pattern ON THE HOST and shipped the
                    # result. `uniq` and `inv` ride the bundle as TRACED arrays -- baking them would be
                    # a new constant and a new program, i.e. the thing this whole path exists to avoid.
                    # Only `nse` is static, and the driver refuses a swap that would change it.
                    _uniq, _inv = _pl
                    # NOT cached: these are tracers, and `_pattern_cache` outlives the trace -- storing
                    # them would leak a tracer into the next one. Rebuilding this tuple is free.
                    return (_uniq, (_uniq, _inv, int(_NSE0[0])), _blk_sizes)
                if b is not None:
                    # A bundle with no usable plan: take the uncompressed fallback this function already
                    # documents. `_emit` scatters raw triplets whose indices come from the bundle, and
                    # BCOO sums the duplicates on matvec/todense as it does for neighbouring cells.
                    # `_blk_sizes` comes from SHAPES alone, so it stays valid either way.
                    return (None, None, _blk_sizes)
                # NO bundle -- a BUILD-time call. `_static_idx_for()` freezes the published pattern here and
                # `_dirichlet_jac_rows` plans the Dirichlet-augmented compression from it; at build the
                # operator really is on the baked cells. Returning "uncompressed" here published a NULL
                # pattern and sent the Dirichlet rows down a different route than the baseline's, which is
                # measurable: every assembled piece matched bit-for-bit while the STEP differed by 2.6e-3.
                # So fall through to the ordinary path.
            _idx_static = None
            try:
                _plan = _drop_dead(compress_plan_blocks(_blocks)) if _blocks else None
            except Exception:  # noqa: BLE001 -- a traced pattern would break the static-count invariant
                # Drop the pattern as the pre-plan code always did: a TRACED one must not be cached
                # across traces, and the fallback below rebuilds it in-trace anyway.
                _plan, _blocks = None, None
            if _plan is None and _blocks:
                # the uncompressed fallback needs the raw triplets on device; only here are they built
                _idx_static = jnp.asarray(raw_pattern_from_blocks(_blocks))
            _pattern_cache["tag"], _pattern_cache["val"] = live, (_idx_static, _plan, _blk_sizes)
            return _pattern_cache["val"]

        def _pattern(args=None):
            # Cached across calls: concrete even when first built inside a trace (see `_gap_static`). Ops on a
            # traced runtime-connectivity bundle are still staged -- and that case is never cached.
            with jax.ensure_compile_time_eval():
                return _pattern_impl(args)

        def _host_plan(cells_host):
            """``(uniq, inv, nse)`` for a NEW triangulation, compressed on the host.

            The same pattern ``_pattern`` builds, in NumPy, from concrete cells -- which the reconnecting
            driver has and the trace does not. Deciding it here is what lets the traced assembly keep the
            fast ``segment_sum`` scatter instead of falling back to raw triplets (measured: the
            uncompressed fallback cost 1.54 s a step against 0.056 s, and ate the speedup it enabled)."""
            ch = np.asarray(cells_host, dtype=np.int64)
            cdh = [
                (np.asarray(offs[i]) + ch[:, :, None] * vecs[i] + np.arange(vecs[i])).reshape(n_cells, -1)
                for i in range(len(fields))
            ]
            cadh = np.concatenate(cdh, axis=1) if len(cdh) > 1 else cdh[0]
            cn = build_facet_connectivity(ch, cell_key)
            # Build order, for the same reason the bundle uses it: each region's `face_ids` below index
            # the BUILD-time faces, so the parent map must agree with them.
            ph = np.asarray(
                _faces_in_build_order(cn.face_nodes, cn.parent_cell)[0] if conn.n_bfaces > 0 else cn.parent_cell,
                dtype=np.int64,
            )
            rows, cols = [], []
            for _c_s, _tfi_s, _rn_s, _sel_s, _own_s in typed_with_masks:
                _ch = cadh[:, _sel_s]
                sh = (n_cells, cdh[_tfi_s].shape[1], _ch.shape[1])
                rows.append(np.broadcast_to(cdh[_tfi_s][:, :, None], sh).reshape(-1))
                cols.append(np.broadcast_to(_ch[:, None, :], sh).reshape(-1))
            for _r_s, _fids_s, _bt_s in surface_work:
                pc = ph[np.asarray(_fids_s, dtype=np.int64)]
                fcols = cadh[pc]
                for _bc_s, _btfi_s in _bt_s:
                    sh = (pc.shape[0], cdh[_btfi_s].shape[1], cadh.shape[1])
                    rows.append(np.broadcast_to(cdh[_btfi_s][pc][:, :, None], sh).reshape(-1))
                    cols.append(np.broadcast_to(fcols[:, None, :], sh).reshape(-1))
            if not rows:
                return None
            idx = np.stack([np.concatenate(rows).astype(np.int32), np.concatenate(cols).astype(np.int32)], axis=1)
            pl = compress_plan(idx)
            if pl is None:
                return None
            if _NSE0[0] is None:
                _NSE0[0] = int(pl[2])
            elif int(pl[2]) != _NSE0[0]:
                # `num_segments` is a STATIC argument of the scatter, so a different nonzero count is a
                # different program. Refuse; the driver falls back to a rebuild, which is correct.
                return None
            # Arrays ONLY: this rides the scan carry, and an `nse` in there would be a TRACER where the
            # scatter needs a static `num_segments`. It is `_NSE0[0]`, guaranteed equal by the check above.
            return (jnp.asarray(pl[0]), jnp.asarray(pl[1]))

        _my_plan_idx = len(_plan_builders)
        if dynamic_topology:
            _plan_builders.append(_host_plan)

        _inv_blocks_cache: Dict[Tuple[int, int], Any] = {}
        # per volume term: (term, whether its diagonal is read by sum factorisation), see `jacobian(diag=True)`
        _diag_verdicts: Dict[Tuple, Any] = {}

        def _inv_block(plan, i, off, k, shape=None):
            """Block ``i`` of the plan's ``inverse`` -- the SAME object on every call for a host plan.

            Slicing the NumPy inverse afresh per call hands the trace a NEW array object each time, and
            a trace keys its captured constants on object identity: a march that evaluates this tangent
            in several places (the start-up step, the stepped body, the convergence check) baked one
            full copy of the per-raw-triplet map per evaluation. Measured on a 16^3 P1/P1 Navier-Stokes
            march: 4 copies, 72 MiB of index constants where one copy is 18 MiB. A traced plan (a
            runtime-connectivity bundle) is sliced in the trace and never cached."""
            inv = plan[1]
            if isinstance(inv, jax.core.Tracer):
                blk = inv[off : off + k]
                return blk if shape is None else blk.reshape(shape)
            key = (id(inv), i, shape)
            hit = _inv_blocks_cache.get(key)
            if hit is None or hit[0] is not inv:
                blk = inv[off : off + k]
                hit = (inv, blk if shape is None else blk.reshape(shape))
                _inv_blocks_cache[key] = hit
            return hit[1]

        def jacobian(u_flat, t=0.0, args=None, *, diag=False, elements=False, _verdicts_only=False, sem=None):
            """The assembled tangent (a BCOO); with ``diag=True`` only its DIAGONAL, a ``(total,)`` vector.

            With ``elements=True`` nothing is summed: it returns the raw triplets ``(rows, cols, data, cell)``,
            each entry tagged with the cell it was integrated on (a boundary face's entries with its parent
            cell). Summing them gives this tangent before Dirichlet elimination; summing a SUBSET of cells
            gives the operator of that subset alone, with natural (Neumann) conditions on its cut -- what a
            GenEO coarse space needs per subdomain (Spillane et al., Numer. Math. 126, 2014, sec. 3).

            The diagonal runs the same element loop and keeps, per element block, the entries whose global
            row and column coincide, scattered straight into one vector: no matrix, no sparsity plan, and a
            batch of element blocks as the only scratch -- what a Jacobi preconditioner on the matrix-free
            Newton needs (as deal.II's ``MatrixFreeTools::compute_diagonal`` does)."""
            # ``sem=(mask, phi_local)``: per test field, ``(coeffs (n_cells, vec, 1 + tdim), Ce (n_cells, n_v·vec,
            # n_v·vec))`` at this state (``_vol_cell_sem``), for the spectral-element preconditioners
            # (sem_precond.py). Runs the diagonal's loop over the volume terms and keeps these instead.
            _cc: Dict[int, Any] = {}
            cell_coeffs = sem is not None
            diag = diag or cell_coeffs
            args = _derived_args(u_flat, args)  # jno.derived fields: nodal values from the frozen state
            # The pattern belongs to the PAIRING, not to the build: `fem.solve(contact=...)` re-pairs
            # between rounds and the contact block's indices move with it.
            # The diagonal needs no pattern: building one here (the plan of every element block's entries,
            # `n_local**2` per cell) was the whole host-memory peak of a matrix-free Q8 build -- 48 GB at
            # 2M DOFs, for a result the next lines dropped.
            _idx_static, _plan, _blk_sizes = (None, None, None) if diag else _pattern(args)
            _dacc = [None]
            cell_l = []
            if elements:  # raw, cell-tagged triplets: no plan, no compression
                _idx_static, _plan = None, None
            if diag:  # no matrix: the plan and the raw pattern are not used at all
                _idx_static, _plan = None, None
                _dacc[0] = jnp.zeros((total,), dtype=u_flat.dtype)
            # Assemble into COO triplets and build a BCOO -- never materialises the dense (total, total)
            # matrix (O(nnz), GPU-able at large N). Each per-element block is element-sized; duplicate
            # (i, j) triplets from neighbouring cells are summed by BCOO on matvec / todense, so the
            # per-cell blocks are simply concatenated (no pre-summation).
            # With a plan in force each element block is scattered STRAIGHT into its compressed slots
            # and then dropped, so the concatenated raw-triplet array is never built. That array and
            # the transposed copy XLA made of it were the two largest buffers in the compiled jacobian
            # after the element blocks themselves (61.6 MiB each on a 31k-DOF 3-D problem, against a
            # 6.8 MiB operator), and every per-term `Ke` had to stay alive waiting for the concatenate.
            # The row/column arrays are skipped for the same reason: the plan already has the pattern.
            _acc = [None]
            _off = [0]
            _nblk = [0]
            rows_l, cols_l, data_l = [], [], []
            # Same resolution as the residual: the tangent must linearize the SAME function the
            # residual evaluates, so it must read the SAME connectivity.
            cl_d, clf_d, cd_d, cad_d, par_d, lf_d = _apply_topology(args)
            local_all = _gather_rows_jit(u_flat, cad_d)  # (n_cell, n_local_all)
            pts_dyn = _apply_coord_params(pts_j, args)  # trainable coords -> differentiable geometry

            def _emit(flat, rows_fn, cols_fn, cells_fn=None):
                if elements and cells_fn is None:
                    raise NotImplementedError(
                        "the per-cell element matrices are not available for a contact gap's nonlocal blocks: "
                        "they couple faces across the gap, not one cell."
                    )
                if elements:
                    cell_l.append(cells_fn())
                if diag:
                    r, c = rows_fn(), cols_fn()
                    _dacc[0] = _dacc[0] + jax.ops.segment_sum(jnp.where(r == c, flat, 0.0), r, num_segments=total)
                    return
                if _plan is None:
                    data_l.append(flat)
                    rows_l.append(rows_fn())
                    cols_l.append(cols_fn())
                    return
                _nse = _plan[2]
                k = _blk_sizes[_nblk[0]]
                part = jax.ops.segment_sum(flat, _inv_block(_plan, _nblk[0], _off[0], k), num_segments=_nse)
                _acc[0] = part if _acc[0] is None else _acc[0] + part
                _off[0] += k
                _nblk[0] += 1

            for coeff, tfi, rnames, sel, own in typed_with_masks:
                _sel_j = jnp.asarray(sel)

                def _ke(c, la, _e=coeff, _t=tfi, _r=rnames, _p=pts_dyn, _s=_sel_j, _o=own):
                    # Forward over the SEEDED residual (one reverse pass per cell for every test DOF), not over
                    # the per-test-DOF evaluation: that one evaluated the integrand k_test x k_trial times per
                    # point. Its block is symmetric to round-off only, so it is averaged within the solver's
                    # own symmetry gate (`_symmetrise_own_block`), which makes it bitwise symmetric.
                    # Against the term's own columns only (`_term_cols`); the rest of the cell's are zero.
                    Ke = jax.jacfwd(
                        lambda vs: _vol_elem_res(c, la.at[_s].set(vs), _e, _t, _r, t, args, _p, cl_d, clf_d, seeded=True)
                    )(la[_s])
                    return Ke if _o is None else _symmetrise_own_block(Ke, _o[0], _o[1])

                _lc = _live_cells(tfi)  # None: every cell (see `_dead_dofs`)
                _cells_t = jnp.asarray(_all_cells_np) if _lc is None else jnp.asarray(_lc)
                _n_t = int(_cells_t.shape[0])
                _la_t = local_all if _lc is None else local_all[_lc]
                _cd_t = cd_d[tfi] if _lc is None else cd_d[tfi][_lc]
                _chunk_v = _cell_chunk(_n_t, cd_d[tfi].shape[1], int(sel.shape[0]))
                if diag:
                    # per cell: the block's entries at (row a, the column holding the same global DOF)
                    _rows_t = cd_d[tfi]

                    def _kd(c, la, _k=_ke, _rt=_rows_t, _s=_sel_j):
                        same = _rt[c][:, None] == cad_d[c][_s][None, :]  # (n_test, n_term_cols)
                        return jnp.sum(jnp.where(same, _k(c, la), 0.0), axis=1)

                    # By sum factorisation when the term allows it (``_vol_elem_diag``), checked against this exact
                    # pass on a few cells first, so a term the fast route reads wrongly keeps the exact one.
                    def _kf(c, la, _e=coeff, _t=tfi, _r=rnames, _p=pts_dyn):
                        return _vol_elem_diag(c, la, _e, _t, _r, t, args, _p, cl_d, clf_d)

                    # Decided once per term and kept: the check is structural (does the fast route read this term?),
                    # and repeating it cost a Newton step more than the diagonal itself. A "no" reached under a
                    # trace is not kept, since a closed-over tracer (a runtime parameter) may be what refused it.
                    _vkey = (id(coeff), tfi, tuple(rnames) if rnames else ())
                    _hit = _diag_verdicts.get(_vkey)
                    if _hit is None or _hit[0] is not coeff:
                        _ok = _fast_diag_agrees(_kf, _kd, np.arange(n_cells) if _lc is None else np.asarray(_lc), _la_t)
                        if _ok or not isinstance(_la_t, jax.core.Tracer):
                            _diag_verdicts[_vkey] = (coeff, _ok)
                    else:
                        _ok = _hit[1]
                    if _verdicts_only:
                        continue
                    if cell_coeffs:
                        if not _ok:
                            raise ValueError(
                                "a spectral-element preconditioner reads each volume term's coefficients by sum "
                                f"factorisation, and this term is not read that way (field {tfi}): "
                                f"{str(coeff)[:120]}. Use jno.precond.jacobi() for this problem."
                            )
                        _per = None if _sf_residual_bytes is None else _sf_residual_bytes * vecs[tfi] * (1 + dim)
                        _chunk_c = (
                            None
                            if _per is None or (_chunk_setting is None and _n_t * _per <= whole_pass_budget_bytes())
                            else cell_chunk(_n_t, 1, 1, _chunk_setting, per_bytes=_per)
                        )
                        _smask, _sphi = jnp.asarray(sem[0]), jnp.asarray(sem[1])
                        _vt = vecs[tfi]

                        def _kc(c, la, _e=coeff, _t=tfi, _r=rnames, _p=pts_dyn, _rt=cd_d[tfi]):
                            m_c = _smask[_rt[c]].reshape(-1, _vt)  # (n_dof, vec), node-major as the test DOFs
                            return _vol_cell_sem(c, la, _e, _t, _r, t, args, _p, cl_d, clf_d, m_c, _sphi)

                        part = _elem_map(_kc, (_cells_t, _la_t), _chunk_c)
                        if _lc is not None:
                            part = tuple(
                                jnp.zeros((n_cells,) + x.shape[1:], x.dtype).at[jnp.asarray(_lc)].set(x) for x in part
                            )
                        _cc[tfi] = part if tfi not in _cc else tuple(x + y for x, y in zip(_cc[tfi], part))
                        continue
                    if _ok:
                        _kd = _kf
                        _per = None if _sf_residual_bytes is None else _sf_residual_bytes * vecs[tfi] * (1 + dim)
                        # one pass over the cells while it fits, as the sum-factorised residual (`_residual_chunk`):
                        # a scan over chunks costs more than the arithmetic of this pass
                        if _per is not None and _chunk_setting is None and _n_t * _per <= whole_pass_budget_bytes():
                            _chunk_v = None
                        elif _per is not None:
                            _chunk_v = cell_chunk(_n_t, 1, 1, _chunk_setting, per_bytes=_per)
                    _dacc[0] = _elem_map(_kd, (_cells_t, _la_t), _chunk_v, scatter=(_dacc[0], _cd_t))
                    continue
                if _plan is not None:
                    # Scatter each CHUNK's element blocks straight into the compressed slots (the residual's
                    # own `scatter=` path), so the (n_cell, n_test, n_local) stack of every cell's block is
                    # never built. That stack -- and the copy XLA made of it -- was the largest mesh-sized
                    # buffer left in a march once the per-term patterns were fused: 2 x 36 MiB of the
                    # 16^3 P1/P1 Navier-Stokes tangent, growing with the cell count where the chunked
                    # scratch does not.
                    k = _blk_sizes[_nblk[0]]
                    n_t, n_l = int(cd_d[tfi].shape[1]), int(sel.shape[0])
                    inv_b = _inv_block(_plan, _nblk[0], _off[0], k, shape=(_n_t, n_t * n_l))
                    acc = _acc[0] if _acc[0] is not None else jnp.zeros((_plan[2],), dtype=local_all.dtype)
                    _acc[0] = _elem_map(
                        lambda c, la, _k=_ke: _k(c, la).reshape(-1),
                        (_cells_t, _la_t),
                        _chunk_v,
                        scatter=(acc, inv_b),
                    )
                    _off[0] += k
                    _nblk[0] += 1
                    continue
                Ke = _elem_map(  # (n_cell, n_test_tfi, n_local_all)
                    _ke,
                    (_cells_t, _la_t),
                    _chunk_v,
                )
                _cad_t = cad_d[:, sel] if _lc is None else cad_d[_lc][:, sel]
                _emit(
                    Ke.reshape(-1),
                    lambda _K=Ke, _r=_cd_t: jnp.broadcast_to(_r[:, :, None], _K.shape).reshape(-1),
                    lambda _K=Ke, _c=_cad_t: jnp.broadcast_to(_c[:, None, :], _K.shape).reshape(-1),
                    lambda _K=Ke, _ct=_cells_t: jnp.broadcast_to(_ct[:, None, None], _K.shape).reshape(-1),
                )
            if _verdicts_only:  # see `prime_diag_verdicts`
                return None
            if cell_coeffs:
                return _cc

            normals_dyn = _surface_normals(pts_dyn)  # differentiable facet normals under coordinate motion
            # A region tagged `follow_normals=True` uses the DEFORMED surface's normal instead: the
            # traction then rotates with the surface (a follower load) rather than staying put (a dead
            # load). Computed once, alongside, so an unmarked region is bit-identical to before.
            normals_fol = _deformed_normals(pts_dyn, u_flat) if _follow_tags else None
            _nrm_for = lambda _r: normals_fol if _r in _follow_tags else normals_dyn
            # Main-side values for every contact gap -- the residual's own gather, reused so the
            # assembled tangent linearizes the SAME function the residual evaluates.
            gap_um_j = {k: _gap_gather(u_flat, k, args) for k in _gap_tables}
            for region, face_ids, btyped in surface_work:
                fids = jnp.asarray(face_ids, dtype=jnp.int32)
                pcells = par_d[fids]
                lv = u_flat[cad_d[pcells]]  # (n_face, n_local_all)
                fcols = cad_d[pcells]  # (n_face, n_local_all)
                gslice = _gap_slices(region, fids, gap_um_j, args)  # {key: (g0, u_m)} or None
                # A CONSISTENT gap (re-paired tables) moves its closest point with the state: its weights
                # are re-derived here from the face's own local dofs and the paired main nodes' values, by
                # the residual's own `_cons_point`, so every block below differentiates through them.
                cin = {k: _cons_inputs(k, fids, u_flat, args) for k in (gslice or {}) if len(gslice[k]) > 2}

                def _cons_gap(k, la, g0f, ci, Um=None):
                    """``({k: (g0, u_m . Phi, d0)}, Phi)`` of a consistent gap on one face, from ``la``."""
                    _fi = _gap_tables[k]["field"]
                    us = la[loc_seg[_fi] : loc_seg[_fi + 1]].reshape(-1, vecs[_fi])[:, :dim]
                    um, d0, w = _cons_point(k, us, ci[0] if Um is None else Um, *ci[1:])
                    return {k: (g0f, um, d0)}, w

                for bcoeff, btfi in btyped:

                    def _kef(fi, la, gp=None, ci=None, _e=bcoeff, _t=btfi, _r=region, _p=pts_dyn, _n=None):
                        _n = _nrm_for(_r) if _n is None else _n

                        def _gp_at(v):
                            return {**gp, **{k: _cons_gap(k, v, gp[k][0], ci[k])[0][k] for k in ci}} if ci else gp

                        # gaps PACKED: the local block then carries d(traction)/du_s THROUGH the gap,
                        # exactly as `jax.linearize` of the residual would.
                        return jax.jacfwd(
                            lambda v: _surf_elem_res(
                                fi,
                                v,
                                _e,
                                _t,
                                _r,
                                t,
                                args,
                                _p,
                                _n,
                                _gp_at(v),
                                cells=cl_d,
                                cells_f=clf_d,
                                parent=par_d,
                                lface=lf_d,
                            )
                        )(la)

                    if gslice:
                        Kef = _elem_map(
                            _kef,
                            (fids, lv, gslice, cin),
                            _cell_chunk(int(fids.shape[0]), cd_d[btfi].shape[1], cad_d.shape[1]),
                        )
                    else:
                        Kef = _elem_map(  # (n_face, n_test_btfi, n_local_all)
                            _kef,
                            (fids, lv),
                            _cell_chunk(int(fids.shape[0]), cd_d[btfi].shape[1], cad_d.shape[1]),
                        )
                    _emit(
                        Kef.reshape(-1),
                        lambda _K=Kef, _t=btfi, _p=pcells: jnp.broadcast_to(cd_d[_t][_p][:, :, None], _K.shape).reshape(-1),
                        lambda _K=Kef, _f=fcols: jnp.broadcast_to(_f[:, None, :], _K.shape).reshape(-1),
                        lambda _K=Kef, _p=pcells: jnp.broadcast_to(_p[:, None, None], _K.shape).reshape(-1),
                    )

                    if gslice:
                        # ---- the gap's NONLOCAL blocks (same append order as the pattern hoist) ----
                        gs = _gap_static(region, face_ids, btfi, args)
                        n_q, vt, gk = gs["n_q"], gs["vt"], gs["key"]
                        # The weights are VALUES of the pairing, not its pattern: read live from `args`, so a
                        # step compiled once per pairing PATTERN (the per-time-step contact march) can take
                        # them as traced arguments. Only the node ids must be concrete.
                        g0_sl, um_sl, *_ = gslice[gk]
                        if gk in cin:
                            # Consistent: R_s(la, U) and the reaction R_m = -Phi(la, U) tau(la, U), with U the
                            # paired main facets' nodal values, differentiated whole -- the sliding term
                            # d(Phi)/du included. The blocks land on the same rows and columns as below.
                            n_face = int(fids.shape[0])
                            nk = int(cin[gk][3].shape[-1])

                            def _ksm(fi, la, g0f, ci, _e=bcoeff, _t=btfi, _r=region, _p=pts_dyn, _k=gk):
                                _n = _nrm_for(_r)
                                return jax.jacfwd(
                                    lambda U: _surf_elem_res(
                                        fi, la, _e, _t, _r, t, args, _p, _n, _cons_gap(_k, la, g0f, ci, U)[0]
                                    )
                                )(ci[0])  # (n_test, n_q, k, vt)

                            Ksm = _elem_map(
                                _ksm,
                                (fids, lv, g0_sl, cin[gk]),
                                _cell_chunk(n_face, cd_d[btfi].shape[1], n_q * nk * vt),
                            )
                            _emit(Ksm.reshape(-1), lambda _g=gs: _g["rows_sm"], lambda _g=gs: _g["cols_sm"])
                            if _gaps_in(bcoeff, region):

                                def _rm(la, U, fi, g0f, ci, _e=bcoeff, _t=btfi, _r=region, _k=gk):
                                    gp, w = _cons_gap(_k, la, g0f, ci, U)
                                    tau = _surf_elem_res(
                                        fi, la, _e, _t, _r, t, args, pts_dyn, normals_dyn, gp,
                                        test_vals=jnp.eye(n_q, dtype=lv.dtype),
                                    )  # fmt: skip
                                    return -jnp.einsum("qk,qv->qkv", w, jnp.asarray(tau).reshape(n_q, vt))

                                n_local_all = int(cad_d.shape[1])
                                d_ms = _elem_map(
                                    lambda fi, la, g0f, ci: jax.jacfwd(_rm, argnums=0)(la, ci[0], fi, g0f, ci),
                                    (fids, lv, g0_sl, cin[gk]),
                                    _cell_chunk(n_face, n_q * nk * vt, n_local_all),
                                )
                                _emit(d_ms.reshape(-1), lambda _g=gs: _g["rows_ms"], lambda _g=gs: _g["cols_ms"])
                                d_mm = _elem_map(
                                    lambda fi, la, g0f, ci: jax.jacfwd(_rm, argnums=1)(la, ci[0], fi, g0f, ci),
                                    (fids, lv, g0_sl, cin[gk]),
                                    _cell_chunk(n_face, n_q * nk * vt, n_q * nk * vt),
                                )
                                _emit(d_mm.reshape(-1), lambda _g=gs: _g["rows_mm"], lambda _g=gs: _g["cols_mm"])
                            continue
                        w_f = jnp.asarray(_gap_tb(gk, args)["w_full"])[np.asarray(face_ids, dtype=np.int64)]
                        d0_sl = jnp.zeros(um_sl.shape[:2] + (0,), um_sl.dtype)

                        def _gp(g0f, um, d0f):
                            return (g0f, um, d0f) if d0f.shape[-1] else (g0f, um)

                        # (s,m): jacfwd of the SAME face residual w.r.t. the gathered main values,
                        # chained through the frozen mortar weights to global main columns.
                        def _kem(fi, la, g0f, umf, d0f, _e=bcoeff, _t=btfi, _r=region, _p=pts_dyn, _n=None, _k=gk):
                            _n = _nrm_for(_r) if _n is None else _n
                            return jax.jacfwd(
                                lambda um: _surf_elem_res(fi, la, _e, _t, _r, t, args, _p, _n, {_k: _gp(g0f, um, d0f)})
                            )(umf)

                        Kem = _elem_map(  # (n_face, n_test, n_q, vt)
                            _kem,
                            (fids, lv, g0_sl, um_sl, d0_sl),
                            _cell_chunk(int(fids.shape[0]), cd_d[btfi].shape[1], n_q * vt),
                        )
                        d_sm = jnp.einsum("frqv,fqk->frqkv", Kem.reshape(Kem.shape[0], Kem.shape[1], n_q, vt), w_f)
                        _emit(d_sm.reshape(-1), lambda _g=gs: _g["rows_sm"], lambda _g=gs: _g["cols_sm"])

                        if _gaps_in(bcoeff, region):
                            # Reaction-row tangent: tau (the per-QP weighted traction via the identity
                            # test-table substitution -- the residual's own trick) linearized w.r.t.
                            # the parent-local dofs (m,s) and the gathered main values (m,m), scattered
                            # through the same -w weights the residual's reaction uses.
                            def _tau(fi, la, g0f, umf, d0f, _e=bcoeff, _t=btfi, _r=region, _k=gk):
                                out = _surf_elem_res(
                                    fi,
                                    la,
                                    _e,
                                    _t,
                                    _r,
                                    t,
                                    args,
                                    pts_dyn,
                                    normals_dyn,
                                    {_k: _gp(g0f, umf, d0f)},
                                    test_vals=jnp.eye(n_q, dtype=lv.dtype),
                                )
                                return jnp.asarray(out).reshape(n_q, vt)

                            n_local_all = int(cad_d.shape[1])
                            Dls = _elem_map(
                                lambda fi, la, g0f, umf, d0f: jax.jacfwd(lambda v: _tau(fi, v, g0f, umf, d0f))(la),
                                (fids, lv, g0_sl, um_sl, d0_sl),
                                _cell_chunk(int(fids.shape[0]), n_q * vt, n_local_all),
                            )
                            Dum = _elem_map(
                                lambda fi, la, g0f, umf, d0f: jax.jacfwd(lambda um: _tau(fi, la, g0f, um, d0f))(umf),
                                (fids, lv, g0_sl, um_sl, d0_sl),
                                _cell_chunk(int(fids.shape[0]), n_q * vt, n_q * vt),
                            )
                            n_face = int(fids.shape[0])
                            # (m,s): K[dof(f,q,K,v), parent_local] -= w[f,q,K] * dtau[f,q,v,local]
                            d_ms = -jnp.einsum("fqk,fqvl->fqkvl", w_f, Dls.reshape(n_face, n_q, vt, n_local_all))
                            _emit(d_ms.reshape(-1), lambda _g=gs: _g["rows_ms"], lambda _g=gs: _g["cols_ms"])
                            # (m,m): K[dof(q,K,v), dof(q2,K2,v2)] -= w[f,q,K] dtau[q,v,q2,v2] w[f,q2,K2]
                            d_mm = -jnp.einsum("fqk,fqvpw,fpl->fqkvplw", w_f, Dum.reshape(n_face, n_q, vt, n_q, vt), w_f)
                            _emit(d_mm.reshape(-1), lambda _g=gs: _g["rows_mm"], lambda _g=gs: _g["cols_mm"])

            if diag:
                return _dacc[0]
            if elements:
                if not data_l:
                    e = jnp.zeros((0,), jnp.int32)
                    return e, e, jnp.zeros((0,), u_flat.dtype), e
                cat = lambda xs, dt: jnp.concatenate(xs).astype(dt)  # noqa: E731
                return cat(rows_l, jnp.int32), cat(cols_l, jnp.int32), jnp.concatenate(data_l), cat(cell_l, jnp.int32)
            if _plan is not None:
                if _acc[0] is None:  # no terms -> empty operator
                    return jsparse.BCOO(
                        (jnp.zeros((0,), u_flat.dtype), jnp.zeros((0, 2), jnp.int32)),
                        shape=(total, total),
                        indices_sorted=True,
                        unique_indices=True,
                    )
                # ~12x fewer stored triplets, INSIDE the trace -- so it reaches the nonlinear Jacobian
                # and the per-step/parametric re-assemblies, not just eager assembly. The host-decided
                # plan makes this an O(nnz) scatter-add rather than an O(nnz log nnz) sort, which
                # matters because it runs once per Newton step / timestep / parameter value.
                return jsparse.BCOO(
                    (_acc[0], _plan[0]),
                    shape=(total, total),
                    indices_sorted=True,
                    unique_indices=True,
                )
            if not data_l:  # no terms -> empty operator
                return jsparse.BCOO(
                    (jnp.zeros((0,), u_flat.dtype), jnp.zeros((0, 2), jnp.int32)),
                    shape=(total, total),
                    indices_sorted=True,
                    unique_indices=True,
                )
            data = jnp.concatenate(data_l)
            if _idx_static is not None:
                idx = _idx_static
            else:  # pattern could not be hoisted -> rebuild it in-trace, uncompressed but correct
                idx = jnp.stack(
                    [jnp.concatenate(rows_l).astype(jnp.int32), jnp.concatenate(cols_l).astype(jnp.int32)], axis=1
                )
            return jsparse.BCOO((data, idx), shape=(total, total))

        # Published so a wrapper that APPENDS triplets (the Dirichlet row-replacement below) can
        # derive its own plan from the same pattern instead of re-deriving one that might disagree.
        # It must describe what `jacobian` ACTUALLY RETURNS -- the COMPRESSED pattern when a plan is
        # in force, not the raw one it was derived from. Publishing the raw pattern here silently
        # mismatched the wrapper's `inverse` against the compressed data length: the recurring shape
        # of bug in this repo is a representation changing while one of its readers does not move.
        def _static_idx_for(args=None):
            """The assembled pattern's published index array, for the pairing in ``args``.

            Consumed by :func:`_dirichlet_jac_rows` to plan the compression of the Dirichlet-augmented
            matrix. It has to follow the pairing for the same reason the pattern does.
            """
            _is, _pl, _ = _pattern(args)
            return _pl[0] if _pl is not None else _is

        jacobian._jno_static_idx_for = _static_idx_for  # type: ignore[attr-defined]

        _sem_cache: list = []

        def _sem_statics():
            """The spectral-element preconditioners' host structure of this problem's field (sem_precond.py)."""
            if not _sem_cache:
                from .sem_precond import sem_statics

                if len(fields) != 1 or _sumfact[0] is None or dynamic_topology:
                    raise ValueError(
                        "jno.precond.fdm_schwarz() / pmg() precondition ONE Q_k field (k >= 3, quadrilaterals or "
                        f"hexahedra, a fixed mesh); this problem has {len(fields)} field(s)"
                        + ("" if len(fields) != 1 or _sumfact[0] is not None else " of a lower degree or other cell")
                        + ". Use jno.precond.jacobi()."
                    )
                with jax.ensure_compile_time_eval():
                    _sem_cache.append(
                        sem_statics(_sumfact[0], np.asarray(cdofs[0]), vecs[0], _cell_type, int(fields[0]["order"]), total)
                    )
            return _sem_cache[0]

        jacobian.sem_statics = _sem_statics  # type: ignore[attr-defined]
        from .fem_utils import _MATRIX_FREE

        # A matrix-free build never assembles, so it never plans the pattern either (see `jacobian`'s
        # ``diag`` branch); `_jno_static_idx_for` still builds it on demand.
        jacobian._jno_static_idx = None if _MATRIX_FREE[0] else _static_idx_for()  # type: ignore[attr-defined]  -- frozen pairing
        return jacobian

    def _dirichlet_jac_rows(jac_fn, pairs):
        """Wrap an assembled-Jacobian callable so the constrained system is eliminated symmetrically —
        the matrix-level analogue of :func:`_apply_dirichlet_projected`.

        Two things must line up with that residual or Newton silently solves a different system: the
        tangent is evaluated at the **projected** state ``P(u)`` (which is where the residual samples
        the free form), and the constrained rows *and columns* are zeroed with a unit diagonal (which
        is what differentiating through the projection gives)."""
        if not pairs:
            return jac_fn
        dofs, _vals, _project = dirichlet_projection(pairs)

        # `bcoo_eliminate_dirichlet` zeroes the constrained rows and then APPENDS one (d, d, 1) triplet
        # per constrained DOF, so its output carries up to `len(dofs)` duplicates however well the
        # inner Jacobian was compressed. That count is static too: the union of the inner pattern with
        # the Dirichlet diagonal. Derived from the inner assembler's own published pattern so the two
        # cannot disagree; without it, fall back to leaving the appended duplicates in place.
        _inner_idx = getattr(jac_fn, "_jno_static_idx", None)
        _dir_plan = None
        if _inner_idx is not None:
            try:
                # From `pairs` -- Python ints -- NOT from `dofs`. Which DOFs are constrained is
                # structural, decided host-side before anything is traced, but `dirichlet_projection`
                # hands it back as a jnp array, and when this wrapper is built INSIDE a trace (which is
                # where it is built since the jacobian became a per-call wrapper) that array is a
                # tracer. `np.asarray` on it raised, the except below swallowed it, `_dir_plan` came out
                # None, and every Dirichlet duplicate survived -- 648 triplets for 616 unique pairs on
                # the 2-D fixture, exactly the 32 constrained DOFs. Eager assembly was unaffected, so
                # only the traced path silently lost its compression.
                _d_np = np.asarray([int(_p[0]) for _p in pairs], dtype=np.int64).reshape(-1)
                _dir_plan = compress_plan(
                    np.concatenate([np.asarray(_inner_idx), np.stack([_d_np, _d_np], axis=1)], axis=0)
                )
            except Exception:  # noqa: BLE001 -- no static plan available; correctness is unaffected
                _dir_plan = None

        def jac(u_flat):
            A = bcoo_eliminate_dirichlet(jac_fn(_project(u_flat)), dofs)
            # Same host-decided plan, so this is an O(nnz) scatter-add per Newton step, not a sort.
            return apply_compress_plan(A.data, _dir_plan, A.shape) if _dir_plan is not None else A

        return jac

    # -------------------------------------------------------------------------
    # Dirichlet pair builder
    # -------------------------------------------------------------------------

    def _drop_interface_only_nodes(bf: np.ndarray, bnodes: np.ndarray, pts_all: np.ndarray) -> np.ndarray:
        """Remove nodes that sit **only** on a non-conforming interface from the catch-all boundary.

        ``shape.regions(conforming=False)`` meshes each body independently, so the two sides of an
        interface are each a facet of exactly one cell -- topologically boundary, and correctly so.
        Semantically they are internal: a tie glues them. Without this filter a plain
        ``u(boundary) - g`` pins the interface, which silently solves two disconnected bodies. Measured
        on a tied 1x1x2 bar: ``u`` was **0.000000 at every interface node** and the peak sat at the
        unit-cube value 0.0555 instead of the correct 0.0705, converging to the wrong answer at every
        refinement rather than erroring.

        The test is *at least one non-interface facet*, not *not on an interface facet*: the ring where
        the interface meets the outer wall belongs to both and must stay pinned. A facet counts as
        interface when all its **vertices** (the first ``dim`` columns) lie on a registered ``"a|b.x"``
        region -- matched by coordinate, since a P2 assembly mesh renumbers relative to the P1 mesh the
        tags were built on, and its edge midpoints are absent from the tag point cloud entirely.
        """

        # ONLY the per-side tags of a non-conforming interface, ``"a|b.a"`` -- the suffix must be one of
        # the pair's own region names. A conforming ``"a|b"`` (or its disjoint components ``"a|b.0"``)
        # is shared by two cells and never appears among boundary facets anyway, but excluding it here
        # makes this filter a provable no-op on every existing domain rather than one that relies on
        # that: a wall triangle whose three vertices all happen to sit on the interface seam would
        # otherwise be dropped from the Dirichlet set.
        def _is_side(t: str) -> bool:
            head, dot, tail = t.rpartition(".")
            return bool(dot) and "|" in head and tail in head.split("|")

        sides = [t for t in (getattr(domain, "_interface_registry", {}) or {}) if _is_side(t)]
        regions = getattr(domain, "_boundary_regions", {}) or {}
        clouds = [np.asarray(regions[t].points) for t in sides if t in regions and regions[t].points is not None]
        if not clouds:
            return bnodes
        tol = 1.0e-9 * max(float(np.ptp(pts_all)) if pts_all.size else 1.0, 1.0)
        key = lambda a: {tuple(r) for r in np.round(np.asarray(a)[:, :dim] / max(tol, 1e-300)).astype(np.int64)}  # noqa: E731
        iface_keys = set().union(*(key(c) for c in clouds))
        node_keys = np.round(np.asarray(pts_all)[:, :dim] / max(tol, 1e-300)).astype(np.int64)
        on_iface = np.array([tuple(r) in iface_keys for r in node_keys], dtype=bool)
        # How many leading columns are the facet's VERTICES depends on the cell, not the dimension:
        # a simplex facet has `dim` of them, a quad edge 2 (= dim in 2-D, which is why this read
        # correctly until now), and a hexahedron's facet FOUR against a dim of 3. Taking `[:, :dim]`
        # there silently drops a corner, so a facet lying wholly on an interface could still test as
        # partly outside it and stay pinned.
        _n_fv = _face_table(cell_key)[1]
        verts = np.asarray(bf)[:, :_n_fv]
        outer = np.asarray(bf)[~on_iface[verts].all(axis=1)]
        if outer.size == 0:  # every boundary facet is an interface -> nothing to pin; leave as-is
            return bnodes
        return np.intersect1d(bnodes, unique_values(outer.reshape(-1)))

    def _boundary_node_ids(fidx: int, region: str) -> List[int]:
        """Boundary DOF-node ids of ``region`` for field ``fidx``, in the padded layout.

        Resolution runs on the field's REAL mesh (see ``mesh_data_real``) because the padded
        connectivity is not a mesh and a facet walk over it is meaningless; each real node found is
        then expanded to the ``1+M`` slots it owns. A Dirichlet condition therefore reaches the
        value and its covers alike -- which is what :func:`_cover_g` then tells apart, giving the
        covers zero rather than ``g``."""
        if _const_f[fidx]:
            return [0]  # a constant's one node: `U - g` pins it whatever region the term names
        real = _boundary_node_ids_real(fidx, region)
        blk = _cblk[fidx]
        if blk == 1:
            return real
        # On a straight boundary facet through node i, (x - x_i) is TANGENTIAL, so only the
        # tangential cover components enter the trace: pinning them keeps u = g; the NORMAL
        # component is the ∂u/∂n freedom and pinning it too is what capped the L2 rate at P1's
        # (measured: 1.86 with everything pinned, 3.02 when the pin is harmless). A cover slot m is
        # freed only when e_m is orthogonal to EVERY region tangent at the node -- an oblique facet
        # therefore frees nothing, which over-constrains but never violates the condition.
        tang = _region_tangent_dirs(fidx, region, real)
        out = []
        for r in real:
            out.append(int(r) * blk)  # the value slot, always
            ts = tang.get(int(r))
            for m in range(1, blk):
                e = np.zeros(dim)
                e[m - 1] = 1.0
                if ts is None or ts.size == 0 or float(np.abs(ts @ e).max()) > 1e-9:
                    out.append(int(r) * blk + m)
        return out

    def _region_tangent_dirs(fidx: int, region: str, real_ids) -> dict:
        """Unit tangent directions of ``region``'s boundary facets, per real node.

        Facets are taken from the UNPADDED mesh and restricted to those lying wholly in the region's
        node set. A node with no incident region facet (an interior point pin) gets no tangents, so
        all of its covers stay free -- a point constraint constrains the value, nothing else."""
        from ..._fem import _boundary_facets

        node_set = set(int(r) for r in real_ids)
        out: dict = {}
        bf = _boundary_facets(pts_f_real[fidx], cells_f_real[fidx], dim, fields[fidx]["order"], _cell_type)
        if bf is None:
            return out
        pts_r = pts_f_real[fidx]
        for facet in np.asarray(bf):
            vs = [int(v) for v in facet[:dim]]  # 2-D edge: 2 vertices; 3-D triangle: first 3
            if dim == 3:
                vs = [int(v) for v in facet[:3]]
            if not all(v in node_set for v in vs):
                continue
            edges = [pts_r[vs[a]] - pts_r[vs[0]] for a in range(1, len(vs))]
            for v in vs:
                acc = out.setdefault(v, [])
                for e in edges:
                    n = float(np.linalg.norm(e))
                    if n > 0:
                        acc.append(e / n)
        return {k: np.asarray(v) for k, v in out.items()}

    def _boundary_node_ids_real(fidx: int, region: str) -> List[int]:
        """Robust boundary-DOF-node ids of ``region`` for field ``fidx``, on the UNPADDED mesh.

        Boundary nodes are taken from the assembly mesh's boundary FACETS (a node on a boundary
        facet -- P2 edge-midpoints attached by coordinate), not a geometric containment test: the
        latter can miss a P2 midpoint sitting exactly on a face (the discrete proximity test catches
        the P1 vertices but not the new midpoint). The catch-all ``"boundary"`` region is every
        boundary-facet node; a named region filters those by its spatial predicate (exact even for an
        on-face midpoint) or, lacking one, by geometric containment -- but only ever among true
        boundary nodes, so an on-boundary node is never lost to a flaky test. Falls back to the
        plain predicate-over-all-nodes finder when there are no facets (degenerate mesh) or the
        boundary set is empty (e.g. an interior pin), which keeps interior Dirichlet points working.
        """
        from ..._fem import _boundary_facets

        pts_all = pts_f_real[fidx]
        # A named interior SUB-REGION (`domain.region(name, poly)`) pins its WHOLE node set (interior +
        # boundary), by point-in-polygon — not just its boundary nodes (which is empty for an interior
        # region and would silently drop the pin). This is the subdomain / domain-decomposition pin.
        ptags = getattr(domain, "_polygon_tags", {})
        if region in (getattr(domain, "_source_regions", {}) or {}) and ptags.get(region, (None,))[0] == "interior":
            return list(_region_node_ids_from_pts(domain, region, pts_all))
        # A volume sub-region or an internal interface has no boundary facets, so the facet path below
        # would resolve it to almost nothing. Take it from topology instead -- on the UNPADDED
        # connectivity, since a cover field's padded "cells" are a DOF layout, not a mesh.
        _topo = _region_node_ids_from_cells(domain, region, np.asarray(cells_f_real[fidx]))
        if _topo is not None:
            return [int(i) for i in _topo]
        bf = _boundary_facets(pts_all, np.asarray(cells_f_real[fidx]), dim, fields[fidx]["order"], _cell_type)
        if bf is None:
            return list(_region_node_ids_from_pts(domain, region, pts_all))
        # A locally refined (hanging-node) mesh is NON-CONFORMING, and "belongs to exactly one cell" is
        # false on it: across a 2:1 interface the coarse edge and both half-edges each belong to one
        # cell. Left in, they make the interface a boundary -- and since the aggregate "boundary" is
        # what a Dirichlet condition resolves through, the interface gets PINNED. Measured on a 4x4 grid
        # with four cells refined: 32 identity rows where 16 are the perimeter, and -Lap u = 1 came back
        # with a centre value of 0.0194 against 0.0737, with no error anywhere.
        _hang = getattr(domain, "_fem_hanging_nodes", None)
        if _hang:
            from .fem_refine import drop_covered_facets

            # n_v from the DIMENSION, not from the column count: an order-3 edge also has 4 columns
            bf = drop_covered_facets(np.asarray(bf), _hang, n_v=2 if dim == 2 else 4)
        bnodes = unique_values(np.asarray(bf).reshape(-1))
        if region == "boundary":
            bnodes = _drop_interface_only_nodes(np.asarray(bf), bnodes, pts_all)
        if region != "boundary":
            coords = pts_all[bnodes]
            pred = getattr(domain, "_tag_predicates", {}).get(region)
            if pred is not None:
                mask = np.asarray(pred(*(coords[:, i] for i in range(dim))), dtype=bool).reshape(-1)
            else:
                loc = domain._make_tag_location_fn(region)
                if loc is None:
                    return []
                from ...domain.boundary_region import map_points

                # batched: one vmap over every boundary node x every region facet was the build's peak
                mask = map_points(loc, coords, getattr(loc, "n_entities", 1)).astype(bool)
            bnodes = bnodes[mask]
        # A tag on a body's faces INSIDE a conforming mesh (`d.tag(name, where, region=body)` over part of
        # an interface): its nodes are not on any boundary facet, so the walk above finds only those that
        # also touch the outer boundary. Measured on two stacked squares: `T(seg) - 1` pinned 1 of the
        # segment's 11 nodes, silently. Add the body's nodes it shares with other cells (its surface
        # inside the mesh, P2 midpoints included: the field's own connectivity) where `where` holds.
        if region in (getattr(domain, "_interior_face_tags", ()) or ()):
            _body = (getattr(domain, "_tag_regions", {}) or {}).get(region)
            _pred = (getattr(domain, "_tag_predicates", {}) or {}).get(region)
            _cf = np.asarray(cells_f_real[fidx])
            _in = np.asarray(_cell_region_mask(domain, _body)).reshape(-1) > 0
            if _pred is None or _in.shape[0] != _cf.shape[0]:
                raise NotImplementedError(
                    f"Dirichlet on {region!r}: the faces of body {_body!r} inside the mesh could not be "
                    "resolved on this field's cells. Pin a whole interface tag (domain.interface_tags()) instead."
                )
            _surf = np.intersect1d(unique_values(_cf[_in]), unique_values(_cf[~_in]))
            _keep = np.asarray(_pred(*(pts_all[_surf, i] for i in range(dim))), dtype=bool).reshape(-1)
            bnodes = np.union1d(np.asarray(bnodes, dtype=np.int64), _surf[_keep])
        # `d.tag(..., region=...)`: keep only the nodes belonging to that body. Two coincident faces of
        # a non-conforming interface have identical coordinates, so the predicate above selects BOTH;
        # ownership is the only thing that separates them, and it lives in the node ids.
        _owner = (getattr(domain, "_tag_regions", {}) or {}).get(region)
        if _owner is not None and bnodes.size:
            # Ownership comes from the cells the assembler integrates over, expressed in THIS FIELD's
            # connectivity -- so it is order-agnostic. Resolving it against the P1 numbering instead
            # (which is what this did) cannot place a P2 edge midpoint at all: those nodes do not exist
            # in P1, so the intersection dropped every one of them and a region-scoped tag on a P2 field
            # had to be refused outright. `cells_f_all[fidx]` carries the midpoints, and a midpoint
            # belongs to the body whose cell it sits on, which is the same rule the vertices follow.
            own = _region_node_ids_from_cells(domain, _owner, np.asarray(cells_f_all[fidx]))
            if own is None:
                own = np.asarray(_region_node_ids(domain, _owner), dtype=np.int64)
            own = np.asarray(own, dtype=np.int64)
            if own.size == 0:
                raise ValueError(f"tag region {_owner!r} has no nodes on this mesh; cannot restrict {region!r}.")
            bnodes = np.intersect1d(bnodes, own)
            if bnodes.size == 0:
                raise ValueError(
                    f"tag({region!r}, region={_owner!r}) selected no nodes: the predicate and the body "
                    "do not overlap. Check the predicate reaches that body's surface."
                )
        # A `domain.tag` POINT SET (not a body's faces, not an interface) is the set of mesh nodes its
        # predicate selects, boundary and interior alike: a pin on it reaches every one of them. (A tag that
        # should pin a boundary only is written as a predicate that holds on the boundary only.) The boundary
        # walk above only ever finds the boundary part of it, so the set is taken over ALL the field's nodes.
        _pred = (getattr(domain, "_tag_predicates", {}) or {}).get(region)
        if (
            _pred is not None
            and region != "boundary"
            and _owner is None
            and region not in (getattr(domain, "_interior_face_tags", ()) or ())
        ):
            _sel = np.flatnonzero(np.asarray(_pred(*(pts_all[:, i] for i in range(dim))), dtype=bool).reshape(-1))
            if _sel.size == 0:
                raise ValueError(
                    f"jno.fem: the Dirichlet pin on tag {region!r} selects no node of the mesh: its predicate "
                    "holds at none of the mesh nodes. Widen the predicate or refine the mesh."
                )
            return [int(n) for n in _sel]
        if bnodes.size == 0:  # interior pin (no boundary facet matched) -> predicate over all nodes
            return list(_region_node_ids_from_pts(domain, region, pts_all))
        return [int(n) for n in bnodes]

    def _region_field_pins() -> List[Tuple[int, float]]:
        """``(dof, 0.0)`` for every DOF of a region field on a node outside its region.

        The node set comes from :func:`_region_node_ids_from_cells` on the field's own connectivity -- the
        same centroid classification the assembler integrates with -- so a node on the region's boundary
        (shared with a cell inside) is IN the region and stays free. A region this cannot resolve raises:
        pinning nothing would leave the field's outside DOFs in no equation, and pinning everything would
        solve for zero."""
        out: List[Tuple[int, float]] = []
        for fidx, f in enumerate(fields):
            region = f.get("region")
            if region is None:
                continue
            inside = _region_node_ids_from_cells(domain, region, np.asarray(cells_f_all[fidx]))
            if inside is None:
                known = sorted(
                    set(getattr(domain, "_source_regions", None) or {}) | set(getattr(domain, "_shape_regions", None) or {})
                )
                raise ValueError(
                    f"jno.fem: a field is declared on region={region!r}, which is not a named region of this "
                    f"domain (a shape part or a mesh-file volume). Known regions: {known}."
                )
            outside = np.ones(int(n_nodes_f[fidx]), dtype=bool)
            outside[np.asarray(inside, dtype=int)] = False
            vt = int(vecs[fidx])
            out.extend((int(offs[fidx] + nid * vt + c), 0.0) for nid in np.flatnonzero(outside) for c in range(vt))
        return out

    def _build_dirichlet_pairs() -> List[Tuple[int, float]]:
        from ..._fem import _eval_value_node_at, _is_temporal_value_node
        from ...trace import ModelCall

        pairs: List[Tuple[int, float]] = []
        tv_stash: List[Tuple[Any, Any, Any]] = []  # (dofs, value_node, coords) for time-varying g(x,t)
        # The DOFs of the rows whose held value rides the runtime args (a parameter or a net in the value).
        # They get no constant pair either, and a consumer that zeroes "the constrained rows" -- a nonlocal
        # `Coupling` -- must see them, or it adds its contribution onto the row's `u - g` and shifts the wall.
        args_dofs: List[int] = []
        # A field declared on one region (`d.unknown(..., region=R)`): its DOFs on every node outside R are
        # held at 0. First in the list, so a condition the problem states on such a node wins (last wins).
        pairs.extend(_region_field_pins())

        _bnodes_cache: Dict[Tuple[int, str], List[int]] = {}

        def _cached_bnodes(fidx: int, region: str) -> List[int]:
            key = (fidx, region)
            hit = _bnodes_cache.get(key)
            if hit is None:
                hit = _bnodes_cache[key] = _boundary_node_ids(fidx, region)
            return hit

        def _row_dofs(fidx, region, comp):
            vt = vecs[fidx]
            comps = range(vt) if comp is None else [int(comp)]
            return [int(offs[fidx] + nid * vt + c) for nid in _cached_bnodes(fidx, region) for c in comps]

        for _row_i, (field_key, region, comp, value, value_node) in enumerate(dirichlet_raw):
            fidx = field_index.get(field_key)
            if fidx is None:
                continue
            if _row_i in _dir_param_rows:
                # args-dependent value: (re-)formed per args in _dirichlet_pairs_at, never frozen here
                args_dofs.extend(_row_dofs(fidx, region, comp))
                continue
            # Time-varying Dirichlet g(x,t): no constant pair — stash (dofs, value_node, coords) so a
            # transient caller (e.g. the second-order augmented block) writes g(x_d, t) each step.
            if value_node is not None and _is_temporal_value_node(value_node):
                vt = vecs[fidx]
                pts_all = np.asarray(pts_f_all[fidx])
                nids = list(_cached_bnodes(fidx, region))
                coords = jnp.asarray(pts_all[np.asarray(nids, dtype=int)]) if nids else jnp.zeros((0, dim))
                per = _time_value_components(value_node, coords, vt, comp, region)
                if per == vt and vt > 1:
                    # g(x, t) evaluates to (n_nodes, vt): ONE entry whose DOFs are node-major, so every
                    # consumer's `g.reshape(-1)` lands component c of node k on DOF k*vt + c. Stashing it once
                    # per component with the whole flattened g wrote the wrong values (or the wrong count).
                    dofs = jnp.asarray([offs[fidx] + nid * vt + c for nid in nids for c in range(vt)], dtype=jnp.int32)
                    tv_stash.append((dofs, value_node, coords))
                else:  # a scalar g(x, t): the same value on each clamped component
                    for c in range(vt) if comp is None else [int(comp)]:
                        dofs = jnp.asarray([offs[fidx] + nid * vt + c for nid in nids], dtype=jnp.int32)
                        tv_stash.append((dofs, value_node, coords))
                continue
            _vn = _bare_node(value_node) if value_node is not None else None
            # A nodal DATA-field value (a `jno.np.parameter` carrying a field with NO optimizer — e.g. a
            # neighbour's field in a coupled/domain-decomposition solve) → gather its per-node values by
            # node index. Checked before the neural-coefficient branch so a bare data-field is a value,
            # not a runtime net profile.
            _field_vals = None
            if (
                isinstance(_vn, ModelCall)
                and getattr(_vn.model, "_is_parameter", False)
                and getattr(_vn.model, "_opt_fn", None) is None
            ):
                _field_vals = np.asarray(_vn.model.module.value).reshape(-1)
            elif _vn is not None and _is_neural_coefficient(_vn):
                args_dofs.extend(_row_dofs(fidx, region, comp))
                continue  # a net-valued Dirichlet is (re-)built per args in _dirichlet_pairs_at
            vt = vecs[fidx]
            pts_all = pts_f_all[fidx]
            nids = list(_cached_bnodes(fidx, region))
            # Evaluate g on ALL of the region's boundary nodes at once. Doing it per node meant one
            # traced evaluation and one device->host sync per node -- 14.6k of each on a 75k-node
            # mesh, and the largest single cost in assembly. ``_eval_value_node_at`` already takes a
            # batch of points (the initial-condition path below passes the whole array).
            pts = np.asarray(pts_all)[nids] if nids else np.zeros((0, np.asarray(pts_all).shape[-1]))
            if _field_vals is not None:
                gs = _real_dirichlet_values(np.asarray(_field_vals)[nids], region).astype(float)
            elif value_node is not None:
                # A matrix field's value (`g(z) * M`) is evaluated point by point: in a batch the
                # coordinates are (n, 1) columns, which do not broadcast against an n x n matrix (see
                # `_eval_value_node_at`). Its per-point result is then always (n_nodes, n*n).
                _pw = comp is None and len(tuple(fields[fidx].get("value_shape") or ())) >= 2
                _pw = _pw and len(nids) > 0
                raw = np.asarray(jnp.asarray(_eval_value_node_at(value_node, jnp.asarray(pts), pointwise=_pw)))
                _real_dirichlet_values(raw, region)  # refuse a complex g before any cast drops Im(g)
                # Does the result scale with the number of points? A CONSTANT profile returns the
                # same thing for any batch -- including a constant VECTOR like (gx, gy), whose size
                # can coincide with the node count -- so shape alone cannot tell. One extra
                # single-point evaluation settles it and costs nothing. (A pointwise evaluation always
                # scales, so it never needs the test.)
                one = None if _pw else np.asarray(jnp.asarray(_eval_value_node_at(value_node, jnp.asarray(pts[:1]))))
                if (not _pw and raw.shape == one.shape) or len(nids) == 0:
                    const = np.real(one).reshape(-1).astype(float)  # constant over the region: (n_values,)
                    gs = np.broadcast_to(const, (len(nids), const.size))
                else:
                    gs = np.real(raw).reshape(len(nids), -1).astype(float)  # (n_nodes, n_values)
                # EVERY component, not the first one broadcast to all: `u(wall) - (1.0, -0.5)` on a vector
                # field used to impose (1.0, 1.0) -- silently, steady and transient alike.
                gs = _dirichlet_value_columns(gs, vt, comp, region, fields[fidx])
            elif callable(value):
                gs = np.array([float(_real_dirichlet_values(value(p), region)) for p in pts], dtype=float)
            else:
                gs = np.full(len(nids), float(_real_dirichlet_values(value, region)))
            comps_range = range(vt) if comp is None else [int(comp)]
            gs = np.asarray(gs, dtype=float)
            for k, nid in enumerate(nids):
                for c in comps_range:
                    g = gs[k] if gs.ndim == 1 else gs[k, c if gs.shape[1] > 1 else 0]
                    pairs.append((offs[fidx] + nid * vt + c, _cover_g(fidx, nid, g)))
        # Expose the (dof, value) pairs for callers that compose their own system from native blocks
        # (e.g. the second-order-in-time augmented [u, v] block applies them to the 2N system itself).
        # The time-varying entries ride a companion stash: the caller writes g(x_d, t) (and, for a
        # second-order block, the velocity ġ) per step.
        domain._fem_native_dirichlet_pairs = pairs
        domain._fem_native_dirichlet_tv = tv_stash
        domain._fem_native_dirichlet_args_dofs = args_dofs
        _mask_cover_pins(pairs)
        _gauge_cover_modes(pairs)
        pairs[:] = _unique_dirichlet_pairs(pairs)  # in place: the stash above is this same list
        return pairs

    def _cover_g(fidx, nid, g):
        """The Dirichlet value for one padded DOF slot.

        A Dirichlet condition fixes the field VALUE. On a cover field the same mesh node also owns
        its cover coefficients, and those must go to **zero**, not to ``g`` -- otherwise the trace on
        the boundary is ``g + (x - x_i)·g/s`` rather than ``g``. The padded layout repeats each
        node's coordinates, so the region lookup finds every slot; this is where they are told
        apart, by their position within the node's block."""
        blk = _cblk[fidx]
        # NOT float(g): a net-valued condition (`u(top) - net(x)`) arrives as a traced JAX scalar, and
        # casting it raises ConcretizationTypeError -- which took down every `test_dirichlet_net_*`
        # case, plain Lagrange included, since blk == 1 came through here too. Pass the value along
        # and let the pair carry whatever it is; only the COVER slots need forcing, and to zero.
        return g if blk == 1 or (int(nid) % blk) == 0 else 0.0

    _cover_gauge_pins: List[Any] = []
    _cover_gauge_done = [False]

    def _mask_cover_pins(pairs):
        """Pin every cover DOF of a node the enrichment mask excludes.

        This is what makes ``p`` vary across the mesh. It needs no constraint equations and no
        interface bookkeeping: because enrichment rides the partition of unity, an enriched node
        beside an unenriched one already blends correctly, so switching a node off is just fixing
        its coefficients at zero. That is the whole reason interpolation covers are the cheap route
        to variable ``p`` -- a hierarchical basis would need the edge modes reconciled."""
        if _cover_mask is None:
            return
        for fidx, is_cov in enumerate(_cover):
            if not is_cov:
                continue
            n_real = int(np.asarray(pts_f_real[fidx]).shape[0])
            if _cover_mask.size != n_real:
                raise ValueError(
                    f"the enrichment mask has {_cover_mask.size} entries but field {fidx} has {n_real} "
                    f"nodes. The mask is one flag per MESH NODE (domain._fem_enriched_nodes, written by "
                    "jno.solve.enrich); a mismatch means it was built against a different mesh."
                )
            blk, vt = _cblk[fidx], int(vecs[fidx])
            off = set(int(i) for i in np.flatnonzero(~_cover_mask))
            for r in off:
                for m in range(1, blk):
                    base = offs[fidx] + (r * blk + m) * vt
                    for c in range(vt):
                        pairs.append((base + c, 0.0))

    def _gauge_cover_modes(pairs):
        """Remove the enrichment's exact null modes that the boundary conditions leave alive.

        The cover basis satisfies ``Σ h_i (x - x_i) ≡ 0``, so ``a_i = S·x_i + c`` (``S`` skew) is
        the zero FUNCTION -- ``dim(dim+1)/2`` modes per component. A mode dies when any pinned DOF
        carries a nonzero component of it; whatever survives makes the system singular without
        changing the field at all. So the fix is a GAUGE, exactly like a pressure pin: for each
        surviving mode, pin one more cover DOF (chosen by Gaussian pivoting so the set is
        independent) to zero. Every member of the solution family ``x* + Σ α_k v_k`` is the same
        physical field, and the gauge merely selects one -- measured and asserted in the tests, not
        assumed. The pins are recorded once and appended to every later pair collection."""
        if _cover_gauge_done[0]:
            pairs.extend(_cover_gauge_pins)
            return
        _cover_gauge_done[0] = True
        pinned = np.asarray(sorted({int(i) for i, _ in pairs}), dtype=np.int64)
        for fidx, is_cov in enumerate(_cover):
            if not is_cov:
                continue
            modes = cover_null_modes(pts_f_real[fidx], dim, n_comp=int(vecs[fidx])).astype(float)
            lo, hi = offs[fidx], offs[fidx + 1]
            loc_pin = pinned[(pinned >= lo) & (pinned < hi)] - lo
            # survivors: modes invisible to every existing pin
            alive = modes[np.abs(modes[:, loc_pin]).max(axis=1) < 1e-12] if loc_pin.size else modes
            if alive.shape[0] == 0:
                continue
            forbidden = set(int(x) for x in loc_pin)
            work = alive.copy()
            for _k in range(work.shape[0]):
                row = work[_k]
                cand = np.abs(row)
                if forbidden:
                    cand = cand.copy()
                    cand[list(forbidden)] = 0.0
                j = int(np.argmax(cand))
                if cand[j] < 1e-12:
                    raise ValueError(
                        "space='cover': could not complete the null-space gauge -- a surviving zero "
                        "mode has no free cover DOF left to pin. This should be unreachable; please "
                        "report the mesh and boundary conditions."
                    )
                _cover_gauge_pins.append((int(lo + j), 0.0))
                forbidden.add(j)
                for _l in range(_k + 1, work.shape[0]):  # eliminate so later picks stay independent
                    work[_l] = work[_l] - (work[_l][j] / row[j]) * row
        pairs.extend(_cover_gauge_pins)

    _static_dirichlet_cache: Dict[str, Any] = {}

    def _dirichlet_pairs_at(args):
        """Dirichlet ``(dof, value)`` pairs with the net-valued profiles evaluated from the runtime
        ``args`` (an unknown BC ``u(region) - net(x)``): the net is called on the region's boundary-node
        coordinates, so the value stays a differentiable JAX scalar and ``∂b/∂weights`` flows through the
        symmetric elimination. Non-net conditions reuse the concrete ``_build_dirichlet_pairs`` values."""
        a = args or {}
        # The concrete (non-net, non-parametric) pairs are ARG-INDEPENDENT, and rebuilding them here
        # is not just wasted work: this runs inside the traced Newton residual (`_np_hold(args)`),
        # where the host-side tag resolution in `_build_dirichlet_pairs` can meet traced state a
        # contact assembly stashed (measured: TracerArrayConversionError from the tag location fn on
        # a gap-carrying form). Built ONCE, on the first call -- which is always the eager dof-layout
        # probe `_dirichlet_pairs_at(_dir_static_args())`, outside any trace.
        if "pairs" not in _static_dirichlet_cache:
            _static_dirichlet_cache["pairs"] = _build_dirichlet_pairs()
        pairs = list(_static_dirichlet_cache["pairs"])
        for _row_i, (field_key, region, comp, value, value_node) in enumerate(dirichlet_raw):
            fidx = field_index.get(field_key)
            if fidx is None:
                continue
            _vn = _bare_node(value_node) if value_node is not None else None
            if _row_i in _dir_param_rows:
                # A trainable parameter in the value (`u(top) - g`, `u(top) - g*profile(x)`): evaluate
                # the value NODE at the boundary nodes with the args-substituted parameter, so the held
                # value stays a traced JAX scalar and ∂b/∂g (steady) / ∂step/∂g (transient) flows --
                # the same contract as the net branch below. `_eval_value_node_at(params=...)` is the
                # existing parametric-coefficient evaluator; no bespoke walker.
                #
                # The node LAYOUT is static per (field, region) and memoized from the first (eager)
                # call: this body re-runs inside the traced Newton residual, where the host tag
                # resolution behind `_boundary_node_ids` can meet traced state (measured on a
                # gap-carrying form: TracerArrayConversionError out of the tag location fn).
                from ..._fem import _eval_value_node_at as _eval_at

                vt = vecs[fidx]
                _lk = ("layout", fidx, region)
                if _lk not in _static_dirichlet_cache:
                    pts_all = np.asarray(pts_f_all[fidx])
                    nid_list = list(_boundary_node_ids(fidx, region))
                    _static_dirichlet_cache[_lk] = (
                        nid_list,
                        pts_all[np.asarray(nid_list, dtype=np.int64)] if nid_list else np.zeros((0, dim)),
                    )
                node_ids, pts = _static_dirichlet_cache[_lk]
                if _coord_specs and node_ids:
                    pts = _moved_dof_points(fidx, a)[jnp.asarray(node_ids, dtype=jnp.int32)]
                from ..._fem import _follows_moving_mesh

                # a runtime nodal field (`_runtime_field`) reads its own values at these boundary nodes
                a_here, a_one = dict(a), dict(a)
                for _pn, _pnode in _dir_param_exprs.items():
                    _pb = _bare_node(_pnode)
                    if getattr(getattr(_pb, "model", None), "_runtime_field", False) and _pn in a:
                        if vecs[fidx] != 1 or len(np.asarray(pts_f_all[fidx])) != int(np.prod(jnp.shape(a[_pn]))):
                            raise NotImplementedError(
                                "jno.fem: an interface value read as a nodal field needs a scalar P1 field "
                                "on the side that takes it as its essential condition."
                            )
                        _ids = jnp.asarray(node_ids, dtype=jnp.int32)
                        a_here[_pn] = jnp.asarray(a[_pn]).reshape(-1)[_ids]
                        a_one[_pn] = a_here[_pn][:1]
                with _follows_moving_mesh():  # `pts` are the moved boundary nodes (or nothing moves)
                    raw = jnp.asarray(_eval_at(value_node, jnp.asarray(pts), params=a_here)).reshape(-1)
                    # Constant vs spatial profile: a constant returns the same shape for ANY batch (the
                    # static-path trick) -- one extra single-point evaluation decides, shapes are static.
                    one = jnp.asarray(_eval_at(value_node, jnp.asarray(pts[:1]), params=a_one)).reshape(-1)
                if raw.shape == one.shape or not node_ids:
                    gtab = jnp.broadcast_to(one.reshape(1, -1), (len(node_ids), one.size))
                else:
                    gtab = raw.reshape(len(node_ids), -1)
                # one column per clamped component, as the static path: a vector value used to be cut to its first
                # component and imposed on all of them (`u(b) - (0, a y)` imposed 0 -- the parameter never arrived)
                n_values = int(gtab.shape[1])
                if n_values != 1 and not (comp is None and n_values == vt):
                    _dirichlet_value_columns(np.zeros((1, n_values)), vt, comp, region)  # the shape error, if one
                    raise NotImplementedError(
                        f"jno.fem: the Dirichlet value on {region!r} holds a parameter and {n_values} values per point "
                        "on a symmetric field; prescribe it per component, `u(region)[i] - g_i`."
                    )
                for i, nid in enumerate(node_ids):
                    for c in range(vt) if comp is None else [int(comp)]:
                        g_ic = gtab[i, 0] if n_values == 1 else gtab[i, c]
                        pairs.append((offs[fidx] + nid * vt + c, _cover_g(fidx, nid, g_ic)))
                continue
            if _vn is None or not _is_neural_coefficient(_vn):
                continue
            vt = vecs[fidx]
            pts_all = np.asarray(pts_f_all[fidx])
            node_ids = _boundary_node_ids(fidx, region)
            module = a.get(_neural_coefficient_name(_vn), _vn.model.module)
            coords = jnp.asarray(pts_all[np.asarray(node_ids, dtype=np.int64)])  # (n_bnodes, dim)
            n_in = len(_vn.args)  # net(xb, yb[, zb]) -> per-coordinate columns (foundax MLP arity)
            gvals = jnp.asarray(module(*[coords[:, i : i + 1] for i in range(n_in)])).reshape(-1)
            for i, nid in enumerate(node_ids):
                for c in range(vt) if comp is None else [int(comp)]:
                    pairs.append((offs[fidx] + nid * vt + c, _cover_g(fidx, nid, gvals[i])))
        return pairs

    def _build_dirichlet_tv_entries():
        """Time-varying Dirichlet ``g(x, t)`` entries: a list of ``(dofs, value_node, coords)`` for each
        ``dirichlet_raw`` whose value carries the temporal variable. The transient block evaluates
        ``g`` at ``coords`` and time ``t`` each step (``_eval_value_node_at_time``) and writes it onto
        ``dofs`` in the forcing. The constant-valued conditions are returned separately as ordinary
        pairs (their ``t``-independent value goes in the affine bias)."""
        from ..._fem import _eval_value_node_at, _is_temporal_value_node

        const_pairs: List[Tuple[int, float]] = []
        tv_entries: List[Tuple[Any, Any, Any]] = []
        for field_key, region, comp, value, value_node in dirichlet_raw:
            fidx = field_index.get(field_key)
            if fidx is None:
                continue
            vt = vecs[fidx]
            pts_all = np.asarray(pts_f_all[fidx])
            nids = _boundary_node_ids(fidx, region)
            comps_range = range(vt) if comp is None else [int(comp)]
            if value_node is not None and _is_temporal_value_node(value_node):
                coords = jnp.asarray(pts_all[np.asarray(nids, dtype=int)]) if nids else jnp.zeros((0, dim))
                if _time_value_components(value_node, coords, vt, comp, region) == vt and vt > 1:
                    # One node-major entry for a vector g(x, t): see `_build_dirichlet_pairs`.
                    dofs = jnp.asarray([offs[fidx] + nid * vt + c for nid in nids for c in range(vt)], dtype=jnp.int32)
                    tv_entries.append((dofs, value_node, coords))
                    continue
                for c in comps_range:
                    dofs = jnp.asarray([offs[fidx] + nid * vt + c for nid in nids], dtype=jnp.int32)
                    tv_entries.append((dofs, value_node, coords))
                continue
            for nid in nids:
                p = pts_all[nid]
                if value_node is not None:
                    gv = np.asarray(jnp.asarray(_eval_value_node_at(value_node, jnp.asarray(p)[None]))).reshape(1, -1)
                    gv = np.asarray(_dirichlet_value_columns(gv.astype(float), vt, comp, region, fields[fidx])).reshape(-1)
                elif callable(value):
                    gv = np.array([float(value(p))])
                else:
                    gv = np.array([float(value)])
                for c in comps_range:
                    g = float(gv[c] if gv.size > 1 else gv[0])  # every component, not the first one broadcast
                    const_pairs.append((offs[fidx] + nid * vt + c, _cover_g(fidx, nid, g)))
        return const_pairs, tv_entries

    # -------------------------------------------------------------------------
    # Mode detection
    # -------------------------------------------------------------------------

    all_terms = list(volume_terms) + [t for ts in boundary_terms.values() for t in ts]
    zeros = jnp.zeros(total)

    # Publish the FREE (pre-Dirichlet) residual factory so `FEM.eval` can assemble an arbitrary weak
    # term at a solution. Every solve path elimination-mutates its own copy -- symmetric elimination for
    # the linear system, row replacement for Newton -- which zeroes exactly the rows a reaction/flux
    # readout needs. Snapshotted onto the FEM in `_finalize`, like the field keys and DOF points.
    #
    # Published HERE, before the transient branch returns, not after it: a transient build used to leave
    # it unset, so `fem.eval` refused every transient problem, and a transient build on a domain that had
    # earlier hosted a steady one would have snapshotted THAT build's stale factory.
    domain._fem_native_term_residual = _make_residual
    # Whether the FACET tables exist, so a later `fem.eval` of a surface term says so rather than failing
    # deep inside the element kernel on `NoneType` unpacking. This tracks `face_tables_per_field`, which
    # is built for every cell type that HAS a facet rule -- NOT only when the form carries a boundary
    # term. Gating it on `bool(boundary_terms)` (as the tables once were) refused a surface readout, or a
    # boundary functional, that the tables can serve.
    domain._fem_native_has_facet_tables = face_tables_per_field[0] is not None
    # Cleared on every build, set by the steady route only: a transient build on a domain that earlier
    # hosted a steady one must not inherit THAT build's functional factory.
    domain._fem_native_term_functional = None
    domain._fem_native_element_triplets = None
    domain._fem_native_step_triplets = None
    domain._fem_native_structure = None

    # === transient (Mu̇ + Au = c or M u̇ + R(u) = 0) ===
    if ic_residuals or any(_contains_temporal_derivative(t) for t in all_terms):
        from ..._fem import _bare, _essential_spec, _eval_value_node_at, _field_key_of
        from .backend_blocks import SemidiscreteTimeBlock
        from .time_route import (
            _infer_time_window,
            _replace_temporal_with_backward_euler,
            _strip_temporal_trial_derivative,
        )

        sub_signed = [
            _apply_sign(domain, sign, sub) for bare in volume_terms for sign, sub in _split_additive_terms(domain, bare)
        ]
        from .weak_form_helpers import refuse_mixed_temporal_group

        for _t in sub_signed:
            refuse_mixed_temporal_group(_t, where="jno.fem")
        temporal = [t for t in sub_signed if _contains_temporal_derivative(t)]
        spatial = [t for t in sub_signed if not _contains_temporal_derivative(t)]
        from .time_route import refuse_nonlinear_in_rate

        for _t in temporal:
            refuse_nonlinear_in_rate(_t)
        if not temporal:
            raise ValueError(
                "jno.fem (native): an initial condition was provided but no temporal term "
                "(e.g. ``inner(u.t, v)``) was found in the volume weak form."
            )
        # A trainable net on the u̇ term. A COORDINATE ``net(x)`` (an unknown density ``rho(x)*u_t``) keeps
        # the mass a *matrix* -- just parametric in the weights -- so it is re-assembled from ``args`` each
        # step (``mass_fn`` below). A SOLUTION-DEPENDENT ``net(u)`` would make the mass itself nonlinear
        # (``C(u)*u_t``), which the semidiscrete matrix form cannot express -- reject that.
        _parametric_mass = collect_neural_slots(temporal).any_trainable
        if _parametric_mass and any(_is_obviously_nonlinear_in_unknown(domain, t) for t in temporal):
            raise NotImplementedError(
                "jno.fem (native): a solution-dependent neural coefficient net(u) on the mass (u_t) term is a "
                "nonlinear mass C(u)*u_t, which the semidiscrete matrix form cannot express. A coordinate "
                "net(x) mass coefficient (an unknown density) is supported."
            )

        mass_terms = [_strip_temporal_trial_derivative(t) for t in temporal]
        # Mass matrix: volume only (no boundary); spatial residual: volume + boundary
        _mass_jac = _make_jacobian(mass_terms)
        from .fem_utils import _MATRIX_FREE

        # `jno.fem(matrix_free=True)` builds no mass matrix on the linear march it covers (below); every other
        # branch assembles it as before.
        M = None if _MATRIX_FREE[0] else _mass_jac(zeros)
        spatial_res = _make_residual(spatial, boundary_terms)
        spatial_jac = _make_jacobian(spatial, boundary_terms)

        t0, t1, dt = _infer_time_window(domain)
        common = dict(
            backend="transient",
            mode="implicit",
            time_order=1,
            spatial_kind="weak_form",
            state0=None,
            t0=t0,
            t1=t1,
            dt=dt,
            eval_context=getattr(domain, "_fem_eval_context", {}) or {},
        )

        # --- initial state: nodal interpolation (exact for Lagrange). ``params`` re-forms a net-valued IC
        # ``u(initial) - net(x)`` from the runtime weights; ``None`` (no IC net) is byte-identical to the
        # old eager build. When an IC net is present the closure also rides the block as ``state0_fn`` so
        # ``∂traj/∂weights`` flows through the initial state. ---
        def _cover_state0(s0, fidx, comp, u0_node, params):
            """Interpolate the IC INTO THE ENRICHED SPACE rather than onto the node values alone.

            A cover node carries its value ``u_i`` AND coefficients ``a_i`` multiplying
            ``(x - x_i)/s_i``, and the element's own identity -- the one its patch test asserts -- is
            ``a_i = 1/2 grad g(x_i) * s_i``. The plain nodal path below writes ``g(x_i)`` into every
            slot of the node, which hands the cover coefficients a function value where a scaled
            GRADIENT belongs. That is not a small inconsistency: measured on the heat benchmark it
            starts the march at L2 1.9e-01 where this interpolation reaches 5.2e-03, and worse than
            simply leaving the covers at zero (8.5e-02). It is unrecoverable rather than merely
            inaccurate, because the enriched DOFs are stiff -- the generalized spectrum splits into 2
            value-dominated modes (lambda 2.0-5.0) and 55 cover-dominated ones (up to 184.6), so
            backward Euler damps the bad start by 1/(1 + dt*lambda) and annihilates it in a single
            step (measured: the cover coefficients collapse to 0.17 of their initial size while the
            values correctly go to 0.8516 against an exact 0.8624).

            The gradient comes from a JVP, not a symbolic derivative: the IC value is evaluated
            POINTWISE, so a tangent moving every node along ``e_k`` returns ``dg/dx_k`` at every node
            in one pass -- and it keeps the initial state differentiable in a net-valued IC's weights,
            which is the contract ``state0_fn`` exists to honour.
            """
            blk, vv = _cblk[fidx], int(vecs[fidx])
            xr = jnp.asarray(pts_f_real[fidx])[:, :dim]
            n_real = int(xr.shape[0])

            def _at(P):
                return jnp.reshape(jnp.asarray(_eval_value_node_at(u0_node, P, params=params, t=t0)), (-1,))

            def _as_nodal(v):
                if v.size == 1:
                    return jnp.full((n_real, vv), v.reshape(-1)[0])
                if v.size == vv:
                    return jnp.broadcast_to(v.reshape(1, vv), (n_real, vv))
                return v.reshape(n_real, vv)

            scale = jnp.asarray(_cover_scale_j).reshape(-1)[:n_real, None]
            slots = [_as_nodal(_at(xr))]
            for k in range(dim):
                tangent = jnp.zeros_like(xr).at[:, k].set(1.0)
                slots.append(0.5 * _as_nodal(jax.jvp(_at, (xr,), (tangent,))[1]) * scale)
            block = jnp.stack(slots, axis=1)  # (n_real, blk, vv) -- node-major, slot, component
            if comp is None:
                return s0.at[offs[fidx] : offs[fidx + 1]].set(block.reshape(-1))
            idx = offs[fidx] + (jnp.arange(n_real)[:, None] * blk + jnp.arange(blk)[None, :]) * vv + int(comp)
            return s0.at[idx.reshape(-1)].set(block[:, :, int(comp)].reshape(-1))

        def _state0_at(params=None):
            s0 = zeros
            for ic in ic_residuals:
                comp, u0_node = _essential_spec(_bare(ic))
                fidx = field_index.get(_field_key_of(ic))
                if fidx is None:
                    raise ValueError("jno.fem (native): IC does not match any known trial field.")
                if _cover[fidx]:
                    # An enriched field's slots are not all values -- see `_cover_state0`.
                    s0 = _cover_state0(s0, fidx, comp, u0_node, params)
                    continue
                pts_ic = pts_f_all[fidx]  # (n_nodes_f[fidx], 2)
                if _coord_specs and params is not None and _reads_position(u0_node):
                    pts_ic = _moved_dof_points(fidx, params)  # a moving mesh: u0(x) where the nodes are now
                nn, vv = n_nodes_f[fidx], vecs[fidx]
                from ..._fem import _follows_moving_mesh

                with _follows_moving_mesh():  # the moved nodes when the mesh moves (state0_fn re-forms it)
                    raw = jnp.reshape(
                        jnp.asarray(_eval_value_node_at(u0_node, jnp.asarray(pts_ic), params=params, t=t0)), (-1,)
                    )
                if comp is None and fields[fidx].get("symmetric"):
                    raw = _symmetric_ic_values(raw, int(tuple(fields[fidx]["value_shape"])[0]), nn)
                if comp is not None:
                    # Per-component IC (e.g. ``u(initial)[0] - g0``): set just component ``comp`` at every
                    # node of the field. ``raw`` is the per-node value (or a single constant to broadcast).
                    vals = jnp.broadcast_to(raw, (nn,)) if raw.size == 1 else raw.reshape(nn)
                    idx = offs[fidx] + jnp.arange(nn) * vv + int(comp)
                    s0 = s0.at[idx].set(vals)
                else:
                    # Whole-field IC. A constant evaluates to a single value (no coordinate Variables to
                    # sample) -> broadcast to every node; a per-component constant broadcasts across nodes;
                    # otherwise it is the per-node field already.
                    if raw.size == 1:
                        u0_vals = jnp.full((nn, vv), raw[0])
                    elif raw.size == vv:
                        u0_vals = jnp.broadcast_to(raw[None, :], (nn, vv))
                    else:
                        u0_vals = raw.reshape(nn, vv)
                    s0 = s0.at[offs[fidx] : offs[fidx + 1]].set(u0_vals.reshape(-1))
            return s0

        common["state0"] = _state0_at(_ic_static_args or None)
        # re-formed from args when a net or a trainable parameter is in the IC, or when the mesh moves under
        # a position-dependent IC
        _ic_moves = bool(_coord_specs) and any(_reads_position(_essential_spec(_bare(ic))[1]) for ic in ic_residuals)
        if _ic_static_args or _ic_moves:
            common["state0_fn"] = _state0_at

        dirichlet_pairs = _build_dirichlet_pairs()
        d_dofs = jnp.asarray([p[0] for p in dirichlet_pairs], dtype=jnp.int32) if dirichlet_pairs else None
        d_vals = jnp.asarray([p[1] for p in dirichlet_pairs], dtype=zeros.dtype) if dirichlet_pairs else None

        # Time-varying essential values g(x, t). `_build_dirichlet_pairs` keeps them OUT of the constant pairs
        # and stashes (dofs, value node, coords) instead, so every branch below must either thread them or
        # refuse: a branch that only reads `d_dofs` drops the condition, and the boundary then marches as if
        # it were free -- a plausible trajectory with nothing to flag it.
        from ..._fem import _eval_value_node_at_time, _follows_moving_mesh

        _tv_entries_t = list(getattr(domain, "_fem_native_dirichlet_tv", []) or [])
        tv_dofs = jnp.concatenate([jnp.asarray(e[0], dtype=jnp.int32) for e in _tv_entries_t]) if _tv_entries_t else None

        def _tv_hold(t, args=None, _tv=_tv_entries_t):
            """``g(x_d, t)`` on every time-varying Dirichlet DOF, in ``tv_dofs`` order. ``args`` carries a
            trainable parameter of the value (``u(wall) - a*sin(t)``), so the held value is differentiable in
            it; ``None`` reads the stored values. On a moving mesh a value that reads position is here only
            for a side the march holds still (`_held_still`), so its stored coordinates are where it is."""
            with _follows_moving_mesh():
                return jnp.concatenate(
                    [jnp.reshape(jnp.asarray(_eval_value_node_at_time(n, c, t, params=args)), (-1,)) for _d, n, c in _tv]
                )

        # Every row that carries a condition instead of an equation: constant and time-varying alike.
        if tv_dofs is None:
            row_dofs = d_dofs
        else:
            row_dofs = tv_dofs if d_dofs is None else jnp.concatenate([d_dofs, tv_dofs])

        # The rows whose held value is re-formed from the runtime args -- a net- or parameter-valued Dirichlet
        # `u(wall) - net(x)` / `u(wall) - g` -- are NOT in `d_dofs`: `_build_dirichlet_pairs` skips them so their
        # value is never frozen. Anything that clears "the Dirichlet rows" from `d_dofs` alone therefore leaves
        # theirs standing. The per-step parametric mass did exactly that: next to a trainable density
        # `rho(x) u_t`, the wall row kept its mass and read `M_dd (u⁺ - u)/dt + u⁺ = g`, a condition softened into
        # a relaxation (~0.1 off g after the first step, decaying), with nothing to flag it. This is the full
        # set -- constant and args-dependent -- the branches below build for their own rows.
        const_dofs = (
            jnp.asarray([p[0] for p in _dirichlet_pairs_at(_dir_static_args())], dtype=jnp.int32)
            if _dir_args_dependent
            else d_dofs
        )

        def _zero_mass_rows(Mx, _d=const_dofs, _t=tv_dofs):
            """The mass with no time derivative on a constrained DOF.

            A constant condition zeroes its row AND column, as it always has. A time-varying one zeroes only
            its ROW: its column is what gives each free row its share of the boundary's rate, ``M_fd·ġ``,
            through ``M (u⁺ - u)/dt`` -- the boundary value moves from ``g(tⁿ)`` to ``g(tⁿ⁺¹)`` inside the
            step. Zeroing it would drop that term from every interior equation next to a moving boundary.
            (The linear block keeps the columns for the same reason.)"""
            if _d is not None:
                Mx = bcoo_zero_rows_cols(Mx, _d)
            return Mx if _t is None else bcoo_zero_rows(Mx, _t)

        # ---- STATE-DEPENDENT (nonlinear) MASS: ``c(u)·u_t`` with a coefficient depending on the unknown.
        # The fixed ``M = _mass_jac(zeros)`` freezes ``c`` at ``u=0`` (silently wrong; see jno-fem-hard-limits).
        # Reformulate each temporal term to backward-Euler *residual* form ``c(u)·(u − u_prev)·v`` — with
        # ``u_prev`` the previous step's nodal values delivered per step on the load-path channel — so the
        # ordinary residual/Jacobian assembly captures the exact mass action ``M(u)(u−u_prev)`` AND its exact
        # ``∂/∂u`` (both the ``M`` block and the ``∫c′(u)(u−u_prev)·v`` coefficient coupling). The ``1/dt``
        # factor is applied by the stepper. Backward Euler (θ=1) only; scalar fields only (load-path is scalar).
        _nonlinear_mass = (not _parametric_mass) and any(
            _is_obviously_nonlinear_in_unknown(domain, mt) for mt in mass_terms
        )
        if not (_parametric_mass or _nonlinear_mass):
            # A march's cells, per field of the step operator: the mass's and the spatial tangent's (at a state
            # and a time); `deflation.element_triplets` combines them as the step does. A mass that changes
            # (a runtime coefficient, c(u)) has no fixed cell matrices, so it stays None.
            domain._fem_native_step_triplets = lambda u=None, t=0.0: (
                _mass_jac(zeros, 0.0, None, elements=True),
                spatial_jac(zeros if u is None else jnp.asarray(u), t, None, elements=True),
            )
            domain._fem_native_structure = lambda args=None: jnp.concatenate(
                [_mass_jac(zeros).indices, spatial_jac(zeros, 0.0, args).indices]
            )
        prev_state_slices: List[Tuple[int, int, int, int]] = []  # (frozen_id, dof_start, dof_stop, n_components)
        mass_res_bc = mass_jac_bc = None
        if _nonlinear_mass:
            from ...trace import PrevStateField as _PrevStateField

            _prev_by_field: Dict[Any, Any] = {}

            def _prev_for(trial, _cache=_prev_by_field):
                fkey = trial.field_key
                pf = _cache.get(fkey)
                if pf is None:
                    fidx = field_index[fkey]
                    pf = _PrevStateField(trial)
                    _cache[fkey] = pf
                    # The prev-state field carries the source field's OWN key/basis, so it resolves the field's
                    # own shape data (P1 or P2, scalar or vector) — no P1 aliasing (unlike a load-path field).
                    _path_conn[pf.frozen_id] = cells_f_j[fidx]  # the field's own vertex connectivity
                    _path_conn_fidx[pf.frozen_id] = fidx
                    # (frozen_id, dof-slice into the flat state, n_components) — the step delivers this slice
                    # reshaped to (n_nodes, vec) on the load-path channel each backward-Euler step.
                    prev_state_slices.append((int(pf.frozen_id), int(offs[fidx]), int(offs[fidx + 1]), int(vecs[fidx])))
                return pf

            temporal_be = [_replace_temporal_with_backward_euler(t, _prev_for) for t in temporal]
            _mass_res_raw = _make_residual(temporal_be)  # ∫ c(u)·(u − u_prev)·v  (volume only; mass has no boundary)
            _mass_jac_raw = _make_jacobian(temporal_be)

            # Rows only, constant and time-varying alike: the mass ACTION `c(u)(u - u_prev)` on a free row keeps
            # its boundary columns either way, which is what carries a moving boundary's rate into it.
            def mass_res_bc(u, t, args=None, _d=row_dofs, _f=_mass_res_raw):
                R = jnp.asarray(_f(jnp.asarray(u), t, args)).reshape(-1)
                return R if _d is None else R.at[_d].set(0.0)  # a constrained DOF carries no mass equation

            def mass_jac_bc(u, t, args=None, _d=row_dofs, _f=_mass_jac_raw):
                J = _f(jnp.asarray(u), t, args)
                return J if _d is None else bcoo_zero_rows(J, _d)

        # Parametric mass ``mass_fn(t, args)`` (unknown density net(x)*u_t): re-assemble M from args each
        # step with EVERY Dirichlet row zeroed, args-dependent ones included (a constrained DOF carries no time
        # derivative; see `const_dofs`, and `_zero_mass_rows` for the columns). ``None`` keeps the static
        # ``M_bc`` for a non-parametric mass.
        def _mass_cb(t, args=None):
            return _zero_mass_rows(_mass_jac(zeros, t, args))

        # A mass-only nonlinearity (state-dependent mass) also requires the nonlinear step path, even when
        # every spatial term is linear — the mass action lives in the residual there (``mass_residual``).
        # The SURFACE terms count too: they are part of the spatial residual (`_make_residual(spatial,
        # boundary_terms)`), and a contact law `max(0, -k g)` on a face lives there. Judged on the volume terms
        # alone, such a form was assembled linear at u = 0, where the penalty is off, and never acted.
        nonlinear = _nonlinear_mass or any(
            _is_obviously_nonlinear_in_unknown(domain, t) for t in itertools.chain(spatial, *boundary_terms.values())
        )
        _mf_linear = (
            _MATRIX_FREE[0]
            and not nonlinear
            and not _parametric_mass
            and tv_dofs is None
            and not (runtime_parameter_tags or neural_param_names or _dir_args_dependent or _ic_static_args or _coord_specs)
        )
        if _mf_linear:
            # ---- matrix-free linear march (``jno.fem(matrix_free=True)``): the same block as the linear branch
            # at the end, ``M u̇ + A u = c (+ f(t))``, with nothing stored but coefficients. ``A`` is the spatial
            # residual linearised once, Dirichlet eliminated symmetrically; ``M`` its diagonal when the mass is
            # diagonal (GLL quadrature), else unstored too. An explicit scheme (``jno.solve.erk``) then costs one
            # apply per stage; an implicit one solves its step by Krylov iterations on ``M + θ dt A``.
            mf_mass_res = _make_residual(mass_terms)
            A, c = _matrix_free_system(lambda u: spatial_res(u, 0.0), spatial_jac, zeros, dirichlet_pairs)
            M = _matrix_free_mass(lambda u: mf_mass_res(u, 0.0), _mass_jac, zeros, d_dofs)
            mf_meta = {} if d_dofs is None else {"held_rows": (d_dofs, d_vals)}  # see `_ERKScheme.stepper`
            if temporal_tags:
                c0 = -jnp.asarray(spatial_res(zeros, 0.0)).reshape(-1)
                free_mask = jnp.ones((total,), dtype=zeros.dtype)
                if d_dofs is not None:
                    free_mask = free_mask.at[d_dofs].set(0.0)

                def forcing_vector_fn(t, args=None, _c0=c0, _mask=free_mask):
                    return _mask * (-spatial_res(zeros, t) - _c0)

                return (
                    SemidiscreteTimeBlock(
                        M=M, A=A, affine_bias=c, forcing_vector_fn=forcing_vector_fn, metadata=mf_meta, **common
                    ),
                    "transient",
                    offs,
                )
            return SemidiscreteTimeBlock(M=M, A=A, affine_bias=c, metadata=mf_meta, **common), "transient", offs
        # ``jno.fem(matrix_free=True)`` on a nonlinear form with a constant mass and constant boundary values: the
        # mass is its diagonal (GLL) or unstored, the tangent is never assembled -- each implicit step is
        # Newton-Krylov on JVPs of the step residual, preconditioned by the step tangent's diagonal
        # (``metadata["jacobian_diag"]``, see `SemidiscreteTimeBlock._step`); an explicit scheme applies the residual.
        _mf_nonlinear = (
            _MATRIX_FREE[0]
            and nonlinear
            and not _nonlinear_mass
            and not _parametric_mass
            and not _coord_specs
            and tv_dofs is None
            and not _dir_args_dependent
        )
        if M is None and not _mf_nonlinear:
            M = _mass_jac(zeros)
        if _mf_nonlinear:
            mf_mass_res = _make_residual(mass_terms)
            M_mf = _matrix_free_mass(lambda u: mf_mass_res(u, 0.0), _mass_jac, zeros, d_dofs)

            def res_mf(u, t, args=None, _d=d_dofs, _g=d_vals):
                R = spatial_res(jnp.asarray(u), t, args)
                return R if _d is None else R.at[_d].set(jnp.asarray(u)[_d] - _g)

            def jac_diag_mf(u, t, args=None, _d=d_dofs):
                # the diagonal of the row-replaced tangent: unit on the held rows
                dg = spatial_jac(jnp.asarray(u), t, args, diag=True)
                return dg if _d is None else dg.at[_d].set(1.0)

            if not (runtime_parameter_tags or neural_param_names):  # a parametric term needs its args to be read
                _prime_diag_verdicts(spatial_jac, zeros)
            mf_meta = {"jacobian_diag": jac_diag_mf, **({} if d_dofs is None else {"held_rows": (d_dofs, d_vals)})}
            if derived_specs:
                mf_meta["derived_specs"] = derived_specs
            return (
                SemidiscreteTimeBlock(
                    mass=lambda t, args=None, _M=M_mf: _M,
                    residual=res_mf,
                    jacobian=None,
                    runtime_parameter_exprs=dict(_param_and_neural_exprs),
                    metadata=mf_meta,
                    **common,
                ),
                "transient",
                offs,
            )
        if nonlinear:
            # (A net- or parameter-valued initial condition threads here too: every march re-forms the
            # start from ``state0_fn(args)``, linear or Newton step alike.)
            if _dir_args_dependent and _nonlinear_mass:
                raise NotImplementedError(
                    "jno.fem: a net-valued Dirichlet with a state-dependent (nonlinear) mass c(u)·u_t on a "
                    "transient form is not supported (the mass residual holds a static Dirichlet dof set). "
                    "Use a linear/parametric mass."
                )
            if _dir_args_dependent and tv_dofs is not None:
                raise NotImplementedError(
                    "jno.fem: a net- or parameter-valued Dirichlet combined with a time-varying g(x, t) "
                    "Dirichlet on a transient form is not supported yet (the first re-forms its held values "
                    "from the runtime args, the second from the step time, and the two row sets are not "
                    "merged). Use one or the other."
                )

            if _dir_args_dependent:
                # net- or parameter-valued Dirichlet: the held value is re-formed from the args each
                # Newton residual (mirrors the nonlinear STEADY path ``res_p``); the dof set is static, only
                # the held values ride the args, and ``∂/∂args`` flows through the step's custom_root.
                _tnpd = jnp.asarray(
                    [p[0] for p in _dirichlet_pairs_at(_dir_static_args())],
                    dtype=jnp.int32,
                )

                def _tnp_hold(args):
                    return jnp.stack([jnp.asarray(p[1]).reshape(()) for p in _dirichlet_pairs_at(args)])

                def res_bc(u, t, args=None, _d=_tnpd):
                    R = spatial_res(jnp.asarray(u), t, args)
                    return R.at[_d].set(jnp.asarray(u)[_d] - _tnp_hold(args))

                def jac_bc(u, t, args=None, _d=_tnpd):
                    return bcoo_set_dirichlet_rows(spatial_jac(jnp.asarray(u), t, args), _d)

                _mdofs = _tnpd
            elif tv_dofs is not None:
                # Time-varying Dirichlet g(x, t): the same row replacement as a constant g (below), with the
                # held value re-evaluated at the time the RESIDUAL is called at. Every scheme calls it at the
                # time its step or stage lands on -- t_{n+1} for θ (whose zero-mass rows take θ = 1, see
                # `_theta_row_weights`) and BDF2, each stage time t_n + c_i·dt for SDIRK, and
                # t_n + α_i·h for a Rosenbrock stage, whose ∂R/∂t term then carries -ġ -- so the row reads
                # u[d] = g(x_d, t) at the right time without the scheme knowing the condition exists. It is
                # the linear block's per-step Dirichlet lift (`forcing_vector_fn` writes g(x_d, t) onto the
                # same rows) and the load-path march's displacement control, applied on the residual path.
                def res_bc(u, t, args=None, _d=d_dofs, _g=d_vals, _t=tv_dofs):
                    u = jnp.asarray(u)
                    R = spatial_res(u, t, args)
                    if _d is not None:
                        R = R.at[_d].set(u[_d] - _g)
                    return R.at[_t].set(u[_t] - _tv_hold(t, args).astype(R.dtype))

                def jac_bc(u, t, args=None, _d=row_dofs):
                    # identity rows, columns kept: the exact Jacobian of the row-replaced residual
                    return bcoo_set_dirichlet_rows(spatial_jac(jnp.asarray(u), t, args), _d)

                _mdofs = d_dofs  # the time-varying rows are zeroed below, their columns kept
            else:
                # Row-replacement Dirichlet (constant g), threaded through the runtime time t AND the
                # runtime args so a time-dependent / parametric spatial coefficient is re-evaluated each step.
                def res_bc(u, t, args=None, _d=d_dofs, _g=d_vals):
                    R = spatial_res(jnp.asarray(u), t, args)
                    return R if _d is None else R.at[_d].set(jnp.asarray(u)[_d] - _g)

                def jac_bc(u, t, args=None, _d=d_dofs):
                    J = spatial_jac(jnp.asarray(u), t, args)
                    return J if _d is None else bcoo_set_dirichlet_rows(J, _d)

                _mdofs = d_dofs

            M_bc = M if _mdofs is None else bcoo_zero_rows_cols(M, _mdofs)
            if tv_dofs is not None:
                M_bc = bcoo_zero_rows(M_bc, tv_dofs)  # rows only -- see `_zero_mass_rows`
            _blk = (
                SemidiscreteTimeBlock(
                    # A state-dependent mass carries no fixed matrix; the mass action is in mass_residual.
                    mass=None
                    if _nonlinear_mass
                    else (_mass_cb if (_parametric_mass or _coord_specs) else (lambda t, args=None, _M=M_bc: _M)),
                    mass_residual=mass_res_bc,
                    mass_residual_jac=mass_jac_bc,
                    residual=res_bc,
                    jacobian=jac_bc,
                    runtime_parameter_exprs=dict(_param_and_neural_exprs),
                    metadata={
                        **({"prev_state_slices": prev_state_slices} if _nonlinear_mass else {}),
                        **({"derived_specs": derived_specs} if derived_specs else {}),
                        # The tangent's sparsity pattern can change during the march (a reconnection, a contact
                        # re-pairing): no host-side merge plan may be built on it (`_plan_step_tangent_merge`).
                        "pattern_moves": bool(dynamic_topology or _gap_tables),
                    },
                    **common,
                ),
                "transient",
                offs,
            )
            if _gap_tables:
                # the host-side search, for `fem.solve(contact=...)` on a time march: it re-pairs per step
                # (`run_transient_contact_march`); the whole state is the displacement here
                _blk[0].repair_contact = _repair_contact
                _blk[0].contact_pairs = dict(_contact_pairs)
                _blk[0].contact_consistent = frozenset(_gap_cons)
                _blk[0].contact_state_slice = (0, int(_blk[0].state0.shape[0]) if _blk[0].state0 is not None else None)
            return _blk

        # ---- linear parametric transient: the operator A(t, args) is re-evaluated each step.
        # Row-replacement Dirichlet (rows -> identity, columns kept) needs no args-dependent lift for a
        # CONSTANT g -- the held value sits in the affine bias. A net-valued Dirichlet u(∂Ω)-net(x) has an
        # args-dependent held value (differentiable in the weights): its whole held vector rides the
        # forcing each step instead (mirrors the g(x,t) path), so the constant bias drops to zero. ----
        # ``_coord_specs`` belongs here for the same reason it does in the steady gate below: a trainable
        # mesh coordinate makes the operator (and the mass) a function of ``args``. Without it a transient
        # falls to the static branch, where A and M are built once with ``args=None`` and
        # ``_apply_coord_params`` short-circuits -- so ``block.step(..., args={coord: X})`` silently ignores
        # X and ``du/dX`` is exactly ZERO. That is a wrong gradient with no symptom, not a missing feature.
        if runtime_parameter_tags or neural_param_names or _dir_args_dependent or _ic_static_args or _coord_specs:
            if _dir_args_dependent:
                if tv_dofs is not None:
                    raise NotImplementedError(
                        "jno.fem: a net-valued Dirichlet combined with a time-varying g(x, t) Dirichlet on a "
                        "transient form is not supported yet (the net value rides the forcing; the g(x, t) lift "
                        "needs the temporal evaluator on those same rows). Use one or the other."
                    )
                # const + net Dirichlet dofs (static boundary-node layout); held values re-formed from args.
                _dd = jnp.asarray(
                    [p[0] for p in _dirichlet_pairs_at(_dir_static_args())],
                    dtype=jnp.int32,
                )

                def _dhold(args):  # held value on every Dirichlet dof (net entries live in the weights)
                    return jnp.stack([jnp.asarray(p[1]).reshape(()) for p in _dirichlet_pairs_at(args)])

                M_bc = M if _dd is None else bcoo_zero_rows_cols(M, _dd)
            else:
                # Constant AND time-varying rows. The time-varying ones used to be left out here -- `d_dofs`
                # holds only the constant pairs -- so a runtime-parametric coupled transient marched its
                # driven boundary as a free one: a plausible trajectory with the condition simply gone.
                _dd = row_dofs
                M_bc = _zero_mass_rows(M)  # time-varying rows keep their columns, as on every other path
            free_mask = jnp.ones((total,), dtype=zeros.dtype)
            if _dd is not None:
                free_mask = free_mask.at[_dd].set(0.0)

            def operator_fn(t, args=None, _d=_dd):
                A = spatial_jac(zeros, t, args)
                return A if _d is None else bcoo_set_dirichlet_rows(A, _d)

            if _dir_args_dependent:
                c_bias = zeros  # every held value (const + net + parameter) rides the forcing

                def forcing_vector_fn(t, args=None, _mask=free_mask, _d=_dd):
                    f = _mask * (-spatial_res(zeros, t, args))
                    return f.at[_d].set(_dhold(args))
            else:
                c_bias = zeros if d_dofs is None else zeros.at[d_dofs].set(d_vals)

                def forcing_vector_fn(t, args=None, _mask=free_mask, _t=tv_dofs):
                    f = _mask * (-spatial_res(zeros, t, args))
                    # the time-varying held value, written onto its identity rows (the per-step Dirichlet lift)
                    return f if _t is None else f.at[_t].set(_tv_hold(t, args).astype(f.dtype))

            return (
                SemidiscreteTimeBlock(
                    M=M_bc,
                    # Parametric mass for an unknown density net(x)*u_t -- and for a trainable mesh
                    # coordinate, because the mass is ∫φᵢφⱼ dx ∝ |K|: hold it static while the mesh moves
                    # and the u̇ term keeps the volumes of the mesh you started from.
                    mass_fn=_mass_cb if (_parametric_mass or _coord_specs) else None,
                    operator_fn=operator_fn,
                    affine_bias=c_bias,
                    forcing_vector_fn=forcing_vector_fn,
                    runtime_parameter_exprs=dict(_param_and_neural_exprs),
                    # The operator is re-assembled at each (t, args) -- a general (non-affine) operator,
                    # so it covers a parameter inside a nonlinear coefficient (e.g. exp(logk)) too.
                    metadata={
                        "runtime_parameter_names": list(runtime_parameter_tags)
                        + list(neural_param_names)
                        + list(_dir_net_models)
                        + list(_ic_static_args),
                        "nonaffine_operator": True,
                        "operator_reads_time": _operator_reads_time,
                        # the forcing reads time through a source term or a time-varying essential value
                        "forcing_reads_time": _form_reads_time or tv_dofs is not None,
                    },
                    **common,
                ),
                "transient",
                offs,
            )

        # ---- time-varying Dirichlet g(x, t) (linear, non-parametric): row-replacement Dirichlet whose
        # held value is supplied by the forcing each step. Constant conditions go to the affine bias;
        # the constrained dofs carry no time derivative (their mass row is zeroed) and the held value
        # u[d] = g(x_d, t) is written into forcing_vector_fn(t) (the per-step Dirichlet lift). ----
        _const_pairs, _tv_entries = _build_dirichlet_tv_entries()
        if _tv_entries:
            from ..._fem import _eval_value_node_at_time

            _cd = jnp.asarray([p[0] for p in _const_pairs], dtype=jnp.int32) if _const_pairs else jnp.zeros((0,), jnp.int32)
            _cv = jnp.asarray([p[1] for p in _const_pairs], dtype=zeros.dtype) if _const_pairs else zeros[:0]
            _tvd = jnp.concatenate([e[0] for e in _tv_entries])
            _all_d = jnp.concatenate([_cd, _tvd])
            # Compress AFTER the Dirichlet edit: bcoo_set_unit_diag appends its own (d, d, 1)
            # triplets, which must merge with whatever the assembly already put on that diagonal.
            A_tv = compress_eager(bcoo_set_dirichlet_rows(spatial_jac(zeros, 0.0), _all_d))
            M_tv = compress_eager(bcoo_zero_rows(M, _all_d))
            c_tv = zeros.at[_cd].set(_cv)
            free_tv = jnp.ones((total,), dtype=zeros.dtype).at[_all_d].set(0.0)

            def forcing_vector_fn(t, args=None, _mask=free_tv, _tv=_tv_entries):
                f = _mask * (-spatial_res(zeros, t))  # source load on the free rows
                for dofs, vnode, coords in _tv:
                    # `args` reaches a trainable parameter in the value (`u(wall) - a*sin(t)`); the operator
                    # does not depend on it, so it stays assembled once.
                    f = f.at[dofs].set(jnp.asarray(_eval_value_node_at_time(vnode, coords, t, params=args)).reshape(-1))
                return f

            return (
                SemidiscreteTimeBlock(
                    M=M_tv,
                    A=A_tv,
                    affine_bias=c_tv,
                    forcing_vector_fn=forcing_vector_fn,
                    runtime_parameter_exprs=dict(_tv_param_exprs),
                    **common,
                ),
                "transient",
                offs,
            )

        # linear transient.  The operator A is assembled at t=0 (autonomous operator); a
        # time-dependent SOURCE is carried by forcing_vector_fn(t).  The constant Dirichlet lift +
        # the t=0 load go into the affine bias via symmetric elimination; forcing_vector_fn supplies
        # only the time-varying increment on the free rows (Dirichlet rows handled by the bias).
        A = spatial_jac(zeros, 0.0)
        c0 = -spatial_res(zeros, 0.0)
        M, A, c = _apply_dirichlet_transient(M, A, c0, dirichlet_pairs)
        # Both operators are applied on EVERY timestep, so the ~19x triplet redundancy is paid once
        # per step for the whole march. Compressing here is the single highest-leverage site.
        M, A = compress_eager(M), compress_eager(A)
        if temporal_tags:
            _fm = np.ones((total,), dtype=np.asarray(zeros).dtype)
            if d_dofs is not None:
                _fm[np.asarray(d_dofs, dtype=np.intp)] = 0.0
            free_mask = jnp.asarray(_fm)

            def forcing_vector_fn(t, args=None, _c0=c0, _mask=free_mask):
                return _mask * (-spatial_res(zeros, t) - _c0)

            return (
                SemidiscreteTimeBlock(M=M, A=A, affine_bias=c, forcing_vector_fn=forcing_vector_fn, **common),
                "transient",
                offs,
            )
        return SemidiscreteTimeBlock(M=M, A=A, affine_bias=c, **common), "transient", offs

    # === steady ===
    dirichlet_pairs = _build_dirichlet_pairs()
    if dirichlet_pairs_only:  # the caller wants the essential conditions stashed on the domain, no operator
        return None, "dirichlet_pairs", offs
    # τ-dependent essential values (`u(top) - delta*tau`): collected as (dofs, node, coords) rather than
    # constant pairs, because their held value changes every load step. The march threads them below.
    _tv_dirichlet = list(getattr(domain, "_fem_native_dirichlet_tv", []) or [])
    residual = _make_residual(volume_terms, boundary_terms)
    # (the free-residual factory behind `FEM.eval` and the facet-tables flag are published above, before
    # the transient branch, so that both routes carry them.) The functional factory behind a test-free
    # `fem.eval` / `expr.integrate(fem)` is STEADY-only, so it is published here and cleared above.
    domain._fem_native_term_functional = _make_functional
    jacobian = _make_jacobian(volume_terms, boundary_terms)
    # Cell-tagged element triplets of the steady tangent, at a state ``u`` (zeros by default); see
    # ``jacobian(elements=True)``. Snapshotted onto the FEM in `_finalize`, like the functional factory.
    domain._fem_native_element_triplets = lambda u=None, t=0.0, args=None: jacobian(
        zeros if u is None else jnp.asarray(u), t, args, elements=True
    )
    # The tangent's STRUCTURAL pattern: every (row, col) the assembly emits, exact zeros included. A concrete
    # operator drops the entries a coefficient cancels exactly; a preconditioner pattern built on this one
    # fits every operator of the problem.
    domain._fem_native_structure = lambda args=None: jacobian(zeros, 0.0, args).indices
    nonlinear = any(_is_obviously_nonlinear_in_unknown(domain, t) for t in all_terms)
    # Linear in the unknown, whatever routes it through Newton below (step history does; a box constraint or
    # a derived field makes the residual itself nonlinear, so those clear it). Newton on such a residual
    # converges in one EXACT step, so its driver skips the inexact-Newton forcing (`newton_direct`).
    linear_in_unknown = not nonlinear and not bounded and not derived_specs
    # A form that is LINEAR in the unknown but READS step history is still a march: every load step is a
    # different linear system whose coefficients the buffers set. The linear branch below builds a
    # ``FemLinearSystem`` from ``_assemble_at(args)``, which has no ``__history__`` to thread — so the
    # history read raised at BUILD time, from deep inside the integrand evaluator. Route it through the
    # residual operator instead: Newton on a linear residual converges in one step, so the answer is the
    # same linear solve and there is exactly one march path to maintain. The AT1 phase-field damage
    # equation with a lagged driving force is precisely this shape, so it is on the critical path.
    if history_specs or surface_history_specs:
        nonlinear = True
    # A BOX CONSTRAINT (`u.bounds(lo, hi)`) makes the problem a variational inequality even when the
    # operator is linear -- the obstacle problem is a linear operator whose answer is decided by the free
    # boundary. Its KKT conditions are the root of a min-map residual, so it needs the residual path, not
    # a matrix/rhs pair. Same reason as history above, different cause.
    if bounded:
        nonlinear = True
    # A `jno.derived` field's values are a function of the unknown, so the form is nonlinear -- belt and
    # braces with the structural marker in `_is_obviously_nonlinear_in_unknown`, because the linear branch
    # would assemble ONCE against the compile-time zero placeholder and return a wrong answer, not a slow one.
    if derived_specs:
        nonlinear = True
        _steady_step = [s["name"] for s in derived_specs.values() if s["every"] == "step"]
        if _steady_step:
            raise ValueError(
                f"jno.derived(..., every='step') on {_steady_step[0]}: there is no march to step. The per-step "
                "values are supplied by a driver -- a transient `.solve(dt=...)`, a `domain(tau=...)` load-step "
                "march, or a moving mesh -- and on a steady problem nothing would supply them. Use "
                "every='residual' (the default), which re-evaluates the rule at every residual evaluation."
            )
    s_d_dofs = jnp.asarray([p[0] for p in dirichlet_pairs], dtype=jnp.int32) if dirichlet_pairs else None
    s_d_vals = jnp.asarray([p[1] for p in dirichlet_pairs], dtype=zeros.dtype) if dirichlet_pairs else None

    # A τ/t-dependent essential value is held at a STEP's τ (the load-path march) or t (the transient
    # steppers, which returned above). A steady form that marches nothing has no τ to hold it at, so it is
    # refused here -- AHEAD of the runtime-parametric branch. Placed after it, the guard never saw a
    # parametric form: the linear one dropped the wall outright (u = 0 everywhere, where u = g x was
    # prescribed) and the nonlinear one held it at τ = 0, while the same forms without a parameter raised.
    # EXCEPT when the caller declared it consumes the tv stash itself (`tv_dirichlet_external=True`): the
    # second-order u_tt block calls this assembler for the spatial operator and the Dirichlet stashes,
    # then writes g(x_d, t) and the compatible ġ(x_d, t) onto its augmented [u, v] system per step.
    if _tv_dirichlet and not tv_dirichlet_external and not (history_specs or surface_history_specs):
        raise NotImplementedError(
            "jno.fem: a time/τ-dependent essential value (e.g. `u(top) - delta*tau`) is held at each step's "
            "τ or t, and this form has no steps: it reads no step history (`.i(k)`), so `fem.solve()` does "
            "not march its `domain(tau=...)` grid, and it has no `u.t`. Add the history read that makes it "
            "a load-path march, use a constant essential value, or drive the load through a Neumann/body "
            "term written as a function of τ."
        )

    # ---- runtime-parametric (inverse): the operator/residual is re-evaluated at the runtime args
    # each call, kept differentiable in args -- the parameter flows as a JAX array through the kernel
    # coefficient into the per-cell assembly (no float() cast). The same re-assembly handles affine,
    # non-affine and (scalar) parameters uniformly. ----
    if (
        runtime_parameter_tags
        or neural_param_names
        or _dir_args_dependent
        or history_specs
        or surface_history_specs
        or _coord_specs
        or _pt_param_exprs  # a point load's coefficient or position is a parameter
    ):
        from ...trace import FemLinearSystem

        if nonlinear:
            # ``t`` carries the pseudo-time (load) coordinate τ for the history march — the load written
            # as a function of τ in the weak form varies through it. Defaults to 0.0, so the ordinary
            # (non-marching) parametric/inverse call sites are unchanged.
            if _dir_args_dependent or _tv_dirichlet:
                # Held values that are not constants. Two kinds, and one form can carry both -- a trainable
                # grip on one face beside a ramped one on another -- so they are written TOGETHER. (An
                # `if/elif` between them dropped the τ rows whenever a parameter-valued row was present:
                # the ramped face was left free, measured at 0.25 where 0.5 -> 1.0 -> 1.5 was prescribed.)
                #
                # * net- or parameter-valued (`u(top) - g`, `u(top) - net(x)`): the held value is a
                #   differentiable function of the args, re-evaluated from them each residual call (mirrors
                #   the linear parametric path's ``_dirichlet_pairs_at``, which also returns the constant
                #   pairs);
                # * τ-DEPENDENT (`u(top)[1] - delta*tau`, i.e. DISPLACEMENT CONTROL, which is how a softening
                #   test is driven at all -- under load control the specimen snaps at the peak and there is
                #   no branch to follow): re-evaluated at this step's τ.
                #
                # Either way the dof set is static; only the held VALUES ride the args / τ.
                if _dir_args_dependent:
                    _bd = jnp.asarray([p[0] for p in _dirichlet_pairs_at(_dir_static_args())], dtype=jnp.int32)

                    def _base_hold(args):  # const + net + parameter entries; the latter two live in args
                        return jnp.stack([jnp.asarray(p[1]).reshape(()) for p in _dirichlet_pairs_at(args)])

                else:
                    _bd = s_d_dofs

                    def _base_hold(args, _g=s_d_vals):
                        return _g

                _tvd = None
                if _tv_dirichlet:
                    from ..._fem import _eval_value_node_at_time

                    _tvd = jnp.concatenate([d for d, _n, _c in _tv_dirichlet])

                    def _tv_hold(t, args=None):
                        # `args` substitutes a trainable amplitude in the value (`u(top)[1] - g*tau`), so the
                        # held value -- and the march built on it -- stays differentiable in it (#103).
                        return jnp.concatenate(
                            [
                                jnp.reshape(jnp.asarray(_eval_value_node_at_time(n, c, t, params=args)), (-1,))
                                for _d, n, c in _tv_dirichlet
                            ]
                        )

                _all_d = jnp.concatenate([d for d in (_bd, _tvd) if d is not None])

                def _hold_project(u, args, t, _b=_bd, _t=_tvd):
                    u = jnp.asarray(u)
                    if _b is not None:
                        u = u.at[_b].set(jnp.asarray(_base_hold(args)).astype(u.dtype))
                    if _t is not None:
                        u = u.at[_t].set(_tv_hold(t, args).astype(u.dtype))
                    return u

                def res_p(u, args=None, t=0.0, _b=_bd, _t=_tvd):
                    u = jnp.asarray(u)
                    R = residual(_hold_project(u, args, t), t, args)
                    if _b is not None:
                        R = R.at[_b].set(u[_b] - _base_hold(args))
                    if _t is not None:
                        R = R.at[_t].set(u[_t] - _tv_hold(t, args))
                    return R

                def jac_p(u, args=None, t=0.0, _d=_all_d):
                    return bcoo_eliminate_dirichlet(jacobian(_hold_project(u, args, t), t, args), _d)

                def jac_diag_p(u, args=None, t=0.0, _d=_all_d):
                    return jacobian(_hold_project(u, args, t), t, args, diag=True).at[_d].set(1.0)

                _constrained, _proj_p, _held = _all_d, _hold_project, True
            else:

                def _s_project(u, _d=s_d_dofs, _g=s_d_vals):
                    u = jnp.asarray(u)
                    return u if _d is None else u.at[_d].set(_g.astype(u.dtype))

                def res_p(u, args=None, t=0.0, _d=s_d_dofs, _g=s_d_vals):
                    u = jnp.asarray(u)
                    R = residual(_s_project(u), t, args)
                    return R if _d is None else R.at[_d].set(u[_d] - _g)

                def jac_p(u, args=None, t=0.0, _d=s_d_dofs):
                    J = jacobian(_s_project(u), t, args)
                    return J if _d is None else bcoo_eliminate_dirichlet(J, _d)

                def jac_diag_p(u, args=None, t=0.0, _d=s_d_dofs):
                    dg = jacobian(_s_project(u), t, args, diag=True)
                    return dg if _d is None else dg.at[_d].set(1.0)

                _constrained, _proj_p, _held = s_d_dofs, (lambda u, args=None, t=0.0: _s_project(u)), False

            _op = FemResidualOperator(res_p, jac_p, total, runtime_parameter_exprs=dict(_param_and_neural_exprs))
            _op.jacobian_diag = jac_diag_p
            from .fem_utils import _MATRIX_FREE

            _op.matrix_free = bool(_MATRIX_FREE[0])  # the default Newton: JVPs + this diagonal, no tangent assembled
            # only where a prescribed value can be non-zero: a held (args- or time-dependent) value, or a
            # static one that is not all zeros. A homogeneous problem starts consistent and skips the step.
            if _constrained is not None and (
                _held or bool(np.any(np.asarray(s_d_vals) != 0))
            ):  # on the host: no device copy
                _op.lift_start = lambda u0, args=None: dirichlet_lift_start(
                    lambda uu: residual(uu, 0.0, args),
                    lambda uu: jacobian(uu, 0.0, args),
                    lambda uu: _proj_p(uu, args, 0.0),
                    _constrained,
                    diagonal_free=(lambda uu: jacobian(uu, 0.0, args, diag=True)) if _op.matrix_free else None,
                )(u0)
            _op.linear_in_unknown = linear_in_unknown
            # Which DOFs carry an ESSENTIAL condition rather than an equation. A solver that extrapolates
            # (``staggered(over_relax>1)``) must leave these alone: the sub-solve already puts them exactly
            # on the prescribed value, and stepping past it makes the constraint oscillate as (1-omega)^k
            # while every other field is solved against the wrong boundary value.
            _op.dirichlet_dofs = _constrained
            _op.history_specs = history_specs  # VOLUME step-history buffer layout for the load-step driver
            _op.surface_history_specs = surface_history_specs  # SURFACE (per-face) step-history layout
            _op.history_roles = history_roles  # {key: "primary" | "internal"} — how each state advances
            _op.state_readout = state_readout  # (u, t, args) -> {key: next per-QP VOLUME state}; march driver
            _op.surface_state_readout = surface_state_readout  # (u, t, args) -> {key: next per-FACE state}
            _op.path_specs = path_specs  # {fid: {frames (n_steps, n_nodes), ...}} — per-step load-path fields
            _op.derived_specs = derived_specs  # {fid: {fn, in_slices, every, ...}} — jno.derived rules
            _op.repair_contact = _repair_contact  # host-side contact search; see `fem.solve(contact=...)`
            _op.repair_contact_jax = _repair_contact_jax
            _op.contact_pairs = dict(_contact_pairs)
            _op.contact_consistent = frozenset(_gap_cons)  # pairs whose re-paired gap follows sliding
            return (_op, "nonlinear", offs)

        def _assemble_at(args):
            A = jacobian(zeros, 0.0, args)
            b = -residual(zeros, 0.0, args)
            # a net- or parameter-valued Dirichlet re-forms the lift from args each call; else static.
            pairs = _dirichlet_pairs_at(args) if (_dir_net_models or _dir_param_rows) else dirichlet_pairs
            if pairs:
                A, b = _apply_dirichlet_symmetric(A, b, pairs)
            return A, b

        # Static placeholder for .A/.b: scalar params at 0, networks (coefficient + Dirichlet) at stored
        # weights, Dirichlet-value parameters at their STORED value (like the nets: `fem.b` then reflects
        # the initialized boundary value rather than an arbitrary zero condition).
        # Point loads are left out of it (`_NO_POINTS`): their positions may be parameters, and at an
        # arbitrary placeholder value they need not even lie in the mesh -- a solve always passes them.
        a0, b0 = _assemble_at(
            {_NO_POINTS: True}
            # a nodal field parameter at zero in its own shape (one row per vertex), every other one a scalar zero
            | {n: _field_param_zero(n) for n in runtime_parameter_tags}
            | {n: _neural_models[n].module for n in neural_param_names}
            | {n: m.module for n, m in _dir_net_models.items()}
            | {n: jnp.asarray(nd.model.module.value) for n, nd in _dir_param_exprs.items()}
        )
        op = FemLinearSystem(
            a0,
            b0,
            operator_fn=lambda args=None: _assemble_at(args)[0],
            rhs_fn=lambda args=None: _assemble_at(args)[1],
            runtime_parameter_exprs=dict(_param_and_neural_exprs),
            # The native parametric path re-assembles the operator at each args (it builds no affine
            # parameter basis), so every runtime parameter -- affine or not -- takes the re-assembly route.
            metadata={"nonaffine_operator": True},
        )
        op._point_space = _point_space  # what `u(px, py, pz)` on the solve node reads with
        return op, "linear", offs

    # nonlinear (non-parametric)
    if nonlinear:
        # Wrapped PER CALL rather than once, so `args` reaches the free residual: `fem.solve(contact=...)`
        # hands the re-paired tables down that way, and a wrapper built once would drop them silently and
        # keep solving against the frozen pairing. (`_apply_dirichlet_projected` takes a one-argument
        # residual by design -- forwarding a second positional would bind it to `t`.)
        def _res_np(u, args=None):
            return _apply_dirichlet_projected(lambda uu: residual(uu, 0.0, args), dirichlet_pairs)(jnp.asarray(u))

        def _jac_np(u, args=None):
            # Carry the pattern across the wrapper. `_dirichlet_jac_rows` plans its compression from
            # `_jno_static_idx`, and a bare lambda has no such attribute -- so without this the
            # Dirichlet duplicates were left uncompressed on every non-parametric solve, silently.
            _f = lambda uu: jacobian(uu, 0.0, args)  # noqa: E731
            _idx_for = getattr(jacobian, "_jno_static_idx_for", None)
            if _idx_for is not None:
                _f._jno_static_idx = _idx_for(args)
            return _dirichlet_jac_rows(_f, dirichlet_pairs)(jnp.asarray(u))

        def _jac_diag_np(u, args=None):
            # the diagonal of `_jac_np`'s matrix: at the projected state, unit on the eliminated rows
            u = jnp.asarray(u)
            if not dirichlet_pairs:
                return jacobian(u, 0.0, args, diag=True)
            _d, _v, _proj = dirichlet_projection(dirichlet_pairs)
            return jacobian(_proj(u), 0.0, args, diag=True).at[_d].set(1.0)

        _op_np = FemResidualOperator(_res_np, _jac_np, total)
        _op_np.jacobian_diag = _jac_diag_np
        from .fem_utils import _MATRIX_FREE

        _op_np.matrix_free = bool(_MATRIX_FREE[0])  # the default Newton: JVPs + this diagonal, no tangent assembled
        if _op_np.matrix_free:
            _prime_diag_verdicts(jacobian, zeros)
            # the spectral-element preconditioners' data of the tangent ``M J(P u) M + (I - M)`` (sem_precond.py)
            _sm = jnp.ones((total,), zeros.dtype)
            _spin = jnp.zeros((total,), zeros.dtype)
            _sproj = lambda u: u  # noqa: E731
            if dirichlet_pairs:
                _sd, _sv, _sproj = dirichlet_projection(dirichlet_pairs)
                _sm, _spin = _sm.at[_sd].set(0.0), _spin.at[_sd].set(1.0)

            def _jac_sem_np(u, args=None, _m=_sm, _p=_spin, _pr=_sproj):
                from .sem_precond import sem_data

                return sem_data(jacobian, _pr(jnp.asarray(u)), _m, _p, 0.0, args)

            def _jac_sem_ref(_m=_sm, _p=_spin):
                from .sem_precond import sem_data

                with jax.ensure_compile_time_eval():
                    return sem_data(jacobian, zeros, _m, _p)

            _op_np.jacobian_sem, _op_np.jacobian_sem_ref = _jac_sem_np, _jac_sem_ref
            _op_np.sem_statics = jacobian.sem_statics
        if dirichlet_pairs and any(float(v) != 0.0 for _dof, v in dirichlet_pairs):
            _ld, _lv, _lproj = dirichlet_projection(dirichlet_pairs)
            _op_np.lift_start = lambda u0, args=None: dirichlet_lift_start(
                lambda uu: residual(uu, 0.0, args),
                lambda uu: jacobian(uu, 0.0, args),
                _lproj,
                _ld,
                diagonal_free=(lambda uu: jacobian(uu, 0.0, args, diag=True)) if _op_np.matrix_free else None,
            )(u0)
        _op_np.linear_in_unknown = linear_in_unknown
        # The essential-condition DOFs, as the parametric operator above declares them: an extrapolating
        # driver (``staggered(over_relax != 1)``) must leave them alone. Missing here, every NON-parametric
        # problem over-relaxed its prescribed values -- measured g = 2 held at 3.0 after one sweep with
        # omega = 1.5, the rest of the field solved against that wrong boundary value until it decayed.
        _op_np.dirichlet_dofs = s_d_dofs
        _op_np.derived_specs = derived_specs  # {fid: {fn, in_slices, every, ...}} — jno.derived rules
        _op_np.repair_contact = _repair_contact  # host-side contact search; see `fem.solve(contact=...)`
        _op_np.repair_contact_jax = _repair_contact_jax
        _op_np.contact_pairs = dict(_contact_pairs)
        _op_np.contact_consistent = frozenset(_gap_cons)
        return (_op_np, "nonlinear", offs)

    # linear (non-parametric)
    from .fem_utils import _MATRIX_FREE

    if _MATRIX_FREE[0]:
        return _matrix_free_system(residual, jacobian, zeros, dirichlet_pairs), "linear", offs
    A = jacobian(zeros)
    b = -residual(zeros)
    if dirichlet_pairs:
        A, b = _apply_dirichlet_symmetric(A, jnp.asarray(b).reshape(-1), dirichlet_pairs)
    # Collapse duplicate triplets ONCE, after Dirichlet (which appends its own). The assembly emits
    # one block per term and never pre-sums, and each interior DOF pair gets a contribution per
    # incident element -- ~19x redundancy on a 3-D P1 mesh, paid again on every matvec.
    A = compress_eager(A)
    return (A, b), "linear", offs
