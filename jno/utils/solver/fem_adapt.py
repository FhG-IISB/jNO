"""Adaptive FEM (AFEM): metric-driven local remeshing for ``jno.fem``.

The classical adaptive loop is ``solve -> estimate -> mark -> refine`` repeated
until an error target or DOF budget is met.  jNO's FEM assembler ingests the mesh
as a *static* numpy array (see :func:`jno.utils.solver.fem_native.build_native_fem_context`),
so mesh adaptation cannot live inside the differentiable trace.  Instead this module
implements the loop as an *outer* Python driver that rebuilds the ``domain`` between
solves; every fixed-mesh solve remains fully differentiable, and the final adapted
mesh feeds the ordinary (differentiable) ``jno.fem`` path unchanged.

The refinement step is delegated to **Mmg** (via the ``mmgpy`` binding) -- a
metric-based *local* remesher that inserts/deletes/swaps only where the requested
size field demands, rather than re-triangulating from scratch.

Reference: Dörfler, "A convergent adaptive algorithm for Poisson's equation",
SIAM J. Numer. Anal. 33 (1996), 1106-1124 (bulk marking).  Zienkiewicz & Zhu,
"A simple error estimator and adaptive procedure for practical engineering
analysis", Int. J. Numer. Methods Eng. 24 (1987), 337-357 (recovery estimator).

Public surface: ``FEM.solve(adapt=AdaptSpec(...))`` drives the loop; ``domain.refine``
applies a hand-built size field.  The building blocks (``remesh_with_mmg``,
``transfer_solution`` (mesh-to-mesh nodal-field interpolation — the keystone for carrying state
across a remesh in a transient / moving-mesh loop), ``zz_error_indicators``, ``dorfler_mark``,
``size_field_from_marks``) are reusable on their own.
"""

from __future__ import annotations

import copy
import gc
import itertools
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...trace import Constraint
from ..sets import unique_values
from .small_linalg import small_det, small_inv, small_matmul


def _boundary_edges_from_triangles(tris: np.ndarray) -> np.ndarray:
    """Return the ``(n_boundary, 2)`` boundary edges of a triangle mesh.

    A facet is on the boundary iff it belongs to exactly one triangle.  This is
    purely topological (no coordinates), so it is robust for any simplicial mesh
    regardless of how its boundary was originally tagged.
    """
    tris = np.asarray(tris, dtype=np.int64)
    # the three edges of every triangle, each sorted so (a,b)==(b,a)
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    e_sorted = np.sort(e, axis=1)
    uniq, counts = np.unique(e_sorted, axis=0, return_counts=True)
    return uniq[counts == 1].astype(np.int32)


def _boundary_faces_from_tets(tets: np.ndarray) -> np.ndarray:
    """Return the ``(n_boundary, 3)`` triangular boundary faces of a tetrahedral mesh.

    The 3D analogue of :func:`_boundary_edges_from_triangles`: a triangular facet is on the
    boundary iff it belongs to exactly one tetrahedron.  Purely topological, so robust for
    any tet mesh regardless of how its surface was tagged.
    """
    tets = np.asarray(tets, dtype=np.int64)
    faces = np.concatenate([tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]], axis=0)
    f_sorted = np.sort(faces, axis=1)
    uniq, counts = np.unique(f_sorted, axis=0, return_counts=True)
    return uniq[counts == 1].astype(np.int32)


def _corner_vertices(points: np.ndarray, bedges: np.ndarray, angle_tol: float = 0.35) -> np.ndarray:
    """Boundary vertices where the boundary turns by more than ``angle_tol`` (radians).

    These are the geometric corners of a polygonal domain (including the reentrant
    corner of an L-shape).  They are pinned as *required* during remeshing so Mmg
    never smooths or collapses them -- if the reentrant corner drifted, the solution
    singularity would move and every convergence measurement would be against the
    wrong problem.
    """
    points = np.asarray(points)[:, :2]
    bedges = np.asarray(bedges, dtype=np.int64)
    # boundary-vertex adjacency along the boundary polygon
    neigh: dict[int, list[int]] = {}
    for a, b in bedges:
        neigh.setdefault(int(a), []).append(int(b))
        neigh.setdefault(int(b), []).append(int(a))

    corners: list[int] = []
    for v, nbrs in neigh.items():
        nbrs = list(dict.fromkeys(nbrs))  # dedupe
        if len(nbrs) != 2:
            corners.append(v)  # endpoint / non-manifold -> always a corner
            continue
        t1 = points[nbrs[0]] - points[v]
        t2 = points[nbrs[1]] - points[v]
        n1 = np.linalg.norm(t1)
        n2 = np.linalg.norm(t2)
        if n1 == 0.0 or n2 == 0.0:
            corners.append(v)
            continue
        cos = float(np.clip(np.dot(t1, t2) / (n1 * n2), -1.0, 1.0))
        # straight-through => the two tangents are anti-parallel (angle ~ pi).
        if abs(np.pi - np.arccos(cos)) > angle_tol:
            corners.append(v)
    return np.asarray(sorted(corners), dtype=np.int32)


# Empirical Mmg vertices produced per unit metric-complexity (calibrated on layer problems);
# used by hessian_metric so its `target_complexity` tracks the actual vertex count per dimension.
_VERTS_PER_COMPLEXITY = {2: 1.5, 3: 2.2}


def _sym_tensor_indices(dim: int) -> list[tuple[int, int]]:
    """Upper-triangle ``(i, j)`` index pairs for a symmetric ``dim x dim`` tensor, row-major:
    2D -> [(0,0),(0,1),(1,1)] (3 comps); 3D -> [(0,0),(0,1),(0,2),(1,1),(1,2),(2,2)] (6 comps).
    This is Mmg's Medit tensor-solution component ordering."""
    return [(i, j) for i in range(dim) for j in range(i, dim)]


def _unpack_sym_tensor(field: np.ndarray, dim: int) -> np.ndarray:
    """Expand packed upper-triangle metric components ``(n, 3|6)`` to full ``(n, dim, dim)``."""
    n = field.shape[0]
    M = np.zeros((n, dim, dim))
    for k, (i, j) in enumerate(_sym_tensor_indices(dim)):
        M[:, i, j] = field[:, k]
        M[:, j, i] = field[:, k]
    return M


def remesh_with_mmg(
    domain: Any,
    vertex_size: np.ndarray,
    *,
    copy: bool = True,
    hmin: float | None = None,
    hmax: float | None = None,
    hgrad: float = 1.3,
    hausd: float | None = None,
    verbose: int = -1,
):
    """Locally remesh ``domain`` to a per-vertex target edge size.

    Args:
        domain: A meshed 2D (triangle) or 3D (tetrahedron) ``jno`` domain.
        vertex_size: Either ``(n_vertices,)`` isotropic target edge lengths (smaller = finer), or an
            ``(n_vertices, 3)`` **anisotropic** metric tensor ``(m11, m12, m22)`` per vertex (e.g. from
            :func:`hessian_metric`), which additionally sets the *direction* of refinement -- stretched
            triangles aligned to a directional feature.
        copy: If ``True`` (default) apply the new mesh to a shallow copy and return it, leaving
            ``domain`` untouched.  If ``False`` remesh ``domain`` **in place** (used by the adaptive
            driver, so constraints bound to ``domain`` re-assemble on the refined mesh).
        hmin, hmax: Hard clamps on the produced edge length.  Default to half the smallest and twice the
            largest requested size, so the requested field is never itself clamped away (a too-large
            ``hmin`` would silently cap the refinement).
        hgrad: Maximum ratio between adjacent edge lengths (size gradation).
        hausd: Hausdorff boundary-approximation tolerance (only relevant for curved boundaries;
            polygonal boundaries stay exact regardless).

    Returns:
        domain: The remeshed domain (a shallow copy if ``copy``, else ``domain`` itself). Spatial tag
            predicates (``domain.tag(...)``) are preserved, so ``jno.fem`` boundary conditions bound to
            those tags resolve geometrically on the new nodes.

    Note:
        Polygonal corners (including a reentrant corner) are pinned as *required* so the
        domain geometry is preserved exactly; boundary edges are left splittable so the
        boundary can still be refined along its straight segments.
    """
    return _mmg_remeshed(domain, vertex_size, hmin=hmin, hmax=hmax, hgrad=hgrad, hausd=hausd, verbose=verbose).apply(copy)


@dataclass
class _Remeshed:
    """A mesher's output BEFORE it is put on the domain: ``apply(copy)`` puts it there.

    Split out so a caller holding a DOF budget can count the new mesh's DOFs first and mesh again if it
    missed (:func:`_remesh_holding_dofs`) -- once applied, the old mesh the size field was defined on is
    gone. ``cell_type`` is the meshio name (``line`` / ``triangle`` / ``tetra`` / ``quad``).
    """

    points: np.ndarray
    cells: np.ndarray
    cell_type: str
    _apply: Any

    def apply(self, copy: bool):
        return self._apply(copy)


def _mmg_remeshed(
    domain: Any,
    vertex_size: np.ndarray,
    *,
    hmin: float | None = None,
    hmax: float | None = None,
    hgrad: float = 1.3,
    hausd: float | None = None,
    verbose: int = -1,
) -> _Remeshed:
    """:func:`remesh_with_mmg` up to, not including, putting the new mesh on ``domain``."""
    dim = int(domain.dimension)
    if dim == 1:
        # mmg has no 1-D mode, and needs none: an interval mesh is a sorted list of vertices, so
        # honouring a size field is subdivision rather than remeshing. Same signature and the same
        # returned domain, so every caller (the steady AFEM loop, the transient re-mesher) is
        # dimension-agnostic above this line.
        return _line_1d_remeshed(domain, vertex_size, hmin=hmin, hmax=hmax, hgrad=hgrad)
    if dim not in (2, 3):
        raise NotImplementedError(f"remesh_with_mmg supports 1D line and 2D/3D simplicial meshes; got dimension {dim}.")
    _require_simplex(domain, dim, "h-adaptive remeshing (mmg)")

    import mmgpy  # lazy: optional dependency, only needed for adaptive refinement

    pts = np.asarray(domain.mesh.points)[:, :dim].astype(np.float64)
    field = np.asarray(vertex_size, dtype=np.float64)

    # (n,) / (n,1) -> isotropic size; (n, 3 in 2D / 6 in 3D) -> anisotropic metric tensor
    n_tensor = 3 if dim == 2 else 6
    anisotropic = field.ndim == 2 and field.shape[1] == n_tensor
    if not anisotropic:
        field = field.reshape(-1)
        if not np.all(field > 0):
            raise ValueError("vertex_size must be strictly positive.")
    if field.shape[0] != pts.shape[0]:
        raise ValueError(f"metric field has {field.shape[0]} entries but the mesh has {pts.shape[0]} vertices.")

    _n_elems = len(np.asarray(domain.mesh.cells_dict["triangle" if dim == 2 else "tetra"]))
    mat_refs, ref_names = _material_refs(domain, _n_elems, dim)

    if dim == 2:
        elems = np.asarray(domain.mesh.cells_dict["triangle"]).astype(np.int32)
        bfacets = _boundary_edges_from_triangles(elems)
        corners = _corner_vertices(pts, bfacets)
        m = mmgpy.MmgMesh2D()
        m.set_mesh_size(len(pts), len(elems), 0, len(bfacets))
        m.set_vertices(pts)
        if mat_refs is None:
            m.set_triangles(elems)
        else:
            m.set_triangles(elems, mat_refs)  # material references: mmg keeps the interfaces between them
        m.set_edges(bfacets, np.ones(len(bfacets), dtype=np.int32))
        if len(corners):  # pin polygonal corners so the geometry is preserved exactly
            m.set_corners(corners)
            m.set_required_vertices(corners)
    else:
        elems = np.asarray(domain.mesh.cells_dict["tetra"]).astype(np.int32)
        bfacets = _boundary_faces_from_tets(elems)
        m = mmgpy.MmgMesh3D()
        m.set_mesh_size(len(pts), len(elems), 0, len(bfacets), 0, 0)
        m.set_vertices(pts)
        # Real material references, so mmg preserves the interfaces between them (see `_material_refs`).
        m.set_tetrahedra(elems, mat_refs if mat_refs is not None else np.ones(len(elems), dtype=np.int32))
        m.set_triangles(bfacets, np.ones(len(bfacets), dtype=np.int32))
        # mmg3d auto-detects the boundary ridges/corners of a polyhedral surface and keeps
        # boundary vertices on it, so a polyhedral geometry is preserved without extra marking

    if anisotropic:
        # eigen-sizes of the tensor set the hmin/hmax window; the mmg tensor channel is aniso
        eig = np.linalg.eigvalsh(_unpack_sym_tensor(field, dim))
        sizes = 1.0 / np.sqrt(np.clip(eig, 1e-300, None))
        m.set_field("tensor", field)
    else:
        sizes = field
        m.set_field("metric", field.reshape(-1, 1))

    if hmin is None:
        hmin = float(sizes.min()) * 0.5
    if hmax is None:
        hmax = float(sizes.max()) * 2.0
    opts: dict[str, float] = {"hmin": hmin, "hmax": hmax, "hgrad": hgrad, "verbose": verbose}
    if hausd is not None:
        opts["hausd"] = hausd
    m.remesh(**opts)

    v_out = np.asarray(m.get_vertices())[:, :dim]
    if dim == 2:
        t_out, t_refs = m.get_triangles_with_refs()
        f_out, _ = m.get_edges_with_refs()
    else:
        t_out, t_refs = m.get_tetrahedra_with_refs()
        f_out, _ = m.get_triangles_with_refs()
    t_out, f_out = np.asarray(t_out), np.asarray(f_out)
    cell_refs = None if mat_refs is None else np.asarray(t_refs)
    return _Remeshed(
        v_out,
        t_out,
        "triangle" if dim == 2 else "tetra",
        lambda copy: _domain_from_arrays(domain, v_out, t_out, f_out, copy=copy, cell_refs=cell_refs, ref_names=ref_names),
    )


def _remesh_line_1d(domain: Any, vertex_size: Any, *, hmin, hmax, hgrad: float, copy: bool):
    """:func:`_line_1d_remeshed`, applied to ``domain`` (or a copy)."""
    return _line_1d_remeshed(domain, vertex_size, hmin=hmin, hmax=hmax, hgrad=hgrad).apply(copy)


def _line_1d_remeshed(domain: Any, vertex_size: Any, *, hmin, hmax, hgrad: float) -> _Remeshed:
    """Rebuild a 1-D line mesh to honour a per-vertex target size — the 1-D face of
    :func:`remesh_with_mmg`.

    An interval mesh *is* a sorted vertex list, so there is nothing to remesh: each element is
    subdivided into as many equal pieces as its requested size demands. That makes the 1-D path exact
    where mmg is approximate, and it needs no optional dependency.

    ``hgrad`` is the size gradation mmg applies in 2-D/3-D — the cap on the ratio between neighbouring
    edge lengths. Without it a sharply peaked estimator produces a 100x jump between adjacent elements,
    which is both wasteful and badly conditioned; it is imposed here by two monotone sweeps over the
    sorted vertices (forward then backward), the 1-D form of mmg's gradation.

    The endpoints are never moved, so the domain's geometry is preserved exactly.
    """
    verts = np.asarray(domain.mesh.points)[:, 0].astype(np.float64)
    cells = np.asarray(domain.mesh.cells_dict["line"], dtype=np.int64)
    sizes = np.asarray(vertex_size, dtype=np.float64).reshape(-1)
    if sizes.shape[0] != verts.shape[0]:
        raise ValueError(f"metric field has {sizes.shape[0]} entries but the mesh has {verts.shape[0]} vertices.")
    if not np.all(sizes > 0):
        raise ValueError("vertex_size must be strictly positive.")

    lengths = np.abs(verts[cells[:, 1]] - verts[cells[:, 0]])
    hmin = float(sizes.min()) * 0.5 if hmin is None else float(hmin)
    hmax = float(sizes.max()) * 2.0 if hmax is None else float(hmax)
    sizes = np.clip(sizes, hmin, hmax)

    order = np.argsort(verts)
    xs, s = verts[order], sizes[order].copy()
    # Gradation, as mmg means it: the ratio between ADJACENT edge sizes is capped at `hgrad`. One
    # forward and one backward sweep is enough — after them every neighbouring pair satisfies the cap,
    # because each sweep is monotone in the direction it travels.
    for i in range(1, len(xs)):
        s[i] = min(s[i], s[i - 1] * hgrad)
    for i in range(len(xs) - 2, -1, -1):
        s[i] = min(s[i], s[i + 1] * hgrad)

    out = [xs[0]]
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        n_sub = max(1, int(np.ceil((b - a) / min(s[i], s[i + 1]))))
        out.extend(np.linspace(a, b, n_sub + 1)[1:])
    new_x = np.asarray(out, dtype=np.float64)
    del lengths

    n = new_x.shape[0] - 1
    new_cells = np.column_stack([np.arange(n), np.arange(1, n + 1)]).astype(np.int64)
    # the boundary of an interval is its two endpoint VERTICES (the block `jno.domain.line` builds)
    bfacets = np.array([[0], [n]], dtype=np.int64)
    pts = new_x.reshape(-1, 1)
    return _Remeshed(pts, new_cells, "line", lambda copy: _domain_from_arrays(domain, pts, new_cells, bfacets, copy=copy))


_RESERVED_CELL_SETS = ("interior", "boundary")


def _material_refs(domain, n_elems: int, dim: int):
    """Per-element integer material reference from the mesh's NAMED volume cell-sets.

    Mmg is natively multi-domain: give each element its material reference and it keeps the surface
    between differing references as a real interface, refining along it rather than moving nodes
    through it. Passing a constant reference instead tells Mmg the whole mesh is one material, and a
    thin inclusion is free to dissolve -- silently, since the result is still a valid mesh.

    Returns ``(refs, name_of_ref)`` where ``name_of_ref`` maps each reference to the TUPLE of region
    names that reference means (a cell can be in several -- see below), or ``(None, {})`` when the
    mesh carries no named volume region,
    in which case the caller keeps the single-material path. ``cell_sets`` indexes into each
    ``mesh.cells`` block separately while mmg receives the concatenated ``cells_dict`` array, so the
    per-block offset is applied here.
    """
    from ...domain.mesh_utils import mesh_cell_region_membership

    membership = mesh_cell_region_membership(getattr(domain, "mesh", None), dim)
    names = sorted(membership)
    if not names:
        return None, {}
    member = np.stack([membership[nm] for nm in names], axis=1)
    if member.shape[0] != n_elems:
        raise ValueError(
            f"jno.domain.refine: the mesh's cell regions describe {member.shape[0]} cells but the "
            f"remesh is operating on {n_elems} -- the region membership and the element array "
            "disagree about which mesh this is."
        )

    combos, inverse = np.unique(member, axis=0, return_inverse=True)
    if len(combos) > 2048:
        raise ValueError(
            f"jno.domain.refine: the mesh's named volume regions form {len(combos)} distinct "
            "overlap combinations, more material references than mmg is given here. Simplify the "
            "region groups, or remesh with the overlapping groups removed."
        )
    refs = (np.asarray(inverse).reshape(-1) + 1).astype(np.int32)  # mmg references are 1-based
    name_of_ref = {int(r + 1): tuple(np.asarray(names)[combos[r]].tolist()) for r in range(len(combos))}
    return refs, name_of_ref


def _domain_from_arrays(
    template: Any,
    points: np.ndarray,
    elems: np.ndarray,
    bfacets: np.ndarray,
    *,
    copy: bool,
    cell_refs: np.ndarray | None = None,
    ref_names: dict | None = None,
):
    """Apply remeshed ``points / elements / boundary-facets`` to a domain.

    Builds a ``meshio.Mesh`` carrying ``interior`` (triangles in 2D / tetrahedra in 3D) and
    ``boundary`` (line / triangle) cell-sets, then runs it through ``_apply_mesh`` on either
    a shallow copy of ``template`` (``copy=True``) or ``template`` itself (``copy=False``, in
    place).  Named boundary sub-tags are *not* stored in the mesh -- they re-derive
    geometrically from ``template``'s spatial predicates.
    """
    import meshio

    points = np.asarray(points, dtype=np.float64)
    dim = points.shape[1]
    n_pts = points.shape[0]
    pts3 = np.zeros((n_pts, 3), dtype=np.float64)
    pts3[:, :dim] = points
    elems = np.asarray(elems, dtype=np.int64)
    bfacets = np.asarray(bfacets, dtype=np.int64)

    elem_type, facet_type = {1: ("line", "vertex"), 2: ("triangle", "line")}.get(dim, ("tetra", "triangle"))
    cells = [(elem_type, elems), (facet_type, bfacets)]
    n_e, n_f = len(elems), len(bfacets)
    empty = np.asarray([], dtype=np.int64)
    cell_sets = {
        "interior": [np.arange(n_e, dtype=np.int64), empty],
        "boundary": [empty, np.arange(n_f, dtype=np.int64)],
    }
    if dim == 1:
        # `jno.domain.line` names the two endpoint vertices; re-declare them here so `left` / `right`
        # survive the remesh as cell sets, exactly as the mesh generator's named edge regions are
        # re-derived geometrically in 2D/3D by `_capture_geometric_boundary_tags`.
        lo = int(np.argmin(points[:, 0][np.asarray(bfacets).reshape(-1)]))
        cell_sets["left"] = [empty.copy(), np.array([lo], dtype=np.int64)]
        cell_sets["right"] = [empty.copy(), np.array([1 - lo], dtype=np.int64)]
    # Named volume regions, restored from the references mmg carried through the remesh. Without
    # this the regions exist in the mesh mmg returned but not in the domain rebuilt from it, so a
    # multi-material problem silently becomes single-material one step after the interfaces survived.
    if cell_refs is not None and ref_names:
        refs = np.asarray(cell_refs).reshape(-1)
        if refs.shape[0] != n_e:
            raise ValueError(
                f"jno.domain.refine: mmg returned {refs.shape[0]} element references for {n_e} "
                "elements — the material reference array and the element array disagree."
            )
        by_name: dict = {}
        for r, nms in ref_names.items():
            for nm in nms if isinstance(nms, (tuple, list)) else (nms,):
                by_name.setdefault(nm, []).append(r)
        for nm, rs in by_name.items():
            cell_sets[nm] = [np.flatnonzero(np.isin(refs, rs)).astype(np.int64), empty.copy()]
    new_mesh = meshio.Mesh(pts3, cells, cell_sets=cell_sets)

    target = _shallow_copy(template) if copy else template
    # Drop native-FEM caches keyed to the old mesh so they rebuild for the new one.
    for attr in list(vars(target)):
        # `_fem_assembly_points` / `_fem_assembly_cells` are the assembly-mesh snapshot that
        # `_cell_region_mask` classifies against. They match neither "_fem_native" nor the explicit
        # tuple, so they used to SURVIVE the remesh and a per-region coefficient was then built
        # against the old mesh -- measured 433 mask entries for a 3,712-cell mesh.
        if attr.startswith(("_fem_native", "_fem_assembly")) or attr == "_integral_weight_cache":
            delattr(target, attr)
    # Give the mesh-generator's named boundary regions a predicate BEFORE the reset, so they are
    # re-derived on the new mesh exactly like a user `.tag()` (see `_capture_geometric_boundary_tags`).
    _capture_geometric_boundary_tags(target)
    # Drop the OLD mesh's predicate-tag state (boundary regions / indices / normals / pools /
    # context) so a re-tag re-derives it cleanly on the new mesh; stale surface-tag state otherwise
    # corrupts re-assembled Neumann/Robin/absorbing terms (predicates in `_tag_predicates` are kept).
    if hasattr(target, "_reset_custom_tag_state"):
        target._reset_custom_tag_state()
    target._apply_mesh(new_mesh)
    # `_apply_mesh` rebuilds the spatial (N, D) mesh pool but does not re-broadcast it over time; on a
    # transient domain re-tile it (idempotent), so `domain.variable(...)` on the remeshed / moved domain
    # samples spatiotemporally again — otherwise a state-dependent velocity reading the field via the DSL
    # on the moved mesh hits a 2-D pool where it expects (T, N, D). Mirrors `_remesh_periodic`.
    if getattr(target, "_is_time_dependent", False) and getattr(target, "time", None) is not None:
        target._add_time_dimension(*target.time)
    return target


def _apply_new_mesh(template: Any, new_mesh: Any, *, copy: bool):
    """Put ``new_mesh`` on ``template`` (or a shallow copy), resetting everything keyed to the old one.

    Factored out of :func:`_domain_from_arrays` so the mmg path and the rebuild path below cannot
    drift apart in what they invalidate — a stale native-FEM cache or a surviving boundary region is
    exactly the kind of thing that re-appears as a silently homogeneous problem after a remesh.
    """
    target = _shallow_copy(template) if copy else template
    for attr in list(vars(target)):
        # `_fem_assembly_points` / `_fem_assembly_cells` are the assembly-mesh snapshot that
        # `_cell_region_mask` classifies against. They match neither "_fem_native" nor the explicit
        # tuple, so they used to SURVIVE the remesh and a per-region coefficient was then built
        # against the old mesh -- measured 433 mask entries for a 3,712-cell mesh.
        if attr.startswith(("_fem_native", "_fem_assembly")) or attr == "_integral_weight_cache":
            delattr(target, attr)
    _capture_geometric_boundary_tags(target)
    if hasattr(target, "_reset_custom_tag_state"):
        target._reset_custom_tag_state()
    target._apply_mesh(new_mesh)
    if getattr(target, "_is_time_dependent", False) and getattr(target, "time", None) is not None:
        target._add_time_dimension(*target.time)
    return target


def _rebuild_to_size(domain: Any, vertex_size: np.ndarray, *, copy: bool = False):
    """:func:`_rebuilt_remeshed`, applied to ``domain`` (or a copy)."""
    return _rebuilt_remeshed(domain, vertex_size).apply(copy)


def _rebuilt_remeshed(domain: Any, vertex_size: np.ndarray) -> _Remeshed:
    """Remesh a **quadrilateral** domain by rebuilding its ``shape`` plan at a new size field.

    There is no mmg for quads: mmg adapts by edge split/collapse/swap, operations defined on
    simplices. But a quadrilateral mesh in jNO is a triangle mesh that gmsh has recombined, and the
    size field that drives the triangulation is already a first-class part of the plan — so the
    adaptive step is "rebuild the same geometry at a finer size where it is marked", which needs no
    new mesher. The plan is kept on ``domain._constructor_source``.

    Measured: recombination survives exactly the grading this produces — 0 leftover triangles on a
    uniform mesh, at 8x and 20x grading, on an L-shape graded into its re-entrant corner, and around a
    locally refined hole. It is still checked on every rebuild rather than trusted, because a mixed
    mesh would otherwise reach the assembler as a less clear refusal.

    Unlike mmg this is a **global** remesh: the new mesh does not nest inside the old one and the
    vertex count is not incremental. The solution transfer already handles unrelated meshes, so that
    costs time, not correctness.
    """
    plan = getattr(domain, "_constructor_source", None)
    if plan is None or not hasattr(plan, "sized"):
        raise NotImplementedError(
            "h-adaptive remeshing of a quadrilateral mesh rebuilds the geometry at a finer size field, "
            "and this domain has no geometry to rebuild from (it was loaded from a mesh file, not "
            "built from a jno.shape). Adapt a shape-built domain, or refine the file's mesh outside jNO."
        )
    if getattr(plan, "_structured", None) is not None:
        if len(plan.leaves()) > 1:  # a rectilinear lattice of several boxes: n= is refused there, size= decides
            resolution, knob = (
                "a lattice of several boxes takes its spacing from the regions' size= (and grading=)",
                "lower the regions' size= and rebuild the lattice yourself",
            )
        else:
            resolution, knob = "a lattice's resolution is its cell COUNTS", "rebuild the lattice yourself at a larger n"
        raise NotImplementedError(
            f"h-adaptive remeshing cannot refine a shape.structured() plan: {resolution}, so rebuilding it "
            "against a marked size field returns the same mesh -- a silent no-op. Drop .structured() to let gmsh "
            f"mesh (and recombine) the geometry at a graded size, or {knob}."
        )
    dim = int(domain.dimension)
    pts = np.asarray(domain.mesh.points)[:, :dim]
    size = np.asarray(vertex_size, dtype=float).reshape(-1)
    if size.ndim != 1 or size.shape[0] != pts.shape[0]:
        raise NotImplementedError(
            "anisotropic (Hessian-metric) adaptation is not supported on a quadrilateral mesh: the "
            "metric drives mmg's directional refinement, and the rebuild path can only ask gmsh for a "
            "scalar target size. Use isotropic ZZ marking (AdaptSpec(anisotropic=False))."
        )

    from scipy.spatial import cKDTree

    # The size field lives on the OLD mesh's vertices; gmsh asks for a size at arbitrary points, so
    # carry it over by nearest-vertex lookup. Nearest rather than interpolated on purpose: the field
    # is piecewise-constant-by-marking already, and interpolating would smear the refined region's
    # edge outward by half an element.
    tree = cKDTree(pts)

    def _size_at(*coords):
        q = np.stack([np.asarray(c, dtype=float).reshape(-1) for c in coords[:dim]], axis=1)
        out = size[tree.query(q)[1]]
        # gmsh's size callback hands over SCALARS and calls `float()` on the result, so return one --
        # a 1-element array raises inside the C callback, where the exception becomes `lc = 0` and
        # gmsh reports "Wrong mesh element size lc = 0" with nothing pointing back here.
        return out if np.ndim(coords[0]) else float(out[0])

    rebuilt = plan.sized(_size_at).domain(compute_mesh_connectivity=False)
    blocks = {c.type: len(c.data) for c in rebuilt.mesh.cells}
    if blocks.get("triangle"):
        raise NotImplementedError(
            f"the rebuilt mesh is mixed: gmsh recombination left {blocks['triangle']} triangles among "
            f"{blocks.get('quad', 0)} quadrilaterals, and jNO assembles on one cell type. Coarsen the "
            "refinement (a larger refine_factor) or adapt on a triangular mesh."
        )
    return _Remeshed(
        np.asarray(rebuilt.mesh.points)[:, :dim],
        np.asarray(rebuilt.mesh.cells_dict["quad"]),
        "quad",
        lambda copy: _apply_new_mesh(domain, rebuilt.mesh, copy=copy),
    )


def _remesh_to_size(domain: Any, vertex_size, *, copy: bool = False, **mmg_kw):
    """:func:`_size_remeshed`, applied to ``domain`` (or a copy)."""
    return _size_remeshed(domain, vertex_size, **mmg_kw).apply(copy)


def _size_remeshed(domain: Any, vertex_size, **mmg_kw) -> _Remeshed:
    """Remesh to a per-vertex target size, by whichever mechanism the mesh's cell supports.

    Simplices go to mmg, which adapts them locally; quadrilaterals rebuild from the ``shape`` plan
    (:func:`_rebuild_to_size`). Everything else — a hexahedral mesh above all — refuses by name:
    there is no general all-hex mesher, so metric-driven hex remeshing is not a thing to implement.
    3-D tensor-product adaptivity needs octree refinement with hanging-node constraints instead.
    """
    from .fem_native import mesh_cell_type

    dim = int(domain.dimension)
    cell_type = mesh_cell_type(domain, dim)
    if cell_type == "quad":
        return _rebuilt_remeshed(domain, vertex_size)
    if cell_type == "hexahedron":
        raise NotImplementedError(
            "h-adaptive remeshing is not supported on a hexahedral mesh, and not for want of plumbing: "
            "no general all-hex mesher exists (gmsh's Recombine3DAll on a plain box returns tetrahedra "
            "and no hexahedra), so there is nothing to remesh TO. 3-D tensor-product adaptivity needs "
            "octree refinement with hanging-node constraints, which jNO does not have yet. Use a "
            "tetrahedral mesh, or rebuild a structured grid at a finer n."
        )
    return _mmg_remeshed(domain, vertex_size, **mmg_kw)


def _capture_geometric_boundary_tags(domain: Any) -> None:
    """Give every named boundary region a **mesh-independent predicate**, so it survives a remesh.

    The mesh generator's named edge regions (``left`` / ``right`` / ``top`` / ``bottom`` / any
    ``shape`` sub-boundary) are baked into the ORIGINAL mesh as *cell sets*.  A remeshed mesh carries
    only ``interior`` and ``boundary`` (:func:`_domain_from_arrays` builds exactly those), so those
    names vanish at the first remesh — and a Dirichlet condition bound to one of them then reaches
    ``jno.fem`` as a whole-domain residual with a trial but no test function, failing with an error
    that names neither the mesh nor the region that disappeared.  Only ``.tag()`` regions survived,
    because a *predicate* is mesh-independent and the drivers re-apply it.

    The domain does keep a mesh-independent description of each named boundary: the shapely curve it
    registered in ``_polygon_tags``.  Turn that into the same kind of spatial predicate a user
    ``.tag()`` supplies — "within tol of this curve" — and every existing re-tag path re-derives the
    region on whatever mesh comes next.  A **distance** test, not ``contains``: these are curves, and
    a point-in-curve test is false for essentially every floating-point node.  Remeshing preserves the
    boundary *geometry* (only its discretisation changes), so the new nodes lie on the same curve.

    The description used is the region's own ``BoundaryRegion`` — the segments (2-D) or triangles (3-D)
    it was registered with — and its ``contains`` test, so no new geometry code is introduced and both
    dimensions are covered by construction.  Remeshing preserves the boundary *geometry* (only its
    discretisation changes), so the new nodes lie on those same facets.

    A **distance-to-facet** test, not a point-in-curve one: these regions are curves/surfaces, and an
    exact containment test is false for essentially every floating-point node.

    Idempotent, and it never overrides a predicate that is already there — a user ``.tag()`` of the
    same name keeps its own definition.  The aggregate ``boundary`` region is skipped: it is rebuilt
    from the new mesh's cell sets directly.
    """
    regions = getattr(domain, "_boundary_regions", None)
    if not isinstance(regions, dict):
        return
    preds = getattr(domain, "_tag_predicates", None)
    if preds is None:
        preds = domain._tag_predicates = {}

    for name, region in list(regions.items()):
        if name in preds or name == "boundary":
            continue  # already predicate-backed (a user tag), or the aggregate (rebuilt from the mesh)
        if region is None or not hasattr(region, "contains"):
            continue
        has_facets = any(
            getattr(region, attr, None) is not None and len(getattr(region, attr)) > 0 for attr in ("edges", "triangles")
        )
        if not has_facets:
            continue

        def _on_region(*coords, _r=region):
            pts = np.stack([np.asarray(c, dtype=float).reshape(-1) for c in coords], axis=-1)
            return _r.contains_points(pts)

        preds[name] = _on_region


def _shallow_copy(domain: Any):
    return copy.copy(domain)


# ---------------------------------------------------------------------------
# Solution transfer -- piecewise-linear (barycentric) mesh-to-mesh interpolation
# ---------------------------------------------------------------------------
def _cells_in_basis_order(src_pts: np.ndarray, src_cells: np.ndarray, cell_idx: np.ndarray) -> np.ndarray:
    """The chosen cells' vertex ids, ordered to match the weights :func:`_locate_in_cells` returns.

    A stencil is a pair (ids, weights) and the two must be in the same order. Simplices are already
    in it — meshio and basix agree there — but a quadrilateral's weights come from a basix-tabulated
    basis while its connectivity is stored in VTK order, and the two disagree on vertices 2 and 3.
    Pairing them unpermuted interpolates from the right cell with two of its corners swapped: wrong by
    O(1), and it looks like a plausible field.

    The vertex count alone does not identify the cell — 4 vertices is a quadrilateral in 2-D and a
    tetrahedron in 3-D, and those need *different* permutations (one swaps, one is the identity) — so
    the dimension is taken from ``src_pts``.
    """
    from .fem_native import _basix_ordered

    family = _cell_family(src_pts.shape[1], np.asarray(src_cells).shape[1])
    return _basix_ordered(np.asarray(src_cells), family)[cell_idx].astype(np.int64)


def _cell_family(dim: int, n_local: int) -> str:
    """The cell a ``(n_local,)`` connectivity row describes in ``dim`` dimensions.

    Unambiguous, so point location can dispatch on the arrays alone without being handed a domain:
    a 2-D cell has 3 vertices (triangle) or 4 (quadrilateral), a 3-D one 4 (tetrahedron) or 8
    (hexahedron).
    """
    fam = {(1, 2): "interval", (2, 3): "triangle", (2, 4): "quadrilateral", (3, 4): "tetrahedron", (3, 8): "hexahedron"}
    try:
        return fam[(int(dim), int(n_local))]
    except KeyError:
        raise NotImplementedError(
            f"point location: no cell with {n_local} vertices in {dim}-D. Expected "
            f"{sorted(n for d, n in fam if d == int(dim))}."
        ) from None


def _locate_in_tensor_cells(src_pts, src_cells, qpts, *, tol, k, cell):
    """:func:`_locate_in_cells` for quadrilateral / hexahedral meshes — same returns, Newton inverse.

    Cells are permuted into **basix** vertex order before the map is inverted, because the tabulated
    basis is written in that order; feeding VTK order evaluates a bow-tie whose Jacobian changes sign
    inside the cell, so the inverse would converge to a point in the wrong place rather than fail.
    The returned ``cell_idx`` indexes the ORIGINAL ``src_cells``, and ``weights`` are the Q1 shape
    values in basix order, matching ``ref``.
    """
    from .fem_native import _basix_ordered

    cells_b = _basix_ordered(np.asarray(src_cells), cell)

    from ._warp_geom import locate_in_tensor_cells_warp, warp_available

    if warp_available() and len(qpts) > 0 and len(src_cells) > 0:
        wres = locate_in_tensor_cells_warp(src_pts, cells_b, qpts, tol=tol, cell=cell)
        if wres is not None:
            chosen, weights, ref, inside = wres
            if not inside.all():
                miss = ~inside
                mc, mw, mr, mi = _locate_in_tensor_cells_host(src_pts, cells_b, qpts[miss], tol=tol, k=k, cell=cell)
                chosen[miss], weights[miss], ref[miss], inside[miss] = mc, mw, mr, mi
            return chosen, weights, ref, inside
    return _locate_in_tensor_cells_host(src_pts, cells_b, qpts, tol=tol, k=k, cell=cell)


def _locate_in_tensor_cells_host(src_pts, cells_b, qpts, *, tol, k, cell):
    from scipy.spatial import cKDTree

    from .fem_lagrange import _invert_tensor_map

    dim = src_pts.shape[1]
    cell_verts = src_pts[cells_b]  # (C, A, dim)
    kk = int(min(max(k, 1), len(cells_b)))
    _, cand = cKDTree(cell_verts.mean(axis=1)).query(qpts, k=kk)
    cand = np.asarray(cand).reshape(len(qpts), kk)

    V = cell_verts[cand]  # (Q, kk, A, dim)
    xi, N = _invert_tensor_map(V, np.broadcast_to(qpts[:, None, :], (len(qpts), kk, dim)), cell)

    # inside the reference hypercube [0, 1]^tdim, which is basix's quad/hex
    slack = np.minimum(np.stack([xi, 1.0 - xi], axis=0).min(axis=0), 0.0).sum(axis=-1)  # <= 0, 0 = inside
    inside_cand = slack >= -tol
    any_inside = inside_cand.any(axis=1)
    choice = np.where(any_inside, np.argmax(inside_cand, axis=1), np.argmax(slack, axis=1))
    q = np.arange(len(qpts))
    chosen, inside = cand[q, choice], inside_cand[q, choice]

    # Outside points are projected onto the nearest cell by clamping the reference coordinate, the
    # tensor-product twin of clamping + renormalising barycentric weights on a simplex.
    xi_c = np.clip(xi[q, choice], 0.0, 1.0)
    weights = np.where(inside[:, None], N[q, choice], _tensor_shape_values(xi_c, cell))
    ref = np.where(inside[:, None], xi[q, choice], xi_c)
    return chosen.astype(np.int64), weights, ref, inside


def _tensor_shape_values(xi: np.ndarray, cell: str) -> np.ndarray:
    """Q1 shape-function values at reference coordinates ``xi`` ``(Q, tdim)`` -> ``(Q, n_local)``."""
    from .fem_lagrange import _lagrange_basix, basix_cell

    bcell, _ = basix_cell(cell)
    return np.asarray(_lagrange_basix(bcell, 1).tabulate(0, np.asarray(xi, dtype=np.float64)))[0, :, :, 0]


def _locate_in_cells(src_pts: np.ndarray, src_cells: np.ndarray, qpts: np.ndarray, *, tol: float, k: int):
    """Locate each query point in a mesh; return its containing **cell index**, stencil weights and
    reference coordinates.

    Point location is a KD-tree candidate search over cell centroids (the containing cell is almost
    always among the nearest centroids; raise ``k`` for strongly anisotropic meshes) followed by an
    inside-test in the candidate's reference cell. Returns ``(cell_idx, weights, ref, inside)``:

    - ``cell_idx`` ``(Q,)`` — the chosen cell's index into ``src_cells``;
    - ``weights`` ``(Q, n_local)`` — the **P1/Q1 shape-function values** there, i.e. the linear
      interpolation stencil over that cell's vertices;
    - ``ref`` ``(Q, tdim)`` — the point's **basix reference coordinates** in that cell, for tabulating
      a higher-order basis;
    - ``inside`` ``(Q,)`` bool — ``True`` = strictly contained; ``False`` = fell outside every
      candidate and was projected onto the nearest cell.

    On a **simplex** the two coincide (``weights == [1 - sum(ref), ref]``), because the reference
    simplex is ``v0 = 0, v_i = e_i`` and the map is affine, so its inverse is one linear solve. On a
    **quadrilateral or hexahedron** the map is bi/trilinear and has no closed-form inverse, so they
    are genuinely different objects and ``ref`` is found by Newton (:func:`_invert_tensor_map`) —
    which is why this returns both rather than making the caller slice ``weights[:, 1:]``, a
    coincidence of the simplex case that silently does not hold otherwise.

    Pure host/NumPy — the shared point-location core behind :func:`_locate_barycentric` (P1
    interpolation) and :func:`_eval_fe_fields_at_points` (general P{k}/vector transfer)."""
    dim = src_pts.shape[1]
    family = _cell_family(dim, np.asarray(src_cells).shape[1])
    if family in ("quadrilateral", "hexahedron"):
        return _locate_in_tensor_cells(src_pts, src_cells, qpts, tol=tol, k=k, cell=family)

    from ._warp_geom import locate_in_cells_warp, warp_available

    if warp_available() and len(qpts) > 0 and len(src_cells) > 0:
        wres = locate_in_cells_warp(src_pts, src_cells, qpts, tol=tol)
        if wres is not None:
            chosen, weights, ref, inside = wres
            if not inside.all():
                miss = ~inside
                mc, mw, mr, mi = _locate_in_simplices_host(src_pts, src_cells, qpts[miss], tol=tol, k=k)
                chosen[miss], weights[miss], ref[miss], inside[miss] = mc, mw, mr, mi
            return chosen, weights, ref, inside
    return _locate_in_simplices_host(src_pts, src_cells, qpts, tol=tol, k=k)


def _locate_in_simplices_host(src_pts: np.ndarray, src_cells: np.ndarray, qpts: np.ndarray, *, tol: float, k: int):
    from scipy.spatial import cKDTree

    dim = src_pts.shape[1]
    cell_verts = src_pts[src_cells]  # (C, D+1, D)
    kk = int(min(max(k, 1), len(src_cells)))
    _, cand = cKDTree(cell_verts.mean(axis=1)).query(qpts, k=kk)
    cand = np.asarray(cand).reshape(len(qpts), kk)  # (Q, kk) candidate cell indices

    V = cell_verts[cand]  # (Q, kk, nv, D)
    v0 = V[:, :, 0, :]  # (Q, kk, D)
    T = np.transpose(V[:, :, 1:, :] - v0[:, :, None, :], (0, 1, 3, 2))  # (Q, kk, D, D): columns v_i - v0
    rhs = qpts[:, None, :] - v0  # (Q, kk, D)
    detT = np.linalg.det(T)  # (Q, kk); ~0 marks a degenerate candidate
    safe = np.abs(detT) > 1e-300
    Tsafe = np.where(safe[..., None, None], T, np.eye(dim))  # avoid a singular batch member raising
    lam_rest = np.linalg.solve(Tsafe, rhs[..., None])[..., 0]  # (Q, kk, D)
    lam0 = 1.0 - lam_rest.sum(axis=-1)
    lam = np.concatenate([lam0[..., None], lam_rest], axis=-1)  # (Q, kk, nv)

    inside_cand = safe & np.all(lam >= -tol, axis=-1)  # (Q, kk)
    any_inside = inside_cand.any(axis=1)
    choice = np.where(any_inside, np.argmax(inside_cand, axis=1), np.argmax(lam.min(axis=-1), axis=1))
    q = np.arange(len(qpts))
    chosen, chosen_lam, inside = cand[q, choice], lam[q, choice], inside_cand[q, choice]

    proj = np.clip(chosen_lam, 0.0, None)  # nearest-simplex projection for the outside points
    proj = proj / np.clip(proj.sum(axis=1, keepdims=True), 1e-300, None)
    weights = np.where(inside[:, None], chosen_lam, proj)
    return chosen.astype(np.int64), weights, weights[:, 1:], inside


def _locate_barycentric(src_pts: np.ndarray, src_cells: np.ndarray, qpts: np.ndarray, *, tol: float, k: int):
    """P1 stencil form of :func:`_locate_in_cells`: return ``(idx, weights, inside)`` where ``idx``
    ``(Q, D+1)`` are the chosen simplex's **source-vertex indices** (the P1 interpolation stencil).
    Unchanged public behaviour — the state-transfer / resample / moving-boundary callers use this."""
    cell_idx, weights, _ref, inside = _locate_in_cells(src_pts, src_cells, qpts, tol=tol, k=k)
    return _cells_in_basis_order(src_pts, src_cells, cell_idx), weights, inside


def _one_ring_cells(cells: np.ndarray, n_vert: int) -> tuple[np.ndarray, np.ndarray]:
    """``(cand, mask)`` -- for each vertex, the cells incident to it, padded to a fixed width.

    Connectivity only, so a connectivity-preserving march hoists this ONCE and it is a compile-time
    constant. ``cand`` is ``(n_vert, R)`` cell indices (padding repeats the vertex's first cell, so a
    padded slot is a *valid* simplex and never produces a singular solve) and ``mask`` ``(n_vert, R)``
    marks the real entries."""
    cells = np.asarray(cells, dtype=np.int64)
    n_local = cells.shape[1]
    vid = cells.reshape(-1)
    cid = np.repeat(np.arange(cells.shape[0], dtype=np.int64), n_local)
    order = np.argsort(vid, kind="stable")
    vid, cid = vid[order], cid[order]
    counts = np.bincount(vid, minlength=n_vert)
    width = int(counts.max()) if len(counts) else 1
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    cand = np.zeros((n_vert, width), dtype=np.int64)
    mask = np.zeros((n_vert, width), dtype=bool)
    for j in range(width):
        take = counts > j
        cand[take, j] = cid[starts[take] + j]
        mask[take, j] = True
    # a vertex in no cell would leave an all-invalid row; point it at cell 0 so the solve stays regular
    cand[~mask.any(axis=1), :] = 0
    cand = np.where(mask, cand, cand[:, :1])
    return cand, mask


def _locate_in_one_ring_jax(src_pts, cells, cand, mask, qpts, *, tol: float = 1e-9):
    """P1 stencil + weights for each query point, searching only its own vertex's incident cells.

    The moving-mesh transfer asks a special question: query ``i`` is vertex ``i`` displaced by less than
    an element, on a mesh with the SAME connectivity. Its containing simplex is therefore in vertex
    ``i``'s one-ring, so the candidate set is fixed by connectivity instead of found by a KD-tree --
    static shapes, and differentiable in the positions. Same barycentric algebra as
    :func:`_locate_in_cells`, batched over a static candidate axis.

    Returns ``(idx, weights, escaped, cell)``: ``idx`` ``(Q, D+1)`` source-vertex indices, ``weights``
    ``(Q, D+1)`` barycentric coordinates, ``escaped`` ``(Q,)`` True where the point fell outside every
    candidate (the caller decides; the host route clamps such points silently), and ``cell`` ``(Q,)`` the
    chosen source cell. A P1 caller wants ``idx``, since a P1 field's DOFs *are* the vertices; a
    higher-order one wants ``cell``, to index that cell's row of the P{k} connectivity. Both are returned
    rather than derived by the caller, because re-deriving the cell from its vertex set is a search where
    here it is already known."""
    import jax.numpy as jnp

    dim = qpts.shape[1]
    cell_v = jnp.asarray(cells)[jnp.asarray(cand)]  # (Q, R, D+1)
    V = src_pts[cell_v]  # (Q, R, D+1, D)
    v0 = V[:, :, 0, :]
    T = jnp.swapaxes(V[:, :, 1:, :] - v0[:, :, None, :], 2, 3)  # columns v_i - v0
    rhs = qpts[:, None, :] - v0
    det = small_det(T)
    safe = jnp.abs(det) > 1e-300
    Tsafe = jnp.where(safe[..., None, None], T, jnp.eye(dim, dtype=T.dtype))
    lam_rest = small_matmul(small_inv(Tsafe), rhs[..., None])[..., 0]
    lam = jnp.concatenate([(1.0 - lam_rest.sum(axis=-1))[..., None], lam_rest], axis=-1)  # (Q, R, D+1)

    valid = jnp.asarray(mask) & safe
    inside = valid & jnp.all(lam >= -tol, axis=-1)
    worst = jnp.where(valid, jnp.min(lam, axis=-1), -jnp.inf)  # best-effort pick when nothing contains it
    choice = jnp.where(jnp.any(inside, axis=1), jnp.argmax(inside.astype(jnp.int32), axis=1), jnp.argmax(worst, axis=1))
    q = jnp.arange(qpts.shape[0])
    chosen_lam, chosen_idx = lam[q, choice], cell_v[q, choice]
    hit = jnp.any(inside, axis=1)

    proj = jnp.clip(chosen_lam, 0.0, None)  # nearest-simplex projection, as the host route does
    proj = proj / jnp.clip(proj.sum(axis=1, keepdims=True), 1e-300, None)
    return chosen_idx, jnp.where(hit[:, None], chosen_lam, proj), ~hit, jnp.asarray(cand)[q, choice]


def _cell_patch_cells(cells: np.ndarray, n_vert: int) -> tuple[np.ndarray, np.ndarray]:
    """``(cand, mask)`` -- for each CELL, the cells sharing at least one vertex with it, padded to a fixed
    width. The cell-level twin of :func:`_one_ring_cells`.

    :func:`_l2_transfer_jax` asks a different question from the vertex transfer: its query points are a
    cell's *quadrature* points on the moved mesh, not a moved vertex, so the containing old cell is not in
    any one vertex's ring -- it is in the union of the rings of the cell's own vertices. Connectivity only,
    so a connectivity-preserving march hoists this once and it rides the scan as a constant."""
    cells = np.asarray(cells, dtype=np.int64)
    ring, rmask = _one_ring_cells(cells, n_vert)
    # union the incident-cell lists of a cell's own vertices, per cell
    per = ring[cells]  # (n_cells, n_local, R)
    flat = np.where(rmask[cells], per, -1).reshape(cells.shape[0], -1)  # (n_cells, n_local*R)

    # Row-wise unique WITHOUT a Python loop. A per-row `np.unique` cost 87.7 ms at 23k cells and grows
    # linearly (~0.4 s at 100k), which is real on this library's dominant cost, the build. Sorting puts
    # duplicates adjacent and the -1 padding first, so "keep" is a shifted comparison, and a stable
    # argsort on `~keep` compacts the survivors left in one gather.
    s = np.sort(flat, axis=1)
    keep = s >= 0
    keep[:, 1:] &= s[:, 1:] != s[:, :-1]
    order = np.argsort(~keep, axis=1, kind="stable")
    s, keep = np.take_along_axis(s, order, axis=1), np.take_along_axis(keep, order, axis=1)
    width = max(int(keep.sum(axis=1).max()), 1)
    cand, mask = s[:, :width].copy(), keep[:, :width]
    # padding repeats the row's first candidate, so a padded slot is a VALID simplex and never
    # produces a singular solve -- the same convention `_one_ring_cells` uses
    cand = np.where(mask, cand, cand[:, :1])
    return cand, mask


def _l2_project_across_meshes(src_pts, src_cells, src_state, src_layout, dst_pts, dst_cells, dst_layout, dim, *, total_dst):
    """Conservative L2 projection of a P1 state from one mesh onto a DIFFERENT one: the Galerkin
    transfer ``M(dst) u_new = b``, ``b_i = int_{Omega_dst} u_old phi_i^dst``.

    :func:`_l2_transfer_jax` already does this for mesh MOTION, but it requires both meshes to share one
    cell array -- its point location is a one-ring search, which is right when vertices have shifted a
    little and useless when the mesh has been rebuilt. So a remesh fell back to pointwise nodal
    interpolation (``_eval_fe_fields_at_points``), which is what `_l2_transfer_jax`'s own docstring warns
    about: on a translating Gaussian it lost **27.6 % of the peak over 2 steps**.

    Measured on a laser-heated drop, where the field is a 300 -> 3000 K layer a few cells thick, the
    pointwise transfer cost **540 K of peak and 6 % of the thermal energy at a single remesh** -- the melt
    pool visibly collapsed. This routine is conservative by construction: integrating against the new
    basis preserves ``int u`` exactly, up to quadrature.

    Host-side (a KD-tree point location, :func:`_locate_in_cells`), which is where a remesh happens
    anyway -- that is precisely the constraint that forced the traced version to use a one-ring search.

    P1 only: the stencil `_locate_in_cells` returns is the P1 shape function over the containing cell, so
    a higher-order SOURCE field cannot be evaluated through it. The caller falls back for those.
    """
    import numpy as _np
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    # degree-4 rule on the reference triangle (weights sum to 1; scaled by the physical area below).
    # Degree 4 rather than the 2 a P1 mass matrix needs: `u_old` is piecewise linear on the OTHER mesh,
    # so on a destination cell it is not a polynomial and the load vector is the inexact part.
    a1, b1, w1 = 0.816847572980459, 0.091576213509771, 0.109951743655322
    a2, b2, w2 = 0.108103018168070, 0.445948490915965, 0.223381589678011
    bary = _np.array([[a1, b1, b1], [b1, a1, b1], [b1, b1, a1], [a2, b2, b2], [b2, a2, b2], [b2, b2, a2]])
    wq = _np.array([w1, w1, w1, w2, w2, w2])

    P_s, C_s = _np.asarray(src_pts)[:, :dim], _np.asarray(src_cells)
    P_d, C_d = _np.asarray(dst_pts)[:, :dim], _np.asarray(dst_cells)
    u_src = _np.asarray(src_state)
    nd = len(P_d)

    V = P_d[C_d]  # (n_cell, 3, dim)
    area = 0.5 * _np.abs(
        (V[:, 1, 0] - V[:, 0, 0]) * (V[:, 2, 1] - V[:, 0, 1]) - (V[:, 2, 0] - V[:, 0, 0]) * (V[:, 1, 1] - V[:, 0, 1])
    )
    qx = _np.einsum("qa,cad->qcd", bary, V)  # (n_q, n_cell, dim) physical quad points
    loc = _locate_in_cells(P_s, C_s, qx.reshape(-1, dim), tol=1e-9, k=12)
    cell_idx, wts = _np.asarray(loc[0]), _np.asarray(loc[1])

    # consistent mass on the destination mesh: M_ij = sum_q w_q |T| N_i N_j
    rows, cols, vals = [], [], []
    for i in range(3):
        for j in range(3):
            rows.append(C_d[:, i])
            cols.append(C_d[:, j])
            vals.append(_np.einsum("q,q,q->", wq, bary[:, i], bary[:, j]) * area)
    M = coo_matrix((_np.concatenate(vals), (_np.concatenate(rows), _np.concatenate(cols))), shape=(nd, nd)).tocsr()

    out = []
    offs, vecs = src_layout["offsets"], src_layout["vecs"]
    for f in range(len(vecs)):
        blk = u_src[int(offs[f]) : int(offs[f + 1])].reshape(-1, int(vecs[f]))
        comp = []
        for c in range(int(vecs[f])):
            src_nodal = blk[:, c]
            uq = _np.einsum("qa,qa->q", wts, src_nodal[C_s[cell_idx]]).reshape(len(wq), -1)
            b = _np.zeros(nd)
            for i in range(3):
                _np.add.at(b, C_d[:, i], _np.einsum("q,q,qc->c", wq, bary[:, i], uq) * area)
            comp.append(spsolve(M, b))
        out.append(_np.stack(comp, axis=1) if int(vecs[f]) > 1 else comp[0][:, None])
    return _np.concatenate([o.reshape(-1) for o in out])[:total_dst]


def _mass_cg(m_loc, cf, n_nodes: int, b, *, x0=None, tol: float, maxiter: int):
    """Solve ``M x = b`` for the P{k} mass whose element blocks are ``m_loc`` ``(n_cells, n_dof, n_dof)`` on the
    connectivity ``cf``: matrix-free Jacobi-CG, the vector mass being ``M (x) I`` so every column of ``b``
    ``(n_nodes, vec)`` rides one solve. Shared by the conservative transfer and the adaptivity criterion."""
    import jax
    import jax.numpy as jnp

    cf = jnp.asarray(cf)
    m_diag = jax.ops.segment_sum(jnp.einsum("cii->ci", m_loc).reshape(-1), cf.reshape(-1), num_segments=n_nodes)
    jac = 1.0 / jnp.where(jnp.abs(m_diag) > 1e-30, m_diag, 1.0)

    def mass_apply(z):
        """The scalar mass applied to every component at once -- the vector mass is M (x) I."""
        out_c = jnp.einsum("cij,cjv->civ", m_loc, z[cf])
        return jax.ops.segment_sum(out_c.reshape(-1, z.shape[-1]), cf.reshape(-1), num_segments=n_nodes)

    return jax.scipy.sparse.linalg.cg(
        mass_apply, b, x0=x0, tol=tol, atol=0.0, maxiter=maxiter, M=lambda z: jac[:, None] * z
    )[0]


def _lagrange_cell_mass(X, cells, dim: int, order: int):
    """Element mass blocks ``∫_K φ_i φ_j`` of the P{order} nodal-Lagrange basis on the straight-sided simplices
    ``cells`` of ``X`` -- integrated EXACTLY (degree 2·order), as :func:`_l2_transfer_jax` does."""
    import jax.numpy as jnp
    from basix import CellType, make_quadrature

    ct = {1: CellType.interval, 2: CellType.triangle}.get(dim, CellType.tetrahedron)
    qp, qw = make_quadrature(ct, max(3, 2 * int(order)))
    X, cells = jnp.asarray(X), jnp.asarray(cells)
    v = X[cells]
    J = jnp.stack([v[:, i + 1] - v[:, 0] for i in range(dim)], axis=2)
    detJ = jnp.abs(small_det(J))
    phi_q = jnp.asarray(_tabulate_lagrange_at(dim, int(order), np.asarray(qp, dtype=np.float64)), dtype=X.dtype)
    return jnp.einsum("q,c,qi,qj->cij", jnp.asarray(qw, dtype=X.dtype), detJ, phi_q, phi_q)


def _l2_transfer_jax(
    X_old, X_new, cells, dim, u, off, *, orders=None, vecs=None, cells_f=None, qdeg=None, tol=None, maxiter: int = 200
):
    r"""Carry a finite-element state from the old mesh onto the moved one by **conservative L2
    projection** -- the Galerkin transfer ``M(X_new) u_new = b``, ``b_i = ∫_{Ω_new} u_old φ_i^new``. Pure
    JAX, static shapes, differentiable in both meshes and in ``u``.

    Handles **any nodal-Lagrange order and value shape**, per field: pass ``orders`` / ``vecs`` /
    ``cells_f`` from :func:`_field_layout` (defaults describe scalar P1). Two things make the
    higher-order case cheap rather than a rewrite. The mesh geometry is **P1 whatever the field order**
    -- a moved simplex stays straight-sided -- so the quadrature map and the point location are shared by
    every field and computed once. And the P{k} connectivity is **unchanged by the move**, because the
    move preserves topology; only the vertex positions differ, so the seed assembly's ``cells_f`` stays
    valid for the whole march and the new DOF *coordinates* are never needed at all.

    Replaces a pointwise re-interpolation (``u_new[i] = u_old(x_new[i])``, still available as
    :func:`_locate_in_one_ring_jax`, which remains this function's point-location core and its test
    oracle). Pointwise sampling is neither conservative nor optimal, and it is applied once per step so
    its error **accumulates**: on a rigid translation carrying a Gaussian bump with ``κ ≈ 0`` -- where the
    exact answer is "the field never changes at a fixed spatial point" -- the peak fell 27.6 % over 2
    steps and 33.0 % over 16. Refining ``dt`` made the answer *worse*, which is the opposite of what a
    first-order scheme should do.

    Measured against the route it replaces (same problem, same mesh):

    ============================  ==================  ==================
    rigid translation, peak       pointwise           L2
    ============================  ==================  ==================
    2 steps                       -27.6 %             **-11.5 %**
    16 steps                      -33.0 %             **-9.1 %**
    ============================  ==================  ==================

    -- three times less loss, and the sign of the *trend* flips: refining ``dt`` now helps, where before
    every extra step cost more. A zero-velocity march is untouched either way (0.00 %), and transferring
    between two identical meshes returns the field bit-for-bit, which is the sharp self-test: the system
    is then ``M u_new = M u_old``.

    **Conservation is algebraic but not exact.** ``Σ_i φ_i = 1`` gives ``Σ_i b_i = ∫_{Ω_new} u_old`` and
    ``Σ_i (M u_new)_i = ∫_{Ω_new} u_new`` by construction, so the projection conserves whatever the load
    vector integrated. What it integrated is only accurate to the quadrature, and the integrand
    ``u_old·φ_i^new`` is piecewise-quadratic **with kinks** wherever an old cell edge crosses a new cell --
    which no smooth rule integrates exactly. Measured on a fixed domain (interior vertices jittered, so
    ``Ω`` cannot change), relative drift in ``∫u``:

    ============  ================  ================
    jitter        pointwise         L2
    ============  ================  ================
    0.004         3.2e-03           **1.5-2.5e-04**
    0.012         8.6e-03           **2.4-5.8e-04**
    ============  ================  ================

    The spread is across ``qdeg`` 2/3/4 and is **not monotone in it** -- the residual is set by the kinks,
    not by the rule, so raising the degree buys nothing. Exact conservation would need the old/new
    supermesh (Farrell & Maddison, *Conservative interpolation between volume meshes*, CMAME **200**
    (2011) 89-100), whose intersections are variable-size polygons and therefore not traceable. ``qdeg=3``
    is the default because it is exact for the *unbroken* quadratic and measures no worse than 4.

    **What this does not fix.** An L2 projection is still a contraction, so it reduces the peak loss
    rather than removing it (and, not being monotone, it overshoots slightly where the pointwise route
    undershoots). Removing it entirely means not transferring at all -- holding the DOFs on the moving
    vertices (Lagrangian) and carrying the motion in an ALE ``-w·∇u`` term instead, which is a different
    semidiscretisation, not a better transfer. :func:`run_mesh_motion` does exactly that when a weak form
    reads the mesh velocity ``xi.d(ti)``.

    **Cost.** More location work than the pointwise route (a cell's quadrature points against a wider
    patch, rather than one moved vertex against its own ring) plus a mass solve, but the march is
    dominated by the θ-step: end to end, 513 vertices over 10 steps measured 2.03 s -> 2.24 s, i.e. ~10 %,
    for an identical mesh trajectory.

    Steps, all of them traceable: the reference rule comes from ``basix.make_quadrature`` (the same
    builder the assembler uses); the physical points are affine in ``X_new``; each is located in the OLD
    mesh over its cell's fixed-width patch (:func:`_cell_patch_cells`); the load vector is a
    ``segment_sum`` scatter; and the mass is applied matrix-free under Jacobi-CG, the vector case being
    ``M ⊗ I`` so every component rides one solve.

    The test functions are tabulated on the host, at the fixed reference quadrature points. The old field
    has to be read at the **located** points, which are tracers, so those go through
    :func:`_lagrange_monomial_coeffs` instead. One basis, two evaluation routes, only because one input is
    static and the other is not -- and both are built from the single ``_lagrange_basix`` element, so they
    cannot drift apart.

    ``Ω_new ⊄ Ω_old`` where a boundary moves outward: such quadrature points clamp to the nearest simplex
    exactly as the pointwise route does, and conservation then holds against that clamped extension rather
    than the true integral. The returned ``escaped`` flag reports it.

    Returns ``(u_new, escaped)``.
    """
    import jax
    import jax.numpy as jnp
    from basix import CellType, make_quadrature

    cells_j = jnp.asarray(cells)
    n_cells = cells.shape[0]
    n_fields = len(off) - 1
    orders = [1] * n_fields if orders is None else [int(o) for o in orders]
    vecs = [1] * n_fields if vecs is None else [int(v) for v in vecs]
    cells_f = [cells] * n_fields if cells_f is None else [np.asarray(c) for c in cells_f]

    # The mass ∫φᵢφⱼ is degree 2k and MUST be integrated exactly -- under-integrate it and ``M`` is not
    # the mass matrix, so the solve is not a projection at all. One rule serves every field (a
    # higher-degree rule is merely wasted on a lower-order one). The load vector cannot be exact at any
    # degree, because its integrand has kinks; 2k is what makes the operator right, not the data.
    if qdeg is None:
        qdeg = max(3, 2 * max(orders))
    qp, qw = make_quadrature(CellType.triangle if dim == 2 else CellType.tetrahedron, int(qdeg))
    qp, qw = np.asarray(qp, dtype=np.float64), np.asarray(qw, dtype=np.float64)
    qp_j, qw_j = jnp.asarray(qp, dtype=X_new.dtype), jnp.asarray(qw, dtype=X_new.dtype)

    # physical quadrature points on the NEW mesh: affine in the moved vertices. The GEOMETRY is P1
    # whatever the field order -- a moved simplex stays straight-sided -- so this is the same map for
    # every field, and only the basis tabulated on it changes.
    v_new = X_new[cells_j]  # (n_cells, n_loc, dim)
    J_new = jnp.stack([v_new[:, i + 1] - v_new[:, 0] for i in range(dim)], axis=2)  # columns are edges
    detJ = jnp.abs(small_det(J_new))  # (n_cells,)
    # x(q) = v0 + sum_d xi_d * edge_d. `J_new[c, :, d]` IS edge d (columns are edges), so the contraction
    # runs over J's LAST axis -- the batched form of the assembler's `verts[0] + qp @ J.T`.
    xq = v_new[:, 0][:, None, :] + jnp.einsum("qd,ced->cqe", qp_j, J_new)  # (n_cells, nq, dim)

    # Locate every new quadrature point in the OLD mesh. Done ONCE and shared by every field: the point
    # set is the field-independent geometry, and only what is evaluated there differs.
    cand, cmask = _cell_patch_cells(np.asarray(cells), X_new.shape[0])
    _idx, w, esc, src_cell = _locate_in_one_ring_jax(
        X_old,
        cells,
        np.repeat(cand, qp.shape[0], axis=0),
        np.repeat(cmask, qp.shape[0], axis=0),
        xq.reshape(-1, dim),
    )
    w = jnp.asarray(w, dtype=X_new.dtype)
    # the located point's REFERENCE coordinates in its old cell: barycentric lambda_1..lambda_d, which is
    # exactly the chart `_tabulate_lagrange_at` / `_lagrange_monomial_coeffs` are written on
    xi_src = w[:, 1:]

    if tol is None:
        tol = max(1e-13, 100.0 * float(jnp.finfo(X_new.dtype).eps))

    outs = []
    for f in range(n_fields):
        k, vec, cf = orders[f], vecs[f], jnp.asarray(cells_f[f])
        n_nodes = (off[f + 1] - off[f]) // vec
        phi_q = jnp.asarray(_tabulate_lagrange_at(dim, k, qp), dtype=X_new.dtype)  # (nq, n_dof) -- host

        # The TEST functions sit at fixed reference quadrature points, so basix tabulates them on the
        # host. The OLD field must be read at the LOCATED points, which are traced, so those go through
        # the polynomial form. Same basis, two evaluation routes only because one input is static and the
        # other is not -- both come from the one `_lagrange_basix` builder, so they cannot disagree.
        exps, coef = _lagrange_monomial_coeffs(dim, k)
        phi_src = _eval_lagrange_traced(xi_src, exps, coef)  # (n_cells*nq, n_dof)

        blk = u[off[f] : off[f + 1]].reshape(n_nodes, vec)  # node-major: node*vec + comp
        # u_old at every new quadrature point, all components at once
        uq = jnp.einsum("pn,pnv->pv", phi_src, blk[cf[src_cell]]).reshape(n_cells, -1, vec)

        # Mass on the NEW mesh from the SAME rule as the load vector -- not a closed form. Two
        # computations of one integral disagree at round-off, and that difference IS the answer when the
        # meshes coincide: `b - M u_old` must be exactly zero there. With two routes it was ~1e-7 in
        # float32 and a still mesh drifted instead of transferring untouched.
        m_loc = jnp.einsum("q,c,qi,qj->cij", qw_j, detJ, phi_q, phi_q)
        # b_i = sum_c sum_q w_q |det J_c| u_old(xq) phi_i(qp_q)
        b_c = jnp.einsum("q,c,cqv,qi->civ", qw_j, detJ, uq, phi_q)
        b = jax.ops.segment_sum(b_c.reshape(-1, vec), cf.reshape(-1), num_segments=n_nodes)
        sol = _mass_cg(m_loc, cf, n_nodes, b, x0=blk, tol=tol, maxiter=maxiter)
        outs.append(sol.reshape(-1))
    return jnp.concatenate(outs), esc.reshape(n_cells, -1)


def transfer_solution(
    source_domain: Any, values: Any, target_domain: Any, *, fill: Any = "nearest", tol: float = 1e-9, k: int = 32
):
    r"""Transfer a nodal field from one simplicial mesh to another by piecewise-linear (barycentric)
    interpolation -- the mesh-to-mesh **solution transfer** an adaptive / moving-mesh time loop needs
    to carry state across a remesh (:func:`remesh_with_mmg`).

    For each vertex :math:`x` of ``target_domain`` the containing simplex of ``source_domain`` is
    located and the field evaluated from its barycentric coordinates
    :math:`u_\text{new}(x) = \sum_i \lambda_i(x)\,\text{values}[c_i]`. This is **exact for a P1 field**
    (and for any affine field, to machine precision); for a higher-order source it is the P1 (linear)
    interpolant sampled at the target vertices -- first-order accurate, *not* the full basis.

    Scope: 2-D triangle / 3-D tet meshes. ``values`` may be scalar ``(n_src,)``, vector ``(n_src, c)``,
    or any ``(n_src, ...)`` -- stack several fields on the trailing axis to transfer them in one
    location pass. The point location runs on the **host** (NumPy + a SciPy ``cKDTree`` over cell
    centroids -- a structural step with no gradient); the interpolation **apply is pure JAX**, so
    gradients flow through ``values`` (a field parameter carried across a remesh in an inverse loop
    stays differentiable).

    Args:
        source_domain, target_domain: Meshed 2-D/3-D ``jno`` domains (``.mesh.points`` + triangle/tetra
            ``cells_dict``).
        values: Nodal field on ``source_domain``'s **vertices**: leading axis ``n_src ==
            n_source_vertices``.
        fill: How to treat target vertices that fall outside the source mesh (numerically, or genuinely
            non-overlapping domains): ``"nearest"`` (default) projects onto the nearest source simplex;
            ``"error"`` raises, naming the count; a float substitutes that constant there. A remesh of
            the same domain preserves the boundary, so outside points are rare and ``"nearest"`` is
            safe; ``"error"`` is the strict check for a genuinely mismatched target.
        tol: Barycentric inside-tolerance (a point on a shared face/edge belongs to every incident cell,
            which all agree on the value).
        k: Candidate cells tested per query point (nearest centroids). Raise for strongly anisotropic
            meshes where the containing cell's centroid may not be among the ``k`` nearest.

    Returns:
        The field on ``target_domain``'s vertices, shape ``(n_target_vertices, ...)`` and the dtype of
        ``values`` (complex is preserved).

    Note:
        A shape/nodes mismatch (``values`` not aligned with the source vertices) or a dimension mismatch
        raises rather than silently mis-transferring. Reference: barycentric interpolation over a
        simplicial complex; KD-tree candidate location is the standard scattered-mesh interpolation route.
    """
    import jax.numpy as jnp

    dim = int(source_domain.dimension)
    if dim not in (1, 2, 3):
        raise NotImplementedError(f"transfer_solution supports 1D line and 2D/3D simplicial meshes; got {dim}.")
    if int(target_domain.dimension) != dim:
        raise ValueError(f"source ({dim}D) and target ({int(target_domain.dimension)}D) mesh dimensions differ.")
    if fill not in ("nearest", "error") and not isinstance(fill, (int, float)):
        raise ValueError(f"fill must be 'nearest', 'error', or a numeric constant; got {fill!r}.")

    # An interval IS a 1-simplex, so the barycentric location core below is dimension-agnostic: in 1D
    # the "barycentric weights" are just the two linear hat values, which is exactly P1 interpolation.
    key = {1: "line", 2: "triangle"}.get(dim, "tetra")
    src_pts = np.asarray(source_domain.mesh.points)[:, :dim].astype(np.float64)
    src_cells = np.asarray(source_domain.mesh.cells_dict[key]).astype(np.int64)
    qpts = np.asarray(target_domain.mesh.points)[:, :dim].astype(np.float64)

    vals = jnp.asarray(values)
    if vals.shape[0] != src_pts.shape[0]:
        raise ValueError(
            f"transfer_solution: values has {vals.shape[0]} rows but the source mesh has "
            f"{src_pts.shape[0]} vertices — it takes a P1 (vertex) nodal field aligned with source_domain."
        )

    idx, weights, inside = _locate_barycentric(src_pts, src_cells, qpts, tol=tol, k=k)  # host
    n_out = int((~inside).sum())
    if n_out and fill == "error":
        raise ValueError(
            f"transfer_solution: {n_out}/{len(qpts)} target vertices fall outside the source mesh. "
            "Pass fill='nearest' to project them onto the nearest source simplex, or fill=<float>."
        )

    rdtype = vals.real.dtype  # keep float32 float32 / complex complex; barycentric weights are real
    out = jnp.einsum("qk,qk...->q...", jnp.asarray(weights, dtype=rdtype), vals[jnp.asarray(idx)])
    if isinstance(fill, (int, float)) and n_out:
        keep = jnp.asarray(inside).reshape((-1,) + (1,) * (out.ndim - 1))
        out = jnp.where(keep, out, jnp.asarray(fill, dtype=vals.dtype))
    return out


def _tabulate_lagrange_at(dim: int, order: int, xi: np.ndarray) -> np.ndarray:
    """The Lagrange P{order} simplex basis tabulated at reference coordinates ``xi`` ``(Q, dim)`` ->
    ``(Q, n_dof)``. Uses the SAME :func:`fem_lagrange._lagrange_basix` builder as the assembler, so the
    returned columns are in the element's DOF order and line up with the recorded P{order} cell
    connectivity. ``order == 1`` is ordinary linear (barycentric) interpolation. Host/basix."""
    from basix import CellType

    from .fem_lagrange import _lagrange_basix

    cell = {1: CellType.interval, 2: CellType.triangle}.get(int(dim), CellType.tetrahedron)
    tab = _lagrange_basix(cell, int(order)).tabulate(0, np.asarray(xi, dtype=np.float64))
    return np.asarray(tab[0, :, :, 0])  # (Q, n_dof): basis values (0th-derivative block, scalar value)


def _lagrange_monomial_coeffs(dim: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    r"""``(exponents, C)`` for evaluating the P{order} simplex basis at **traced** reference coordinates.

    :func:`_tabulate_lagrange_at` goes through basix, which is host-only, so it cannot be called on a
    reference coordinate that is itself a tracer -- which is exactly what the moving-mesh transfer has,
    since the point it must evaluate the old field at is located inside the scan. The basis is a
    polynomial, so its coefficients can be found once on the host and the polynomial evaluated in-trace:

    .. math:: \varphi_j(\xi) = \sum_m \xi^{e_m}\, C_{mj}

    ``C`` is the inverse of the Vandermonde of the monomials at the element's own nodal points, which is
    where this is well conditioned rather than merely correct: Lagrange nodes satisfy
    :math:`\varphi_j(\text{node}_s) = \delta_{sj}`, so the tabulated right-hand side is the identity and
    ``C = A^{-1}`` exactly. The monomial count :math:`\binom{k+d}{d}` equals the Lagrange DOF count, so
    ``A`` is square.

    Nodes and DOF order come from the same :func:`fem_lagrange._lagrange_basix` builder the assembler
    uses, so the columns line up with the recorded P{order} connectivity -- the property that lets the
    result be contracted against a cell's DOFs directly.
    """
    from basix import CellType

    from .fem_lagrange import _lagrange_basix

    cell = {1: CellType.interval, 2: CellType.triangle}.get(int(dim), CellType.tetrahedron)
    nodes = np.asarray(_lagrange_basix(cell, int(order)).points, dtype=np.float64)  # (n_dof, dim)

    exps = np.array(
        [e for e in itertools.product(range(int(order) + 1), repeat=int(dim)) if sum(e) <= int(order)],
        dtype=np.int64,
    )
    if exps.shape[0] != nodes.shape[0]:  # a Lagrange simplex is unisolvent on exactly this monomial set
        raise AssertionError(f"P{order} on a {dim}-simplex: {nodes.shape[0]} nodes vs {exps.shape[0]} monomials.")
    A = np.prod(nodes[:, None, :] ** exps[None, :, :], axis=2)  # (n_dof, n_mon)
    return exps, np.linalg.inv(A)


def _eval_lagrange_traced(xi, exps, coeffs):
    """P{order} basis values at traced reference coordinates ``xi`` ``(..., dim)`` -> ``(..., n_dof)``.

    The in-trace half of :func:`_lagrange_monomial_coeffs`.

    The monomials are built from **cumulative products**, never from ``xi ** e``. ``xi ** 0`` has the
    right *value* (1) everywhere, but its derivative is taken by the general power rule as
    ``0 · xi**(-1)``, which is ``0 · inf = NaN`` at ``xi == 0`` -- and a reference coordinate is exactly
    zero whenever a quadrature point lands on a cell edge, which some rules do. The value is unaffected,
    so this shows up only under differentiation: it put NaNs in ``d(march)/dX₀`` while every forward test
    stayed green. Repeated multiplication has the same value and is differentiable everywhere."""
    import jax.numpy as jnp

    exps = np.asarray(exps, dtype=np.int64)
    dim, max_e = exps.shape[1], int(exps.max(initial=0))
    pows = [jnp.ones_like(xi)]  # pows[k][..., a] == xi[..., a] ** k
    for _ in range(max_e):
        pows.append(pows[-1] * xi)
    stack = jnp.stack(pows, axis=0)  # (max_e + 1, ..., dim)

    mon = jnp.ones(xi.shape[:-1] + (exps.shape[0],), dtype=xi.dtype)
    for a in range(dim):
        mon = mon * jnp.moveaxis(stack[..., a], 0, -1)[..., exps[:, a]]
    return mon @ jnp.asarray(coeffs, dtype=xi.dtype)


def _eval_fe_fields_at_points(
    src_pts_p1: np.ndarray,
    src_cells_p1: np.ndarray,
    src_state: Any,
    src_offsets: Any,
    src_orders: Any,
    src_cells_f: Any,
    field_vecs: Any,
    query_pts: Any,
    *,
    dim: int,
    tol: float = 1e-9,
    k: int = 32,
    fill: Any = "nearest",
) -> list:
    """Evaluate an OLD finite-element solution at NEW per-field DOF coordinates -- the basis-aware,
    value-shape-aware generalisation of :func:`transfer_solution`, used to carry state across a remesh
    for vector / higher-order (P2) / mixed (Taylor-Hood) fields.

    For each field ``i``: locate its NEW sample points ``query_pts[i]`` ``(Q_i, dim)`` in the OLD **P1
    base** mesh (:func:`_locate_in_cells` -> containing cell + reference coords), tabulate the OLD
    element's P{``src_orders[i]``} basis there, and contract with that cell's OLD DOFs -- for all
    ``field_vecs[i]`` components at once (node-major ``node*vec + comp`` layout, matching the assembler).
    Returns a list of ``(Q_i, vec_i)`` arrays; ``reshape(-1)`` restores each field's flat block. Point
    location is host; the interpolation apply stays differentiable in ``src_state`` (like
    :func:`transfer_solution`). Points outside the old mesh use the nearest-simplex projection (``fill``
    default 'nearest', first-order); a numeric ``fill`` substitutes a constant there instead."""
    import jax.numpy as jnp

    state = jnp.asarray(src_state).reshape(-1)
    rdtype = state.real.dtype
    off = [int(x) for x in src_offsets]
    out = []
    for i in range(len(off) - 1):
        vec_i = int(field_vecs[i])
        blk = state[off[i] : off[i + 1]].reshape(-1, vec_i)  # (n_nodes_i, vec_i)
        cell_idx, weights, ref, inside = _locate_in_cells(src_pts_p1, src_cells_p1, np.asarray(query_pts[i]), tol=tol, k=k)
        phi = _tabulate_lagrange_at(dim, int(src_orders[i]), ref)  # (Q_i, n_dof_i) at ref coords
        cells_i = np.asarray(src_cells_f[i])[cell_idx]  # (Q_i, n_dof_i): the old DOF ids of the containing cell
        vals = jnp.einsum("qn,qnc->qc", jnp.asarray(phi, dtype=rdtype), blk[jnp.asarray(cells_i)])  # (Q_i, vec_i)
        if isinstance(fill, (int, float)) and bool((~inside).any()):
            vals = jnp.where(jnp.asarray(inside)[:, None], vals, jnp.asarray(fill, dtype=state.dtype))
        out.append(vals)
    return out


# ---------------------------------------------------------------------------
# Error estimation -- Zienkiewicz-Zhu recovery indicator (scalar P1)
# ---------------------------------------------------------------------------
def zz_error_indicators(domain: Any, u_vertex: np.ndarray) -> tuple[np.ndarray, float]:
    """Zienkiewicz-Zhu recovery-based per-element error indicators for a P1 field.

    The raw FEM gradient is elementwise-constant and discontinuous across element
    boundaries.  ZZ recovers a smoother (continuous, superconvergent) gradient
    ``g*`` by area-weighted averaging of the incident element gradients at each
    vertex; the elementwise gap ``|g* - grad u_h|`` is the error indicator.

    Args:
        domain: A meshed domain whose P1 gradient geometry is read via
            :func:`jno._fem._fe_element_gradient_data`.
        u_vertex: ``(n_vertices,)`` nodal values of a SCALAR field, or ``(n_vertices, vec)`` for a
            VECTOR field (one column per component). Values may be complex (Helmholtz).

    Returns:
        (eta, global_estimate): ``eta`` is ``(n_cells,)`` non-negative indicators; ``global_estimate``
            is ``sqrt(sum eta**2)``, an estimate of the global energy-norm error.
        For a vector field the ZZ energy-norm error generalises to the **sum over components** of the
        per-component recovered-gradient gaps (the Frobenius norm of the recovered gradient-*tensor*
            gap), so
        one scalar indicator per cell still drives refinement.
        Reference: Zienkiewicz & Zhu (1987), IJNME 24, 337-357.
    """
    u = np.asarray(u_vertex)
    comps = [u[:, c] for c in range(u.shape[1])] if (u.ndim == 2 and u.shape[1] > 1) else [u.reshape(-1)]

    # The gap ``|g* - grad u_h|^2`` INTEGRATED over each cell, summed over the field's components. For a
    # COMPLEX component the gap is complex and the energy-norm uses its modulus (exact for reals since
    # ``|x|^2 == x^2``), so one indicator drives real, complex and vector fields alike.
    #
    # This used to be a one-point centroid rule, which is exact on a simplex -- ``grad u_h`` is constant
    # there -- and WRONG on a tensor-product cell in a way that hides itself. A Q1 gradient sampled at the
    # cell centre is superconvergent, and so is the recovered field there, so the centroid gap compares two
    # O(h^2)-accurate quantities and misses the O(h) variation of ``grad u_h`` across the rest of the cell.
    # Measured on -Delta u = f with u = sin(pi x) sin(pi y): the estimate then fell at rate 2 while the true
    # energy error fell at rate 1, so the effectivity index DECAYED (0.81 -> 0.53 -> 0.35 over n = 8, 16, 32)
    # instead of holding. An indicator that shrinks faster than the error still runs, still returns
    # plausible numbers, and marks the wrong cells.
    eta2 = None
    for uc in comps:
        g_star, _g_cell, _area, _cells = _recover_nodal_gradient(domain, uc)
        e = _integrated_gradient_gap(domain, np.asarray(uc).reshape(-1), g_star)
        eta2 = e if eta2 is None else eta2 + e
    eta = np.sqrt(np.maximum(eta2, 0.0))
    return eta, float(np.sqrt(eta2.sum()))


def _integrate_nodal_per_cell(domain: Any, g_nodal: np.ndarray) -> np.ndarray:
    r"""``(n_cells,)`` of ``\int_K g``, for a P1/Q1 nodal field ``g``, by the cell's own quadrature.

    The companion of :func:`_integrated_gradient_gap` and cell-generic for the same reason: the basis is
    tabulated for whatever cell the mesh carries, so triangles, tets, quadrilaterals and hexahedra all
    go through it unchanged.
    """
    from .fem_lagrange import lagrange_on
    from .fem_native import _basix_ordered, mesh_cell_type

    dim = int(domain.dimension)
    cell_type = mesh_cell_type(domain, dim)
    spec = lagrange_on(cell_type, 1, quad_degree=3)
    cells = _basix_ordered(np.asarray(domain.mesh.cells_dict[cell_type]), cell_type).astype(np.int64)
    X = np.asarray(domain.mesh.points)[:, :dim].astype(np.float64)[cells]
    N = np.asarray(spec.ref_values)[:, :, 0]  # (Q, A)
    dN = np.asarray(spec.ref_grads)[:, :, 0, :]  # (Q, A, T)
    detJ = np.abs(np.linalg.det(np.einsum("cai,qak->cqik", X, dN)))  # (C, Q)
    gq = np.einsum("qa,ca->cq", N, np.asarray(g_nodal).reshape(-1)[cells])
    return np.einsum("cq,cq,q->c", gq, detJ, np.asarray(spec.quad_weights))


def _criterion_weak_terms(fem: Any, criterion: Any, field: int = 0):
    """``(criterion_term, mass_term)`` -- the criterion as an assemblable **weak term**, plus the lumped
    mass term that normalises it, both carrying the same test function.

    A refinement criterion is a field, not an equation -- ``phi * (1 - phi)`` for a phase-field
    interface, ``|grad u|`` for a shock -- so requiring the user to append ``* v`` would be noise. But
    :meth:`FEM.eval` assembles weak terms and refuses anything without a test function, so one is
    supplied here.

    It has to be the FEM's **own** test symbol: a fresh ``domain.fem_symbols()`` creates a DIFFERENT
    field, and the assembler then rejects the term for carrying a test field it does not know
    ("each volume weak-form term must contain exactly one test field"). So the symbol is recovered by
    walking this FEM's own terms, and ``field`` selects it on a multifield problem (the same index
    :attr:`AdaptSpec.metric_field` uses elsewhere).

    The region likewise comes from the criterion's own coordinates -- recovered through
    ``_jno_region_tag``, because ``jno.fem`` retags coordinates to the quadrature pool
    (``"fem_gauss"``) at build time and the raw tag no longer names a region.
    """
    from jno._fem import _retag_coords_for_quadrature

    from ...trace import Placeholder, TestFunction, Variable, _iter_placeholder_children
    from .solver_helper import contains_node_type

    _retag_coords_for_quadrature_early = _retag_coords_for_quadrature

    node = getattr(criterion, "expr", criterion)

    def _walk(root, want):
        seen: set = set()
        out: list = []

        def visit(n):
            if not isinstance(n, Placeholder) or id(n) in seen:
                return
            seen.add(id(n))
            if isinstance(n, want):
                out.append(n)
            for kind, _attr, val in _iter_placeholder_children(n):
                for c in val if kind == "list" else (val,):
                    visit(c)

        visit(root)
        return out

    tests: list = []
    for t in list(getattr(fem, "_constraints", None) or []):
        for tf in _walk(getattr(t, "expr", t), TestFunction):
            if not any(tf.field_key == e.field_key for e in tests):
                tests.append(tf)
    if not tests:
        raise ValueError(
            "adapt(criterion=...): could not find this problem's test function, so the criterion cannot "
            "be assembled. Pass a criterion that already carries the test function (`expr * v`)."
        )
    if not 0 <= int(field) < len(tests):
        raise ValueError(f"adapt(criterion=...): metric_field={field} but this problem has {len(tests)} field(s).")

    _bregions = getattr(fem.domain, "_boundary_regions", {}) or {}

    def _region_tags(root) -> list:
        found: list = []
        for var in _walk(root, Variable):
            tg = getattr(var, "tag", None)
            if isinstance(tg, str) and (tg == "fem_gauss" or tg.startswith("gauss_")):
                tg = getattr(var, "_jno_region_tag", tg)  # the recovery `_region_and_support` does
            # An outward-normal Variable `n_<region>` belongs to ITS region rather than naming a second
            # one -- the same rule `_region_and_support` applies. Without it a surface objective that
            # uses the normal (`(u.n)^2`, the free-surface case) resolves to `['top', 'n_top']` and is
            # rejected as spanning two regions.
            if isinstance(tg, str) and tg.startswith("n_") and tg[2:] in _bregions:
                tg = tg[2:]
            # `cell_size` (and a contact gap) are spatial Variables that name no region -- they are
            # geometry symbols from the domain context. Counting them made a criterion using
            # `dom.cell_size` resolve to a region literally called 'cell_size'.
            if isinstance(tg, str) and (tg in ("cell_size", "cell_metric") or tg.startswith(("gap_", "slide_"))):
                continue
            # The TIME variable of a transient form is not a region either: a criterion that falls back to
            # the form's own terms found `ti` beside `xi, yi` and was refused as spanning
            # ['__time__', 'interior'] -- which made every transient criterion unusable.
            if getattr(var, "axis", None) == "temporal" or tg == "__time__":
                continue
            if isinstance(tg, str) and tg not in found:
                found.append(tg)
        return found

    tags = _region_tags(node)
    if not tags:
        # A criterion can legitimately carry no coordinates of its own: `ui * (1 - ui)` -- a phase-field
        # interface indicator -- references only the bound trial function, and a plain bound field does
        # not expose its coordinates the way a derivative (`ui.x`) does. Fall back to the region the
        # FORM integrates over, which is the only region a volume criterion could mean anyway.
        for t in list(getattr(fem, "_constraints", None) or []):
            tags = _region_tags(getattr(t, "expr", t))
            if tags:
                break
    if not tags:
        raise ValueError(
            "adapt(criterion=...): neither the criterion nor this problem's terms carry coordinates, so "
            "the region to integrate over is undetermined. Build the criterion from "
            "`domain.variable(region, split=True)` coordinates, as a weak term is."
        )
    if len(tags) > 1:
        raise ValueError(f"adapt(criterion=...): the criterion spans more than one region {tags}; use one.")

    dim = int(fem.domain.dimension)

    # Bind the test function to the coordinate OBJECTS already in play, not to freshly fetched ones.
    # A criterion referencing a bound field (`ui * (1 - ui)`) carries the form's retagged coordinates
    # inside it, and mixing those with fresh ones raises "coord binding conflict for 'x': cannot combine
    # two named views that map 'x' to different Variables". Ordered by `dim[0]`, the axis index.
    def _var_region(var) -> str:
        """The region a coordinate Variable belongs to, after the quadrature retag."""
        tg = getattr(var, "tag", None)
        if isinstance(tg, str) and (tg == "fem_gauss" or tg.startswith("gauss_")):
            # `_jno_region_tag` is the recorded original; when it is absent the region is still
            # recoverable from the pool name itself (`gauss_<region>`).
            tg = getattr(var, "_jno_region_tag", None) or (tg[6:] if tg.startswith("gauss_") else tg)
        return tg if isinstance(tg, str) else ""

    seen_axis: dict = {}
    # Coordinates must come from the region resolved above, and ONLY from it. Taking whatever spatial
    # Variables the walk happens to reach mixes regions -- axis 0 from the form's interior coordinates,
    # axis 1 from the criterion's own -- and binding the test function to that mixture raises "coord
    # binding conflict for 'x'". Outward normals (`n_<region>`) and the element-size symbol are spatial
    # but are not quadrature coordinates, so they are skipped here exactly as
    # `_retag_coords_for_quadrature` skips them.
    for root in [node] + [getattr(t, "expr", t) for t in list(getattr(fem, "_constraints", None) or [])]:
        for var in _walk(root, Variable):
            if getattr(var, "axis", None) != "spatial" or _var_region(var) != tags[0]:
                continue
            _tg = getattr(var, "tag", None)
            if isinstance(_tg, str) and (_tg in ("cell_size", "cell_metric") or _tg.startswith(("n_", "gap_", "slide_"))):
                continue
            seen_axis.setdefault(int(getattr(var, "dim", [0])[0]), var)
        if len(seen_axis) >= dim:
            break
    if len(seen_axis) < dim:
        # A BOUND view absorbs its coordinates: `u.bind(x=xs, y=ys)` stores them in the view's
        # `_coord_vars` rather than leaving them in the expression tree, so the walk above finds none
        # (a free-surface objective typically exposes only the normals). They must be recovered rather
        # than re-fetched: `domain.variable(...)` mints NEW Variable objects every call, and combining
        # one of those with the criterion's own raises "coord binding conflict" even when both carry
        # the same tag -- the check is on identity, not on the name.
        for n in _walk(node, Placeholder):
            for val in list(getattr(n, "__dict__", {}).values()):
                cv = getattr(val, "_coord_vars", None)
                if not isinstance(cv, dict):
                    continue
                for var in cv.values():
                    if isinstance(var, Variable) and _var_region(var) == tags[0]:
                        seen_axis.setdefault(int(getattr(var, "dim", [0])[0]), var)
            if len(seen_axis) >= dim:
                break
    if len(seen_axis) >= dim:
        coords = [seen_axis[a] for a in sorted(seen_axis)][:dim]
    else:  # nothing carries coordinates (a criterion of pure constants): fall back to the region's own
        coords = list(fem.domain.variable(tags[0], split=True))[:dim]
    # A VECTOR field's test function must be reduced to ONE COMPONENT before the criterion is hung on
    # it. The assembler only ever meets a vector test componentwise -- every form writes `t[0].x`,
    # `t[1]`, never a bare `t` -- so `criterion * t` hands it a vector-valued integrand and it dies
    # deep in the quadrature reduction with a bare shape mismatch of exactly `vec`
    # ("input type=float64[2208] and requested type=float64[1104]"), naming neither the criterion nor
    # the field. Component 0 is not a choice of direction: each component of a vector Lagrange field is
    # carried by the SAME scalar nodal basis, so `int g phi_i / int phi_i` on component 0 is the exact
    # scalar nodal projection of `g`, and `_criterion_nodal`'s per-node norm then reads it back
    # untouched (the other components are structurally zero in both the numerator and the mass).
    test_bound = tests[int(field)](*coords)
    # Retag the TEST function's coordinates before combining it with the criterion, not after. When the
    # criterion exposes no free coordinates of its own -- a bound view absorbs them, which is what
    # `u.bind(x=..., y=...)` does -- `coords` are freshly fetched from the domain and still carry the
    # raw region tag, while the criterion's own were retagged to the quadrature pool at build time.
    # Multiplying the two then raises "coord binding conflict for 'x'" between `top` and `gauss_top`:
    # the same region under two names. Retagging first puts both on the pool. Mutates the coordinate
    # Variables in place, so it fixes `test_bound` itself, and is idempotent on already-retagged ones.
    _support = "boundary" if str(tags[0]) in (getattr(fem.domain, "_boundary_regions", {}) or {}) else "volume"
    _retag_coords_for_quadrature_early(test_bound, _support, tags[0])
    node = getattr(criterion, "expr", criterion)
    # The MASS term is built from the same test function and coordinates rather than from the criterion,
    # so that an already-weak criterion does not produce `1 + 0*(g*v)` -- a sum of a test-free and a
    # test-carrying part, which the assembler rejects as "must contain exactly one test field".
    if contains_node_type(node, TestFunction):
        crit_term = criterion  # already a weak term: do not bind a second test function onto it
    else:
        try:
            crit_term = criterion * test_bound
        except ValueError as e:
            if "coord binding conflict" not in str(e):
                raise
            # The auto-bound test function and the criterion reached the same region through DIFFERENT
            # coordinate objects, and the binder compares identity rather than tag. Reachable when the
            # criterion is built from a bound view (`u.bind(x=xs, y=ys)`), which absorbs its coordinates
            # so they cannot be recovered from the expression. The user already holds a test function
            # bound to those very coordinates, so say so instead of surfacing a trace-level error.
            raise ValueError(
                "adapt(criterion=/objective=): could not bind this problem's test function to region "
                f"{tags[0]!r}, because the expression reaches it through coordinates that a bound view "
                "has absorbed. Carry the test function yourself -- multiply by the one you already bound "
                "to that region, e.g. `objective=<expr> * v_r[0]` where `v_r = v.bind(x=xr, y=yr)`. "
                f"Original error: {e}"
            ) from e
    mass_term = 1.0 * test_bound

    # A VECTOR field's test function has to be reduced to ONE COMPONENT: the assembler only ever meets
    # a vector test componentwise -- every form writes `t[0].x`, `t[1]`, never a bare `t` -- so a
    # vector-valued integrand dies in the quadrature reduction with a bare shape mismatch of exactly
    # `vec` ("input type=float64[2208] and requested type=float64[1104]"), naming nothing useful.
    #
    # The reduction is taken on the PRODUCT rather than on the test function, and the order is the
    # whole trick: indexing a bound view copies its coordinate Variables, and the binder compares
    # identity rather than tag, so reducing first makes the multiply raise "coord binding conflict for
    # 'x'" between two Variables that both read `gauss_top`. Multiplying first keeps every coordinate
    # object shared, and `(g * t)[0]` is the same expression as `g * t[0]` either way.
    #
    # Component 0 is not a choice of direction: each component of a vector Lagrange field rides the
    # SAME scalar nodal basis, so `int g phi_i / int phi_i` on component 0 is the exact scalar nodal
    # projection of `g`, and `_criterion_nodal`'s per-node norm reads it back untouched (the other
    # components are structurally zero in both the numerator and the mass). A criterion that CARRIES
    # its own test function is left alone -- the user chose that spelling, components included.
    if _field_vec(fem, int(field))[1] > 1:
        mass_term = mass_term[0]
        if not contains_node_type(node, TestFunction):
            crit_term = crit_term[0]

    # Point the coordinates at the quadrature pool, exactly as `jno.fem` does to a form's coordinates at
    # build time. Without it a criterion built from FRESHLY fetched coordinates samples the mesh pool
    # while assembly wants quadrature points, and the mismatch surfaces as a bare broadcasting error
    # ("input type=float32[173484] and requested type=float32[948]") naming neither the criterion nor
    # the coordinates. Idempotent on coordinates the form already retagged.
    # A criterion on a BOUNDARY region integrates over facets, and the quadrature pool it must bind to
    # is that region's own (`gauss_<tag>`), not the volume pool -- retagging a surface term as "volume"
    # points it at the wrong points and the mismatch surfaces as a bare broadcasting error. The support
    # is decided by whether the single region resolved above is a tagged boundary region.
    for t in (crit_term, mass_term):
        _retag_coords_for_quadrature(t, _support, tags[0])
    return crit_term, mass_term


def _resolve_criterion(criterion: Any, dom: Any) -> Any:
    """A criterion may be given as ``f(domain) -> criterion``, rebuilt against the CURRENT mesh.

    A geometry node (``cell_aspect()``) captures the cell table when it is constructed, so a single
    node cannot survive refinement -- it keeps answering for the mesh it was born on. A field criterion
    has no such problem (its symbols re-resolve at assembly), so the callable form is only *needed* for
    geometry, but it is accepted for both so one spelling covers every case.
    """
    # `callable()` alone is not the test: a trace node IS callable -- that is how a symbol is bound to
    # coordinates -- so calling one here handed it the DOMAIN as a coordinate and the assembler then
    # refused a weak form containing a `domain` node. Only a genuine Python callable that is not part
    # of the expression language is a criterion FACTORY.
    from ...trace import Placeholder

    out = criterion(dom) if callable(criterion) and not isinstance(criterion, Placeholder) else criterion
    _refuse_comparison_criterion(out)
    return out


def _refuse_comparison_criterion(criterion: Any) -> None:
    """A bare comparison (``q > 6.0``) is a valid trace node, and the wrong thing to mark on.

    It records WHICH cells are bad and not by how much, so marking would rank a set of equal
    ``True``s and Dörfler would take a *fraction* of the cells that break the condition -- quietly
    leaving the rest. Caught structurally rather than by evaluating, because the comparison node fails
    to evaluate for an unrelated reason first and the error would name neither the criterion nor this.
    """
    import jax.numpy as _jnp

    fn = getattr(getattr(criterion, "expr", criterion), "fn", None)
    if fn in (_jnp.greater, _jnp.less, _jnp.greater_equal, _jnp.less_equal, _jnp.equal, _jnp.not_equal):
        raise ValueError(
            "adapt(criterion=...): this criterion is a comparison, so it evaluates to booleans -- it "
            "says WHICH cells are bad but not by how much, and marking would then take a Dorfler "
            "fraction of them rather than all of them. Write it as a constraint instead: "
            "`jno.le(q, 6.0)` / `jno.ge(q, 6.0)`, whose signed margin says both."
        )


#: Per-cell mesh-geometry nodes (``domain.cell_*``). A criterion built from one of these is already
#: one value per cell and is EVALUATED; anything else is a field and is ASSEMBLED. Recognised by name
#: rather than by "carries no trial function", which was the first rule here and was wrong: a field
#: criterion need not reference the solution at all (`d._by_region({...})`, a coordinate expression, a
#: constant), and every one of those was misrouted into the geometry path and died evaluating a weak
#: form standalone.
_PER_CELL_NODES = ("cell_volume", "cell_angles", "cell_aspect")


def _criterion_is_geometric(criterion: Any) -> bool:
    """Is this criterion built from a per-CELL geometry node rather than being a field?

    Searched through the whole expression, not just its root, so a reduction or a rescaling of one
    (``1.0 / jno.np.min(d.cell_angles(), axis=1)``) is still recognised as per-cell.
    """
    from ...trace import Placeholder, _iter_placeholder_children

    seen: set = set()

    def visit(n) -> bool:
        if not isinstance(n, Placeholder) or id(n) in seen:
            return False
        seen.add(id(n))
        if getattr(n, "_name", None) in _PER_CELL_NODES:
            return True
        return any(
            visit(c) for kind, _attr, val in _iter_placeholder_children(n) for c in (val if kind == "list" else (val,))
        )

    return visit(getattr(criterion, "expr", criterion))


def _criterion_percell(fem: Any, node: Any) -> np.ndarray:
    """A geometry criterion's value per cell, ``(n_cells,)``.

    ``domain=`` is passed to BOTH the build and the evaluation on purpose: ``Crux.eval`` re-prepares
    the domain data when given one and reuses its cached copy when not, so a bare ``core.eval([expr])``
    answers on the mesh the core was built on rather than the mesh now (measured elsewhere in this
    file as 0.5 where the moved mesh gives 0.75). In an adaptive march that is always the wrong mesh.
    """
    from .fem_native import mesh_cell_type

    dom = fem.domain
    dim = int(dom.dimension)
    n_cells = int(np.asarray(dom.mesh.cells_dict[mesh_cell_type(dom, dim)]).shape[0])
    # `node.eval()` rather than a `jno.core(...).eval(...)`: a geometry node reads the mesh through
    # the vertices it captured, so there is no domain to sample and building a core for it warns
    # ("No domain Variable found in the constraints") on every single check. Same values (checked),
    # same cost, no per-round noise.
    vals = np.asarray(node.eval())
    if vals.dtype == bool:
        raise ValueError(
            "adapt(criterion=...): this criterion evaluates to booleans. A comparison (`q > 6.0`) "
            "records WHICH cells are bad but not by how much, and marking would then pick a Dorfler "
            "FRACTION of them rather than all of them. Write the condition as a constraint instead -- "
            "`jno.le(q, 6.0)` / `jno.ge(...)` -- whose signed margin says both."
        )
    vals = np.atleast_1d(vals)
    vals = vals.reshape(-1) if vals.ndim > 1 and vals.shape[0] == 1 else vals
    if vals.ndim > 1:
        raise ValueError(
            f"adapt(criterion=...): a geometry criterion must be one value per cell, {(n_cells,)}; this "
            f"one is {vals.shape}. A per-cell quantity with several components (`cell_angles()` is "
            "(n_cells, 3)) has to be reduced by you -- `jno.np.min(..., axis=1)` -- rather than by a "
            "guess here about which reduction was meant."
        )
    if vals.shape[0] != n_cells:
        raise ValueError(
            f"adapt(criterion=...): this geometry criterion answers for {vals.shape[0]} cells but the "
            f"mesh now has {n_cells}. It was built on an EARLIER mesh: a geometry node captures the "
            "cell table when it is constructed, so it goes stale the moment refinement changes the "
            "topology. Pass a callable instead -- `criterion=lambda d: jno.le(d.cell_aspect(), 6.0)` -- "
            "and it is rebuilt against the current mesh each round."
        )
    return vals


def _field_vec(fem: Any, field: int = 0) -> tuple:
    """``(n_nodes, vec)`` for one field: how many mesh nodes it has, and components per node."""
    offs = list(getattr(fem, "offsets", None) or [0, int(getattr(fem, "dofs", 0))])
    lo, hi = int(offs[field]), int(offs[field + 1])
    pts = getattr(fem, "field_points", None)
    n_nodes = int(np.asarray(pts[field]).shape[0]) if pts is not None else max(hi - lo, 1)
    return n_nodes, max(1, (hi - lo) // max(n_nodes, 1))


def _criterion_nodal(
    fem: Any, criterion: Any, u: np.ndarray, field: int = 0, stride: int = 1, t: float = 0.0
) -> np.ndarray:
    """A field criterion as a nodal array scaled like ``g`` itself, not like ``g x volume``.

    Also the quantity a NODE-based adaptivity wants unreduced: h-refinement collapses it to cells to
    decide which to split, `jno.solve.enrich` marks on it directly to decide which nodes carry covers.
    ``stride`` skips the padded slots of an enriched field, whose DOF nodes are the mesh nodes repeated.
    ``t`` is the time the criterion is read at: the remesh time on a transient march, 0 on a steady one.
    """
    weak, mass_term = _criterion_weak_terms(fem, criterion, field)
    num = np.asarray(fem._eval_at(weak, u, t)).reshape(-1)
    mass = np.asarray(fem._eval_at(mass_term, u, t)).reshape(-1)
    # The criterion is tested against FIELD `field`, so its contributions land on THAT block's DOFs.
    # Reading the first `n_vert` entries assumes the tested field starts at 0 -- true only for field 0.
    # With `metric_field=1` this read the untouched velocity rows: every indicator came back exactly
    # zero, nothing was marked, and the driver reported a clean run having refined nothing.
    #
    # A VECTOR field then needs reducing over its components by the per-node norm. Slicing the block
    # and taking its first `n_vert` entries walks an INTERLEAVED (node, component) layout instead, so
    # it mixes components together and stops at node n_vert/vec.
    offs = list(getattr(fem, "offsets", None) or [0, num.size])
    lo, hi = int(offs[field]), int(offs[field + 1])
    n_nodes, vec = _field_vec(fem, field)
    order = _criterion_field_order(fem, field)
    if order >= 2 and stride == 1:
        # `int g phi_i / int phi_i` is a projection only when every `int phi_i` is positive, which holds for P1
        # and FAILS from P2 on: a P2 vertex basis function integrates to ZERO on a triangle (negative on a
        # tetrahedron), so those rows came out as round-off / 1e-30 -- measured 4.6e11 to 2.5e13 for a
        # criterion 1 + x that lies in [1, 2], and the cells were marked on exactly those rows. Solve with the
        # CONSISTENT mass instead: the L2 projection the conservative transfer already uses (`_mass_cg`).
        d = fem.domain
        dim = int(d.dimension)
        key = {1: "line", 2: "triangle"}.get(dim, "tetra")
        X = np.asarray(d.mesh.points)[:, :dim].astype(np.float64)
        cells = np.asarray(d.mesh.cells_dict[key]).astype(np.int64)
        cf = np.asarray(_field_layout(fem)["cells_f"][field])
        rhs = np.asarray(num[lo:hi]).reshape(n_nodes, vec)
        proj = _mass_cg(
            _lagrange_cell_mass(X, cells, dim, order), cf, n_nodes, rhs, tol=1e-12, maxiter=max(200, 4 * n_nodes)
        )
        return np.linalg.norm(np.asarray(proj), axis=1)
    a = np.linalg.norm(num[lo:hi].reshape(n_nodes, vec), axis=1)
    b = np.linalg.norm(mass[lo:hi].reshape(n_nodes, vec), axis=1)
    g = np.nan_to_num(a / np.maximum(b, 1e-30), nan=0.0, posinf=0.0, neginf=0.0)
    return g[::stride] if stride > 1 else g


def _criterion_field_order(fem: Any, field: int) -> int:
    """Element order of ``field`` in a native nodal-Lagrange assembly, 1 when the problem does not record it
    (every other route keeps the lumped nodal projection, which is right for P1)."""
    orders = getattr(fem.domain, "_fem_native_field_orders", None)
    try:
        return int(orders[field]) if orders is not None else 1
    except (IndexError, TypeError, ValueError):
        return 1


def _criterion_margin(fem: Any, constraint: Any, u: np.ndarray, field: int = 0, t: float = 0.0) -> np.ndarray:
    """Per-cell **violation margin** of a ``jno.le``/``jno.ge`` criterion: ``> 0`` is a breach.

    ``Constraint`` normalises its residual to the ``g <= 0`` convention whichever sense it was written
    in, so nothing here branches on ``le`` vs ``ge``.

    A field constraint is reduced over each cell by its **maximum**, not by integration. A threshold is
    a pointwise statement -- "no element may be worse than this" -- and integrating it would let a
    large well-behaved cell breach merely by being large.
    """
    residual = constraint.residual
    if _criterion_is_geometric(residual):
        return _criterion_percell(fem, residual)
    from .fem_native import mesh_cell_type

    dom = fem.domain
    cells = np.asarray(dom.mesh.cells_dict[mesh_cell_type(dom, int(dom.dimension))])
    return _criterion_nodal(fem, residual, u, field, t=t)[cells].max(axis=1)


def _criterion_indicators(fem: Any, criterion: Any, u: np.ndarray, field: int = 0, t: float = 0.0) -> tuple:
    """Per-cell indicators from a traced criterion, in the shape :func:`zz_error_indicators` returns.

    ``FEM.eval`` gives ``int g phi_i``; dividing by the lumped mass ``int phi_i`` turns that into a
    nodal field whose scale is ``g`` rather than ``g x volume`` -- so a criterion and the mesh it is
    measured on stay independent, and `theta` means the same thing across refinement rounds. The nodal
    field is then integrated per cell, which is what the marking consumes.
    """
    if _criterion_is_geometric(criterion):
        # A geometry criterion is ALREADY per cell -- there is nothing to assemble and no lumped mass
        # to divide by. Marking then ranks cells by their own distortion.
        eta = np.abs(_criterion_percell(fem, criterion))
        return eta, float(np.sqrt(np.sum(eta**2)))
    g = _criterion_nodal(fem, criterion, u, field, t=t)
    n_vert = int(np.asarray(fem.domain.mesh.points).shape[0])
    eta = np.abs(_integrate_nodal_per_cell(fem.domain, g[:n_vert]))
    return eta, float(np.sqrt(np.sum(eta**2)))


def _integrated_gradient_gap(domain: Any, u_vertex: np.ndarray, g_star: np.ndarray) -> np.ndarray:
    """``(n_cells,)`` of ``\\int_K |g* - grad u_h|^2``, by the cell's own quadrature.

    The recovered field ``g*`` is interpolated with the same P1/Q1 basis the solution uses, and both it
    and ``grad u_h`` are evaluated at every quadrature point rather than at the cell centre — which is
    what makes this the Zienkiewicz–Zhu indicator on a tensor-product cell rather than on a simplex
    only. See the note in :func:`zz_error_indicators` for what the centroid shortcut cost.

    One code path for both cell families: nothing here is simplicial, and on a simplex the extra
    quadrature points cost a little and change nothing, since ``grad u_h`` is constant and the rule is
    exact for the resulting quadratic integrand.
    """
    from .fem_lagrange import lagrange_on
    from .fem_native import _basix_ordered, mesh_cell_type

    dim = int(domain.dimension)
    cell_type = mesh_cell_type(domain, dim)
    # Degree 3 is exact for the quadratic integrand a simplex produces and enough resolution across a
    # bilinear cell, where the integrand is rational and no rule is exact.
    spec = lagrange_on(cell_type, 1, quad_degree=3)
    cells = _basix_ordered(np.asarray(domain.mesh.cells_dict[cell_type]), cell_type).astype(np.int64)

    X = np.asarray(domain.mesh.points)[:, :dim].astype(np.float64)[cells]  # (C, A, dim)
    N = np.asarray(spec.ref_values)[:, :, 0]  # (Q, A)
    dN = np.asarray(spec.ref_grads)[:, :, 0, :]  # (Q, A, T)
    w = np.asarray(spec.quad_weights)  # (Q,)

    J = np.einsum("cai,qak->cqik", X, dN)  # (C, Q, dim, T)
    detJ = np.abs(np.linalg.det(J))  # (C, Q)
    gphys = np.einsum("qak,cqki->cqai", dN, np.linalg.inv(J))  # (C, Q, A, dim)

    gh = np.einsum("cqai,ca->cqi", gphys, u_vertex[cells])  # grad u_h at each quadrature point
    gs = np.einsum("qa,cai->cqi", N, np.asarray(g_star)[cells])  # the recovered field, same points
    return np.einsum("cq,cq,q->c", np.sum(np.abs(gs - gh) ** 2, axis=2), detJ, w)


def _require_simplex(domain, dim: int, what: str) -> None:
    """Refuse a simplex-only adaptive path on a quad/hex mesh, by NAME.

    Both halves of adaptivity are barycentric at heart: the recovery estimator differentiates P1
    shape functions (constant per cell, which a bilinear cell's are not), and mmg adapts triangles
    and tetrahedra. Neither generalises by setting a flag -- conforming quad/hex refinement is a
    different algorithm (templates, or an octree with hanging nodes, a concept jNO has nowhere).
    Without this the mesh's missing simplex block surfaced as a bare ``KeyError: 'triangle'``.
    """
    cd = domain.mesh.cells_dict
    if _simplex_cell_key(dim) in cd:
        return
    present = sorted(k for k in cd if k not in ("vertex", "line"))
    raise NotImplementedError(
        f"{what} needs a simplicial mesh; this {dim}-D mesh carries {present} cells. Conforming "
        "quad/hex refinement is a different algorithm, not a setting -- adapt on a simplicial mesh, "
        "or refine a structured grid by rebuilding it at a finer nx/ny."
    )


def _p1_element_gradients(domain: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constant P1 shape-function gradients per simplex, computed geometrically.

    Returns ``(grad, measure, cells)``: ``grad`` is ``(n_cells, dim+1, dim)`` (the gradient of
    each local barycentric shape function, constant over the element), ``measure`` the
    ``(n_cells,)`` area (2D) / volume (3D), and ``cells`` the connectivity.  Exact for P1 on
    triangles and tetrahedra and dimension-general, so the recovery estimator works in both 2D
    and 3D without the native FEM context.
    """
    dim = int(domain.dimension)
    _require_simplex(domain, dim, "the recovery error estimator")
    pts = np.asarray(domain.mesh.points)[:, :dim].astype(np.float64)
    cells = np.asarray(domain.mesh.cells_dict[_simplex_cell_key(dim)])
    v = pts[cells]  # (n_cells, dim+1, dim)
    edge = v[:, 1:, :] - v[:, :1, :]  # (n_cells, dim, dim): rows are (v_i - v_0), i=1..dim
    einv = np.linalg.inv(edge)  # column j = grad of barycentric lambda_{j+1}
    measure = np.abs(np.linalg.det(edge)) / _simplex_measure_divisor(dim)  # simplex volume = |det|/d!

    grad = np.zeros((cells.shape[0], dim + 1, dim))
    grad[:, 1:, :] = np.transpose(einv, (0, 2, 1))  # grad lambda_i = column (i-1) of E^{-1}
    grad[:, 0, :] = -grad[:, 1:, :].sum(axis=1)  # lambda_0 = 1 - sum(lambda_i)
    return grad, measure, cells


def _tensor_element_gradients(domain: Any, cell_type: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q1 shape-function gradients at each cell's **centroid**, and the cell measures.

    The simplex path opposite gets the gradient for free: a P1 gradient is constant over the cell, so
    inverting the edge matrix *is* the answer. A bilinear (Q1) or trilinear cell has no such constant
    — its gradient varies inside the element — so a sample point has to be chosen, and which one is
    not a matter of taste.

    **The centroid is the superconvergent (Barlow) point of a Q1 gradient**: there the derivative is
    ``O(h^2)`` accurate against ``O(h)`` elsewhere in the cell, which is exactly the property
    Zienkiewicz–Zhu patch recovery needs of its samples — averaging non-superconvergent samples
    recovers nothing and yields an indicator that marks the wrong cells while still *looking* like it
    works. (For Q2 the superconvergent set is the 2x2 Gauss points instead; this estimator reads
    vertex values only, so Q1 is the relevant case whatever the solution's order.)

    Reference: Zienkiewicz & Zhu, *The superconvergent patch recovery and a posteriori error
    estimates. Part 1*, Int. J. Numer. Methods Eng. **33** (1992) 1331-1364; Barlow, *Optimal stress
    locations in finite element models*, Int. J. Numer. Methods Eng. **10** (1976) 243-251.

    Returns ``(grad, measure, cells)`` in the same shapes the simplex path returns, so
    :func:`_recover_nodal_gradient` is identical for both. ``cells`` comes back in **basix** vertex
    order, because that is the order the tabulated basis is written in — pairing VTK-ordered cells
    with it evaluates a bow-tie whose Jacobian changes sign inside the cell.
    """
    from .fem_lagrange import _lagrange_basix, basix_cell, lagrange_on
    from .fem_native import _basix_ordered

    dim = int(domain.dimension)
    cell, tdim = basix_cell(cell_type)
    spec = lagrange_on(cell_type, 1)
    cells = _basix_ordered(np.asarray(domain.mesh.cells_dict[cell_type]), cell_type).astype(np.int64)
    X = np.asarray(domain.mesh.points)[:, :dim].astype(np.float64)[cells]  # (n_cells, n_local, dim)

    # dN/dxi at the reference cell's centre. `spec.ref_grads` is tabulated on the element's own
    # quadrature, so tabulate again at the single point we actually want to sample. basix's
    # quadrilateral and hexahedron are the unit hypercube, so the centre is 0.5 along every axis.
    dN_c = np.asarray(_lagrange_basix(cell, 1).tabulate(1, np.full((1, tdim), 0.5)))[1 : tdim + 1, 0, :, 0].T

    J = np.einsum("cai,ak->cik", X, dN_c)  # (n_cells, dim, tdim): dx_i/dxi_k
    grad = np.einsum("ak,cki->cai", dN_c, np.linalg.inv(J))  # dN_a/dx_i = sum_k dN_a/dxi_k * dxi_k/dx_i

    # The measure is NOT |det J| times the reference volume: det J varies over a bilinear cell, so it
    # has to be integrated. Exact for a parallelogram, and the right answer for a trapezoid too.
    dN_q = np.asarray(spec.ref_grads)[:, :, 0, :]  # (n_quad, n_dof, tdim)
    Jq = np.einsum("cai,qak->cqik", X, dN_q)  # (n_cells, n_quad, dim, tdim)
    measure = np.einsum("cq,q->c", np.abs(np.linalg.det(Jq)), np.asarray(spec.quad_weights))
    return grad, measure, cells


def _element_gradients(domain: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-cell shape-function gradients and measures, whichever cell the mesh carries.

    Dispatches on the mesh's own volume cell rather than on the dimension: a 3-D mesh is tetrahedral
    or hexahedral, and only the mesh knows which.
    """
    from .fem_native import TENSOR_PRODUCT_CELLS, mesh_cell_type

    cell_type = mesh_cell_type(domain, int(domain.dimension))
    if cell_type in TENSOR_PRODUCT_CELLS:
        return _tensor_element_gradients(domain, cell_type)
    return _p1_element_gradients(domain)


def _recover_nodal_gradient(domain: Any, field: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Patch-recovered (superconvergent) nodal gradient of a P1 ``field``.

    Returns ``(g_star, g_cell, measure, cells)``: ``g_star`` is the ``(n_vert, dim)`` recovered
    nodal gradient (measure-weighted average of incident element gradients), ``g_cell`` the raw
    ``(n_cells, dim)`` elementwise-constant gradient, ``measure`` the ``(n_cells,)`` cell
    areas/volumes, and ``cells`` the ``(n_cells, n_local)`` connectivity.  Works for 2D triangle
    and 3D tetrahedron P1 meshes.
    """
    sg, measure, cells = _element_gradients(domain)  # exact for P1 simplices, Barlow-sampled on Q1
    sg = np.asarray(sg)  # (n_cells, n_local, dim)
    cells = np.asarray(cells)
    n_cells, _, dim = sg.shape
    area = measure  # (n_cells,)

    f = np.asarray(field).reshape(-1)
    if f.shape[0] < int(cells.max()) + 1:
        raise ValueError("field is shorter than the mesh vertex count; expected one value per P1 vertex.")

    g_cell = np.einsum("cld,cl->cd", sg, f[cells])  # (n_cells, dim): constant P1 gradient (complex if f is)
    n_vert = f.shape[0]
    g_star = np.zeros((n_vert, dim), dtype=g_cell.dtype)  # keep complex gradients intact (don't drop Im)
    wsum = np.zeros(n_vert)
    for lv in range(cells.shape[1]):
        idx = cells[:, lv]
        np.add.at(g_star, idx, area[:, None] * g_cell)
        np.add.at(wsum, idx, area)
    g_star /= np.maximum(wsum[:, None], 1e-300)
    return g_star, g_cell, area, cells


def recover_hessian(domain: Any, u_vertex: np.ndarray) -> np.ndarray:
    """Recovered nodal Hessian ``(n_vert, dim, dim)`` of a P1 field by *double* gradient
    recovery: recover the nodal gradient, then recover the gradient of each of its
    components; symmetrise. The Hessian controls the P1 interpolation error and is the basis
    of the anisotropic metric (:func:`hessian_metric`)."""
    g_star, _, _, _ = _recover_nodal_gradient(domain, u_vertex)
    dim = g_star.shape[1]
    cols = [_recover_nodal_gradient(domain, g_star[:, k])[0] for k in range(dim)]  # each (n_vert, dim)
    H = np.stack(cols, axis=1)  # (n_vert, dim, dim): H[:, k, :] = grad of g_star[:, k]
    return 0.5 * (H + np.transpose(H, (0, 2, 1)))


def hessian_metric(
    domain: Any,
    u_vertex: np.ndarray,
    *,
    target_complexity: float,
    hmin: float,
    hmax: float,
) -> np.ndarray:
    """Anisotropic metric tensor from the recovered Hessian, for :func:`remesh_with_mmg`.

    Builds, per vertex, the metric ``M = |H|`` (Hessian eigenvectors, absolute eigenvalues),
    globally scaled so the mesh *complexity* ``∫ sqrt(det M)`` equals ``target_complexity``
    (≈ the target vertex count), then clamps the edge sizes to ``[hmin, hmax]``. The metric's
    eigenvectors align triangles with the solution's curvature and its eigenvalues set the
    size along each -- thin, stretched elements across a directional feature, which resolve
    it at a fraction of the isotropic cost.

    Returns packed symmetric tensors: ``(n_vert, 3)`` ``(m11, m12, m22)`` in 2D, or
    ``(n_vert, 6)`` ``(m11, m12, m13, m22, m23, m33)`` in 3D.

    Reference: Alauzet & Loseille, *Metric-based anisotropic mesh adaptation* (2010).
    """
    dim = int(domain.dimension)
    if np.iscomplexobj(np.asarray(u_vertex)):
        # `recover_hessian` keeps the complex dtype, giving a complex SYMMETRIC H -- which is not
        # Hermitian, so the `eigh` below would read one triangle, conjugate it, and return the
        # spectrum of a DIFFERENT matrix without complaining. Reduce to a real field first (the
        # adaptive driver uses |u|); refusing here keeps a direct caller from getting silent numbers.
        raise NotImplementedError(
            "hessian_metric: the driving field is complex. The Hessian of a complex field is complex "
            "symmetric, not Hermitian, so its eigendecomposition here would be silently wrong. Pass a "
            "real field -- np.abs(u) is what FEM.solve(adapt=...) uses."
        )
    H = recover_hessian(domain, u_vertex)  # (n_vert, dim, dim)
    evals, evecs = np.linalg.eigh(H)  # ascending eigenvalues, orthonormal eigenvectors
    lam = np.abs(evals)  # |H|: interpolation error ~ |curvature|
    # floor so det > 0 (a flat direction otherwise gives an infinite size)
    lam = np.maximum(lam, 1e-12 * lam.max(axis=1, keepdims=True).clip(min=1e-300))

    # normalize complexity: with M = s*|H|, complexity = s^(dim/2) * sum sqrt(det|H|)*area_v.
    _, _, area_cell, cells = _recover_nodal_gradient(domain, u_vertex)
    n_vert = H.shape[0]
    area_v = np.zeros(n_vert)
    for lv in range(cells.shape[1]):
        np.add.at(area_v, cells[:, lv], area_cell / cells.shape[1])
    det_raw = np.sqrt(np.prod(lam, axis=1))  # sqrt(det|H|) per vertex
    complexity_raw = float(np.sum(det_raw * area_v))
    # Mmg produces ~`_VERTS_PER_COMPLEXITY[dim]` vertices per unit metric-complexity
    # (empirically ~1.5 in 2D, ~2.2 in 3D), so aim for a complexity that yields
    # `target_complexity` *vertices* -- keeps the DOF budget meaningful in both dimensions.
    metric_complexity = target_complexity / _VERTS_PER_COMPLEXITY[dim]
    s = (metric_complexity / max(complexity_raw, 1e-300)) ** (2.0 / dim)
    lam = s * lam

    # clamp eigenvalues to the size window [hmin, hmax] (size = 1/sqrt(lambda))
    lam = np.clip(lam, 1.0 / hmax**2, 1.0 / hmin**2)

    # reassemble M = V diag(lam) V^T and pack its upper triangle (Mmg tensor ordering)
    M = np.einsum("vij,vj,vkj->vik", evecs, lam, evecs)  # (n_vert, dim, dim)
    return np.stack([M[:, i, j] for i, j in _sym_tensor_indices(dim)], axis=1)


# ---------------------------------------------------------------------------
# Marking -- Dörfler bulk (equilibration) strategy
# ---------------------------------------------------------------------------
def dorfler_mark(eta: np.ndarray, theta: float = 0.5) -> np.ndarray:
    """Return indices of the smallest cell set carrying a ``theta`` fraction of the error.

    Bulk (Dörfler) marking: pick the fewest elements whose summed squared indicator
    is at least ``theta * total``.  ``theta`` near 0 marks aggressively few (fast,
    more iterations); near 1 marks almost everything (close to uniform).

    Reference: Dörfler (1996), SIAM J. Numer. Anal. 33, 1106-1124.
    """
    eta = np.asarray(eta).reshape(-1)
    eta2 = eta**2
    total = eta2.sum()
    if total <= 0.0:
        return np.asarray([], dtype=np.int64)
    order = np.argsort(eta2)[::-1]
    cum = np.cumsum(eta2[order])
    k = int(np.searchsorted(cum, theta * total) + 1)
    return np.sort(order[:k]).astype(np.int64)


def size_field_from_marks(domain: Any, marked_cells: np.ndarray, *, refine_factor: float = 2.0) -> np.ndarray:
    """Per-vertex target edge size that halves (``/refine_factor``) at marked cells.

    The current local size at a vertex is its mean incident edge length; vertices
    touched by a marked cell get that divided by ``refine_factor``, so Mmg refines
    exactly the flagged region while leaving the rest near its current resolution.

    Cell-generic: the all-pairs loop below needs only "how many vertices a cell has", so it works on
    a quadrilateral or hexahedron unchanged. It does count a quad's two DIAGONALS among its "edges",
    which biases the local size upward by a bounded factor -- acceptable in a heuristic whose output
    is a target, not a measurement, but stated here rather than left to be rediscovered. Taking the
    cells by dimension instead of by cell type was a bare ``KeyError: 'triangle'`` on a quad mesh,
    raised one stage before the mesher that is the real limit.
    """
    from .fem_native import mesh_cell_type

    dim = int(domain.dimension)
    pts = np.asarray(domain.mesh.points)[:, :dim]
    tris = np.asarray(domain.mesh.cells_dict[mesh_cell_type(domain, dim)])
    n_vert = pts.shape[0]

    # mean incident edge length per vertex
    acc = np.zeros(n_vert)
    cnt = np.zeros(n_vert)
    n_local = tris.shape[1]
    for a in range(n_local):
        for b in range(a + 1, n_local):
            va, vb = tris[:, a], tris[:, b]
            length = np.linalg.norm(pts[va] - pts[vb], axis=1)
            np.add.at(acc, va, length)
            np.add.at(acc, vb, length)
            np.add.at(cnt, va, 1.0)
            np.add.at(cnt, vb, 1.0)
    h0 = acc / np.maximum(cnt, 1.0)
    h0[cnt == 0] = h0[cnt > 0].mean() if np.any(cnt > 0) else 1.0

    size = h0.copy()
    marked_cells = np.asarray(marked_cells, dtype=np.int64)
    if marked_cells.size:
        marked_vertices = unique_values(tris[marked_cells].reshape(-1))
        size[marked_vertices] = h0[marked_vertices] / float(refine_factor)
    return size


def _hold_vertex_budget(
    domain: Any, size: np.ndarray, *, target: float, hmin: float, hmax: float, shrink_only: bool = False
) -> np.ndarray:
    """Scale a per-vertex size field so the mesh it asks for has about ``target`` vertices.

    Marking decides WHERE the mesh should be finer than the rest; this decides HOW MANY vertices there
    are in total. Without it an isotropic marked remesh refines by ``refine_factor`` every round and
    never coarsens, which is right for the steady loop (it grows toward convergence) and wrong on a
    march, where the mesh has to follow a feature at a fixed cost.

    The count a size field produces is predicted from the mesh at hand rather than from a per-dimension
    constant: vertex density goes as ``h^-d``, so ``N(h) ≈ N_now · ∫h^-d / ∫h_now^-d`` over the current
    cells. One global factor ``s`` then scales ``size`` (so the marked pattern is kept) until the clamped
    ``clip(s·size, hmin, hmax)`` predicts ``target``. The mesher honours a size field approximately, so
    the delivered count lands near the target, not on it.

    If the clamps make the budget unreachable, the clamped field is returned and a warning says which
    bound bit -- a budget quietly not met is the failure this exists to remove.

    ``shrink_only`` makes ``target`` a ceiling rather than a goal: a field that already asks for no more
    than ``target`` vertices is returned untouched (unclamped), and only a larger one is coarsened. That
    is the steady loop's use, where the budget caps a round's growth instead of setting its size.
    """
    import warnings

    size = np.asarray(size, dtype=np.float64).reshape(-1)
    predict = _vertex_count_model(domain)

    def _predicted(s):
        return predict(np.clip(s * size, hmin, hmax))

    if shrink_only and predict(size) <= target:
        return size
    lo, hi = 1e-6, 1e6  # _predicted is non-increasing in s; bracket, then bisect on log s
    if _predicted(lo) < target:
        warnings.warn(
            f"adapt: the vertex target {target:.0f} is out of reach -- even at hmin={hmin:.3g} everywhere the "
            f"mesh would have ~{_predicted(lo):.0f} vertices. Lower hmin to allow a finer mesh.",
            stacklevel=3,
        )
        return np.clip(lo * size, hmin, hmax)
    if _predicted(hi) > target:
        warnings.warn(
            f"adapt: the vertex target {target:.0f} is out of reach -- even at hmax={hmax:.3g} everywhere the "
            f"mesh would keep ~{_predicted(hi):.0f} vertices. Raise hmax to allow a coarser mesh.",
            stacklevel=3,
        )
        return np.clip(hi * size, hmin, hmax)
    for _ in range(80):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if _predicted(mid) > target else (lo, mid)
    return np.clip(np.sqrt(lo * hi) * size, hmin, hmax)


def _vertex_count_model(domain: Any):
    """``predict(size) -> float``: about how many vertices a mesh of ``domain`` at per-vertex size ``size`` has.

    Vertex density goes as ``h^-d``, so ``N(h) ≈ N_now · ∫h^-d / ∫h_now^-d`` over the current cells, with
    ``h_now`` the current local size (mean incident edge length).
    """
    from .fem_native import mesh_cell_type

    dim = int(domain.dimension)
    pts = np.asarray(domain.mesh.points)[:, :dim].astype(np.float64)
    cell_type = mesh_cell_type(domain, dim)
    cells = np.asarray(domain.mesh.cells_dict[cell_type]).astype(np.int64)
    vol = _cell_measures(pts, cells, cell_type, dim)

    def _density(h):
        return float(np.sum(vol * np.mean(np.asarray(h)[cells] ** (-dim), axis=1)))

    ref = _density(size_field_from_marks(domain, np.empty(0, dtype=np.int64)))
    return lambda size: pts.shape[0] * _density(np.asarray(size, dtype=np.float64).reshape(-1)) / ref


def _cell_measures(pts: np.ndarray, cells: np.ndarray, cell_type: str, dim: int) -> np.ndarray:
    """Per-cell length / area / volume of a simplex mesh, or of a (planar) quadrilateral mesh."""
    if cell_type == "quad":
        x, y = pts[cells, 0], pts[cells, 1]  # (C, 4), vertices in cyclic (meshio) order
        return 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))
    edges = pts[cells[:, 1:]] - pts[cells[:, :1]]  # (C, dim, dim)
    return np.abs(np.linalg.det(edges)) / float(np.prod(np.arange(1, dim + 1)))


# ---------------------------------------------------------------------------
# The DOF budget -- `max_dofs` counts unknowns, the mesher is steered by vertices
# ---------------------------------------------------------------------------
# How closely a remesh holds `max_dofs`. The mesher honours a size field or a metric only approximately
# (measured on a 2-D heat march: an anisotropic metric asking for N vertices got 0.66 N, an isotropic
# size field 1.05 N-1.3 N), so the count cannot be dialled in exactly. A remesh is repeated with a
# corrected target until its DOF count lands within this fraction of the budget, and never proceeds
# above ``(1 + _DOF_BUDGET_TOL) * max_dofs``.
_DOF_BUDGET_TOL = 0.2
_DOF_BUDGET_ATTEMPTS = 4

# Sub-entities of the tensor-product cells, in meshio/VTK vertex order (the order jNO's meshes store).
_QUAD_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))
_HEX_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
_HEX_FACES = ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))


def _mesh_entity_counts(n_points: int, cells: np.ndarray, cell_type: str, dim: int) -> tuple[int, int, int, int]:
    """``(vertices, edges, 2-faces, 3-cells)`` of a conforming mesh -- what a Lagrange node count needs."""
    cells = np.asarray(cells, dtype=np.int64)
    n_cells = int(cells.shape[0])

    def _unique(local: Any) -> int:
        keys = np.sort(np.concatenate([cells[:, list(ent)] for ent in local], axis=0), axis=1)
        return int(np.unique(keys, axis=0).shape[0]) if keys.size else 0

    if cell_type == "line":
        return n_points, n_cells, 0, 0
    if cell_type == "quad":
        return n_points, _unique(_QUAD_EDGES), n_cells, 0
    if cell_type == "hexahedron":
        return n_points, _unique(_HEX_EDGES), _unique(_HEX_FACES), n_cells
    n_local = cells.shape[1]
    edges = _unique(itertools.combinations(range(n_local), 2))
    if dim == 2:
        return n_points, edges, n_cells, 0
    return n_points, edges, _unique(itertools.combinations(range(n_local), 3)), n_cells


def _lagrange_node_count(entities: tuple[int, int, int, int], order: int, cell_type: str) -> int:
    """Nodes of a continuous order-``order`` Lagrange space on a mesh with these entity counts.

    Each entity carries the nodes interior to it: ``p - 1`` per edge, ``(p-1)(p-2)/2`` per triangle and
    ``(p-1)(p-2)(p-3)/6`` per tetrahedron on simplices; ``(p-1)^2`` per quadrilateral and ``(p-1)^3`` per
    hexahedron on tensor-product cells. The same partition ``_promote_to_degree`` builds by deduplication.
    """
    from math import comb

    v, e, f, c = entities
    k = int(order) - 1
    if cell_type in ("quad", "hexahedron"):
        return v + k * e + k * k * f + k**3 * c
    return v + k * e + comb(k, 2) * f + comb(k, 3) * c


def _dof_counter(fem: Any):
    """``count(points, cells, cell_type) -> int``: the DOFs ``fem``'s problem would have on another mesh.

    The count is ``fem.dofs`` -- every unknown of the system jNO assembles, so a vector field counts each
    component and a complex one its real and imaginary halves. Per field, the Lagrange order is recovered
    from the field's node count on the CURRENT mesh (the one order whose node count matches) and its
    multiplicity from the block size, so the count on a new mesh is exact for nodal-Lagrange fields.
    A field that no Lagrange order explains (a non-nodal family) raises: the DOF budget cannot be counted.
    """
    from .fem_native import mesh_cell_type

    d = fem.domain
    dim = int(d.dimension)
    cell_type = mesh_cell_type(d, dim)
    n_points = int(np.asarray(d.mesh.points).shape[0])
    entities = _mesh_entity_counts(n_points, np.asarray(d.mesh.cells_dict[cell_type]), cell_type, dim)
    total = int(fem.dofs)
    node_counts = [int(np.asarray(p).shape[0]) for p in (fem.field_points or [])]
    offsets = fem.offsets if fem.offsets is not None else [0, total]
    blocks = np.diff(np.asarray([int(o) for o in offsets]))

    def _refuse(why: str):
        return NotImplementedError(
            f"adapt(max_dofs=...): the budget counts DOFs, and this problem's could not be counted on a new "
            f"mesh -- {why}. The count needs nodal-Lagrange fields. Drop max_dofs (a march then holds its "
            "starting size, a steady loop runs to max_iters / tol)."
        )

    if not node_counts or len(node_counts) != len(blocks):
        raise _refuse(f"{len(blocks)} field block(s) but {len(node_counts)} node set(s)")
    orders, mults = [], []
    for i, (nn, blk) in enumerate(zip(node_counts, blocks)):
        order = next((p for p in range(1, 9) if _lagrange_node_count(entities, p, cell_type) == nn), None)
        if order is None or nn == 0 or blk % nn:
            raise _refuse(f"field {i} has {nn} nodes and {blk} DOFs, which no Lagrange order on this mesh gives")
        orders.append(order)
        mults.append(int(blk // nn))
    per_layout = int(np.sum(blocks))
    if per_layout == 0 or total % per_layout:
        raise _refuse(f"fem.dofs = {total} is not a multiple of the {per_layout} DOFs its field blocks hold")
    factor = total // per_layout  # 2 for a complex problem assembled as a real [Re; Im] system

    def count(points: np.ndarray, cells: np.ndarray, new_cell_type: str) -> int:
        ent = _mesh_entity_counts(int(np.asarray(points).shape[0]), cells, new_cell_type, dim)
        return factor * sum(m * _lagrange_node_count(ent, p, new_cell_type) for m, p in zip(mults, orders))

    return count


def _remesh_holding_dofs(
    domain: Any,
    field_for: Any,
    *,
    count: Any,
    n_dofs: int,
    budget: float,
    hold: bool,
    first_vertices: float | None = None,
    **mesher_kw: Any,
) -> tuple[int, bool]:
    """Remesh ``domain`` in place so its problem has at most ``(1 + _DOF_BUDGET_TOL) * budget`` DOFs.

    ``max_dofs`` counts DOFs -- every unknown of the assembled system, so a Taylor-Hood P2/P1 pair carries
    about nine per vertex in 2-D -- while the mesher is steered by a vertex count (a metric's complexity,
    a size field's predicted count). ``field_for(n_vertices)`` returns the size field / metric asking for
    ``n_vertices``; the first request converts the budget at the current DOFs per vertex
    (``n_dofs / n_vertices``). The mesher's output is then COUNTED (``count``, see :func:`_dof_counter`)
    before it is applied, because the mesher only approximates the request and the DOFs per vertex drift
    with the boundary fraction. A miss is corrected by rescaling the request and meshing again, up to
    ``_DOF_BUDGET_ATTEMPTS`` times.

    ``hold=True`` (a march): the budget is the size to hold, so a mesh is accepted once it is within the
    tolerance on either side; if none gets there, the closest one under the ceiling is kept.
    ``hold=False`` (the steady loop): the budget only caps the round's growth. The first request is
    ``first_vertices`` (the round's own growth target), and any mesh under the ceiling is accepted --
    unless that asks for more than the budget: then the budget sets the size, exactly as on a march, and
    the loop stops after this round, so the mesh has to land near it rather than anywhere below.

    Raises ``RuntimeError`` naming the budget and every attempt when no mesh fits under the ceiling --
    proceeding on a mesh several times over budget is the failure this exists to remove.

    Returns ``(dofs, capped)``: the applied mesh's DOF count, and whether the budget (rather than
    ``first_vertices``) decided its size.
    """
    n_verts = int(np.asarray(domain.mesh.points).shape[0])
    per_vertex = float(n_dofs) / float(max(n_verts, 1))
    ceiling = (1.0 + _DOF_BUDGET_TOL) * float(budget)
    budget_vertices = float(budget) / per_vertex
    if first_vertices is None or float(first_vertices) >= budget_vertices:
        request, capped = budget_vertices, True
    else:
        request, capped = float(first_vertices), False
    tried: list[tuple[float, int]] = []
    best = None  # (miss, dofs, remeshed, capped)
    for _ in range(_DOF_BUDGET_ATTEMPTS):
        cand = _size_remeshed(domain, field_for(request), **mesher_kw)
        got = int(count(cand.points, cand.cells, cand.cell_type))
        tried.append((request, got))
        if got <= ceiling:
            miss = abs(np.log(max(got, 1) / float(budget))) if (hold or capped) else 0.0
            if best is None or miss < best[0]:
                best = (miss, got, cand, capped)
            # Once the budget sets the size (always on a march; on a steady round when the growth would
            # pass it) the mesh must land NEAR it too -- the steady loop stops after such a round.
            if not (hold or capped) or got >= (1.0 - _DOF_BUDGET_TOL) * float(budget):
                break
        # Aim the correction at the budget itself, not at the ceiling, so the next try has headroom.
        request, capped = request * float(budget) / float(max(got, 1)), True
    if best is None:
        attempts = ", ".join(f"{g}" for _r, g in tried)
        raise RuntimeError(
            f"adapt(max_dofs={budget:.0f}): the remesh could not be held under the DOF budget -- "
            f"{len(tried)} attempts gave {attempts} DOFs, against a ceiling of {ceiling:.0f} "
            f"(max_dofs + {_DOF_BUDGET_TOL:.0%}, the tolerance the mesher can be steered to). The edge-size "
            "window is the usual cause: `hmax` stops the mesh coarsening far enough (raise it), or the "
            "geometry needs more elements than the budget allows (raise max_dofs)."
        )
    _miss, got, cand, capped = best
    cand.apply(False)
    return got, capped


def _per_node_edge_length(domain: Any) -> np.ndarray:
    """Mean incident edge length PER NODE -- the alpha filter's length scale on a graded mesh.

    `alpha_reconnect` compares each cell's circumradius against `alpha * h`. With one global `h` a
    graded mesh fails at both ends: in the coarse region every cell exceeds the threshold and its
    nodes are reported as free particles, and in the fine region the coarse value fuses surfaces that
    are genuinely apart. Measured on two rod tips graded 50 -> 500 um: a scalar mean h (98 um) drops
    50 of 363 nodes, while the per-node field reconnects all of them and keeps the two rods separate.

    Taken from the mesh the march STARTS on and carried, not recomputed as the mesh deforms, for the
    same reason the scalar version was fixed once: a threshold that drifts with the cells it is
    meant to police stops being a threshold.
    """
    dim = int(domain.dimension)
    pts = np.asarray(domain.mesh.points)[:, :dim]
    tris = np.asarray(domain.mesh.cells_dict[_simplex_cell_key(dim)])
    n_local = tris.shape[1]
    acc = np.zeros(pts.shape[0])
    cnt = np.zeros(pts.shape[0])
    for a in range(n_local):
        for b in range(a + 1, n_local):
            ln = np.linalg.norm(pts[tris[:, a]] - pts[tris[:, b]], axis=1)
            for k in (a, b):
                np.add.at(acc, tris[:, k], ln)
                np.add.at(cnt, tris[:, k], 1.0)
    out = acc / np.maximum(cnt, 1.0)
    bad = cnt == 0
    if bad.any():
        out[bad] = float(out[~bad].mean()) if (~bad).any() else 1.0
    return out


def _resample_h(h_old, pts_old: np.ndarray, pts_new: np.ndarray):
    """Carry a per-node length scale onto a changed node set by nearest neighbour."""
    h_old = np.asarray(h_old, dtype=float)
    if h_old.ndim == 0 or pts_new.shape[0] == pts_old.shape[0]:
        return h_old
    from scipy.spatial import cKDTree  # noqa: PLC0415

    return h_old[cKDTree(np.asarray(pts_old)).query(np.asarray(pts_new))[1]]


def _mean_edge_length(domain: Any) -> float:
    """Mean triangle-edge length of the current mesh (a size scale for metric clamps)."""
    dim = int(domain.dimension)
    pts = np.asarray(domain.mesh.points)[:, :dim]
    tris = np.asarray(domain.mesh.cells_dict[_simplex_cell_key(dim)])
    n_local = tris.shape[1]
    lengths = [
        np.linalg.norm(pts[tris[:, a]] - pts[tris[:, b]], axis=1) for a in range(n_local) for b in range(a + 1, n_local)
    ]
    return float(np.mean(np.concatenate(lengths)))


# ---------------------------------------------------------------------------
# Moving mesh -- ALE vertex motion + harmonic (Laplacian) mesh smoothing
#
# When the *boundary* of the domain moves (a free surface / melt front), the mesh must deform to
# follow it.  The cheap, connectivity-preserving way is an ALE move: displace the vertices but keep
# the topology, so a nodal field simply rides along on its (now-moved) vertices -- no re-interpolation
# (:func:`transfer_solution`) is needed, unlike after a genuine :func:`remesh_with_mmg`.  The interior
# vertices are moved by *harmonically extending* the prescribed boundary motion (solve ``∇²d = 0`` with
# ``d`` fixed on ``∂Ω``), which keeps the elements well-shaped far longer than a naive rigid follow.
# These are the free-boundary companions of ``transfer_solution``; the outer driver (large deformation)
# combines a move with an occasional ``remesh_with_mmg`` + ``transfer_solution`` when the mesh distorts.
# ---------------------------------------------------------------------------
def _simplex_cell_key(dim: int) -> str:
    """meshio's cell-block name for the ``dim``-simplex: interval / triangle / tetrahedron.

    One place, because every geometric helper below reads the same block and a per-helper conditional
    is exactly how a dimension gets silently forgotten."""
    return {1: "line", 2: "triangle"}.get(int(dim), "tetra")


def _simplex_measure_divisor(dim: int) -> float:
    """``d!`` — the simplex volume is ``|det(edge matrix)| / d!`` (length in 1D, area in 2D, volume in 3D)."""
    return {1: 1.0, 2: 2.0}.get(int(dim), 6.0)


def _mesh_cells(domain: Any, what: str = "this adaptive path") -> tuple[np.ndarray, int]:
    """The mesh's simplices, refusing by name when there are none.

    Without the guard the missing block surfaced as a bare ``KeyError: 'triangle'`` /
    ``KeyError: 'tetra'`` from the dict lookup below — a message that names neither the cell type the
    mesh actually carries nor what would have to exist to support it.

    ``what`` names the caller, because this helper serves both drivers and a message that blamed the
    wrong one would be worse than the ``KeyError``: it would send the reader to the wrong code.
    """
    dim = int(domain.dimension)
    _require_simplex(domain, dim, what)
    return np.asarray(domain.mesh.cells_dict[_simplex_cell_key(dim)]).astype(np.int64), dim


def _signed_simplex_measures(points: np.ndarray, cells: np.ndarray, dim: int) -> np.ndarray:
    """Signed area (2D) / volume (3D) of every simplex; the *sign* flips iff a cell inverts (tangles).

    Simplex-only, and not incidentally: the measure is ``det`` of the edge matrix, which needs exactly
    ``dim + 1`` vertices. A quadrilateral or hexahedral cell has no such closed form — its validity
    test is the sign of the isoparametric ``det J`` sampled over the cell, since a bilinear cell can
    be locally inverted while its corner-to-corner determinant stays positive. Guarded upstream in
    :func:`_mesh_cells`.
    """
    v = np.asarray(points)[cells]  # (n_cells, dim+1, dim)
    edge = v[:, 1:, :] - v[:, :1, :]  # (n_cells, dim, dim): rows v_i - v_0
    return np.linalg.det(edge) / _simplex_measure_divisor(dim)


def _signed_simplex_measures_jax(points, cells, dim: int):
    """:func:`_signed_simplex_measures` for traced points -- the tangle test inside a scanned march.

    Same quantity by the same formula; only the sign is read, so a cell that inverts flips it. Separate
    from the host version because that one is a plain NumPy path used by eager callers, and one
    implementation cannot be both."""
    import jax.numpy as jnp

    v = points[jnp.asarray(cells)]
    return small_det(v[:, 1:, :] - v[:, :1, :]) / _simplex_measure_divisor(dim)


def _mesh_boundary_facets(domain: Any) -> tuple[np.ndarray, np.ndarray, int]:
    """Return ``(cells, boundary_facets, dim)`` -- the interior simplices, their topological boundary
    facets (edges in 2D / triangles in 3D), and the dimension."""
    cells, dim = _mesh_cells(domain)
    if dim == 1:
        # the boundary of an interval mesh is its two endpoint vertices: the nodes referenced by
        # exactly one element (an interior node is shared by two)
        ids, counts = np.unique(cells.reshape(-1), return_counts=True)
        bfacets = ids[counts == 1].reshape(-1, 1).astype(np.int64)
    else:
        bfacets = _boundary_edges_from_triangles(cells) if dim == 2 else _boundary_faces_from_tets(cells)
    return cells, bfacets, dim


def _p1_stiffness_jax(pts, cells, dim):
    """``(matvec, diagonal)`` for the P1 stiffness ``K_ij = ∫_Ω ∇φ_i·∇φ_j`` on ``pts`` — matrix-free, pure
    JAX, and **differentiable in the vertex positions**.

    The element block is the standard ``|K|·(∇φᵢ·∇φⱼ)`` with barycentric gradients from the inverse edge
    matrix. It replaces a numpy+scipy assembly that existed only to be factorized by
    :func:`harmonic_extension`; there is deliberately **one** implementation, since two of the same
    operator drift apart silently.

    :func:`_dirichlet_energy_jax` carries the same quantity (it is ``Σ|∇u|²·vol = uᵀKu``, so ``½·∂E/∂u``
    *is* this matvec). That equivalence is the **test oracle**, not the implementation: the gradient route
    would pay a reverse-mode sweep over the element loop on every CG iteration.

    Nothing here depends on the connectivity's values, only on positions, so a caller marching a
    connectivity-preserving motion hoists ``cells`` once and re-calls this as the mesh moves.
    """
    import jax.numpy as jnp

    cells_j = jnp.asarray(cells)
    v = pts[cells_j]
    e = jnp.stack([v[:, i + 1] - v[:, 0] for i in range(dim)], axis=1)  # (n_cell, dim, dim)
    measure = jnp.abs(small_det(e)) / (2.0 if dim == 2 else 6.0)
    g = jnp.swapaxes(small_inv(e), 1, 2)  # ∇φ of vertices 1..d
    sg = jnp.concatenate([-g.sum(axis=1, keepdims=True), g], axis=1)  # φ₀ closes the partition of unity
    loc = jnp.einsum("cid,cjd->cij", sg, sg) * measure[:, None, None]

    n_local, n_vert = cells.shape[1], pts.shape[0]

    def matvec(u):
        out_c = jnp.einsum("cij,cj->ci", loc, u[cells_j])
        out = jnp.zeros((n_vert,), dtype=u.dtype)
        for a in range(n_local):
            out = out.at[cells_j[:, a]].add(out_c[:, a])
        return out

    diag = jnp.zeros((n_vert,), dtype=measure.dtype)
    for a in range(n_local):
        diag = diag.at[cells_j[:, a]].add(loc[:, a, a])
    return matvec, diag


def _harmonic_extension_jax(pts, cells, dim, given, prescribed, *, tol=None, maxiter=2000):
    r"""Harmonically extend ``given`` off the ``prescribed`` vertices — pure JAX, differentiable in both.

    Solves ``(K d)ᵢ = 0`` on the free rows with ``d`` held at ``given`` on the prescribed rows, written as
    a masked SPD system so the shapes stay static under trace. The free/prescribed split is a **multiply,
    never a gather**, which is what lets this run inside a ``lax.scan``::

        A(v) = mask·K(mask·v) + (1 − mask)·v          rhs = −mask·K((1 − mask)·given)

    ``A`` is the identity on the prescribed block and ``K`` on the free block, hence SPD, so CG applies.
    Jacobi-preconditioned :func:`jax.scipy.sparse.linalg.cg` — the same masked-CG idiom as
    ``_consistent_m_solve`` in :mod:`~jno.utils.solver.timeschemes` — which is built on
    ``lax.custom_linear_solve``, so the gradient is an exact adjoint solve rather than backpropagation
    through the iterations.

    ``tol`` defaults tight because the bar is **absolute**: an affine field is harmonic and so must come
    back exactly (1e-9 in 2D, 1e-7 in 3D). Tight, but **reachable in the working precision** — it used to
    be a hardcoded 1e-13, which is below float32 eps (1.2e-7), the default here since x64 is opt-in. The
    relative termination test could then never fire and CG ground on to the float32 noise floor every
    call. Measured at 1932 vertices: **8.26 ms -> 3.99 ms**, same answer. Same defect and the same
    ``max(floor, 100*eps)`` repair as ``SemidiscreteTimeBlock.step``'s GMRES; in float64 the 1e-13 floor
    keeps the previous behaviour exactly. Pass ``tol=`` to override.
    """
    import jax.numpy as jnp
    from jax.scipy.sparse.linalg import cg

    if tol is None:
        tol = max(1e-13, 100.0 * float(jnp.finfo(jnp.asarray(pts).dtype).eps))
    matvec, diag = _p1_stiffness_jax(pts, cells, dim)
    mask = 1.0 - jnp.asarray(prescribed, dtype=pts.dtype)  # 1 free / 0 prescribed
    held = (1.0 - mask)[:, None] * given
    jac = 1.0 / (mask * diag + (1.0 - mask))  # Jacobi on the free block, identity on the held one

    def op(v):
        return mask * matvec(mask * v) + (1.0 - mask) * v

    def solve_col(held_col):
        return cg(op, -mask * matvec(held_col), tol=tol, atol=0.0, maxiter=maxiter, M=lambda z: jac * z)[0]

    free = jnp.stack([solve_col(held[:, c]) for c in range(dim)], axis=1)
    return mask[:, None] * free + held


_HARMONIC_JIT: dict = {}


def _harmonic_extension_compiled(pts, cells, dim, given, prescribed):
    """:func:`_harmonic_extension_jax` under ``jax.jit``, compiled once per ``(dim, cell-array shape)``.

    Eager, this solve costs ~160 ms *flat* regardless of mesh size (74 and 377 vertices measure the same),
    because it is per-call JAX tracing overhead rather than arithmetic -- the CG itself is negligible.
    Compiled it is 0.35 ms / 0.66 ms at those sizes: **466x / 242x**. ``cells`` rides as a runtime argument
    rather than a static one, so meshes sharing a cell-array shape share the compiled kernel and a moving
    mesh never recompiles; only ``dim`` and the shapes are static, which they must be to fix the loops.
    """
    import jax
    import jax.numpy as jnp

    key = (int(dim), tuple(cells.shape), tuple(pts.shape))
    fn = _HARMONIC_JIT.get(key)
    if fn is None:

        def _run(p, c, g, m, _d=int(dim)):
            return _harmonic_extension_jax(p, c, _d, g, m)

        fn = _HARMONIC_JIT[key] = jax.jit(_run)
    return fn(pts, jnp.asarray(cells), given, prescribed)


def harmonic_extension(
    domain: Any, boundary_displacement: np.ndarray, *, prescribed: np.ndarray | None = None
) -> np.ndarray:
    r"""Harmonically extend a **boundary** displacement into the mesh interior (ALE mesh motion).

    Solves the vector Laplace problem :math:`\nabla^2 d = 0` in the interior with :math:`d` fixed to
    ``boundary_displacement`` on :math:`\partial\Omega` (one scalar solve per coordinate, sharing the
    factorization).  This is the standard way to move an FE mesh when its boundary moves: interior nodes
    follow the boundary *as smoothly as possible*, which keeps elements well-shaped far longer than
    rigidly dragging them.  A boundary field that is already **affine** (:math:`d = A x + b` -- a uniform
    expansion, translation, or shear) extends to exactly that affine field in the interior (an affine
    field is harmonic), so those motions are reproduced to machine precision.

    Args:
        domain: A meshed 2-D/3-D simplicial ``jno`` domain.
        boundary_displacement: ``(n_vert, dim)`` array; **only its prescribed rows are read** (as
            Dirichlet data).  The remaining rows are ignored and overwritten by the harmonic solve --
            build a full-length array and set the prescribed rows to the desired motion (e.g. an
            interface velocity times ``dt``).
        prescribed: Boolean ``(n_vert,)`` mask of the vertices whose displacement is *given*.  Defaults
            to the geometric boundary, which is the ALE case.  Pass it when the motion is stated on an
            arbitrary region -- a geometry term ``coord.d(t) - v`` may name an interior region or a
            ``where=`` predicate just as well as a boundary, and then *those* vertices are the Dirichlet
            data and everything else (including the outer boundary) relaxes around them.

    Returns:
        ``(n_vert, dim)`` full displacement (given boundary rows, harmonically-extended interior); pass
            it
        straight to :func:`move_mesh`.  Host/NumPy + a SciPy sparse solve -- a structural mesh step,
            outside
        the differentiable trace.
        Reference: harmonic / Laplacian mesh motion, the simplest ALE mesh-update operator; e.g. Johnson
            &
        Tezduyar, *Mesh update strategies in parallel FE computations of flows with moving boundaries*,
        Comput. Methods Appl. Mech. Engrg. 119 (1994) 73-94 (§3).
    """
    import jax.numpy as jnp

    cells, dim = _mesh_cells(domain)
    pts = np.asarray(domain.mesh.points)[:, :dim]
    n = pts.shape[0]
    bd = np.asarray(boundary_displacement, dtype=np.float64)
    if bd.shape != (n, dim):
        raise ValueError(
            f"harmonic_extension: boundary_displacement must be (n_vert, dim) = ({n}, {dim}); got {bd.shape}. "
            "Build a full-length array and set its boundary-vertex rows to the desired motion."
        )

    if prescribed is None:
        bfacets = _boundary_edges_from_triangles(cells) if dim == 2 else _boundary_faces_from_tets(cells)
        is_b = np.zeros(n, dtype=bool)
        is_b[unique_values(bfacets.reshape(-1))] = True
    else:
        is_b = np.asarray(prescribed, dtype=bool).reshape(-1)
        if is_b.shape != (n,):
            raise ValueError(f"harmonic_extension: prescribed must be a ({n},) boolean mask; got {is_b.shape}.")
        if not is_b.any():
            raise ValueError("harmonic_extension: `prescribed` selects no vertices — there is no data to extend.")
    if not (~is_b).any():
        return np.where(is_b[:, None], bd, 0.0)  # everything prescribed: nothing to extend

    # A thin host wrapper over the JAX core, rather than a second numpy+scipy implementation of the same
    # operator: two implementations of one solve is exactly the shape that drifts apart silently. The
    # existing affine-reproduction and maximum-principle tests are therefore the acceptance bar for the
    # traced path too.
    return np.asarray(
        _harmonic_extension_compiled(jnp.asarray(pts), cells, dim, jnp.asarray(bd), jnp.asarray(is_b)),
        dtype=np.float64,
    )


def move_mesh(domain: Any, displacement: np.ndarray, *, copy: bool = True, check: bool = True) -> Any:
    """Move the mesh vertices by a per-vertex ``displacement`` (an ALE mesh motion), **keeping the
    connectivity**.  Returns the deformed domain (ready for ``jno.fem``); its boundary changes shape.

    Because the topology is unchanged, a nodal solution field stays attached to its (now-moved) vertices
    -- **no** :func:`transfer_solution` is needed, unlike after a :func:`remesh_with_mmg`.  Use this for
    the *smooth* part of a free-boundary march; once the accumulated motion distorts the mesh too much
    (``check`` trips, or element quality drops), ``remesh_with_mmg`` + ``transfer_solution`` instead.

    Args:
        domain: A meshed 2-D/3-D simplicial ``jno`` domain.
        displacement: ``(n_vert, dim)`` per-vertex displacement -- typically :func:`harmonic_extension`
            of a boundary motion, so the interior follows smoothly.
        copy: Return a moved copy (``True``, default) or mutate ``domain`` in place (``False``).
        check: If ``True`` (default), raise if the motion **inverts or collapses** any element (a
            tangled mesh would silently give a wrong solve -- house rule: fail loud).  Pass ``False``
            only if you validate element quality yourself.

    Returns:
        The deformed domain.
        Scope / limitations (fail-loud, each a later extension)
        - **Connectivity-preserving** only -- large boundary motion eventually tangles; the recovery is
            an: outer remesh + transfer, not this call (:func:`run_mesh_motion` does that under
            ``adapt=``).
        - **Boundary sub-tags re-derive from the domain's spatial predicates on the moved coordinates.**
            A: predicate pinned to a fixed location (e.g. ``x == 1``) will *not* follow an edge that
            moved past it; the moving surface should be tagged by a predicate that tracks it, or driven
            through the outer loop.
    """
    cells, bfacets, dim = _mesh_boundary_facets(domain)
    pts = np.asarray(domain.mesh.points)[:, :dim].astype(np.float64)
    disp = np.asarray(displacement, dtype=np.float64)
    n = pts.shape[0]
    if disp.shape != (n, dim):
        raise ValueError(f"move_mesh: displacement must be (n_vert, dim) = ({n}, {dim}); got {disp.shape}.")
    new_pts = pts + disp

    if check:
        old_m = _signed_simplex_measures(pts, cells, dim)
        new_m = _signed_simplex_measures(new_pts, cells, dim)
        floor = 1e-12 * float(np.median(np.abs(old_m)) or 1.0)
        tangled = int(np.sum((np.sign(new_m) != np.sign(old_m)) | (np.abs(new_m) <= floor)))
        if tangled:
            raise ValueError(
                f"move_mesh: the displacement inverts or collapses {tangled}/{cells.shape[0]} elements "
                "(the mesh would tangle). Take a smaller step, harmonic_extension the boundary motion into "
                "the interior, or remesh_with_mmg + transfer_solution instead of a connectivity-preserving move."
            )
    # The cells are the same, so each named volume region keeps its cells: without them a domain of named
    # bodies would lose the bodies' names on the moved mesh.
    cell_refs, ref_names = _material_refs(domain, cells.shape[0], dim)
    return _domain_from_arrays(domain, new_pts, cells, bfacets, copy=copy, cell_refs=cell_refs, ref_names=ref_names)


# ---------------------------------------------------------------------------
# Driver -- the outer adaptive loop
# ---------------------------------------------------------------------------
@dataclass
class AdaptSpec:
    """Controls for the adaptive-FEM loop (``FEM.solve(adapt=...)``).

    Attributes:
        theta: Dörfler bulk-marking fraction (0..1).
        max_iters: Maximum number of refine-solve rounds.
        refine_factor: Local edge-size reduction applied to marked cells each round.
        tol: Stop early once the global error estimate falls below this (optional).
        max_dofs: The DOF budget (optional): every unknown of the assembled system (``fem.dofs``), so a
            vector field counts each component, a Taylor-Hood P2/P1 pair about nine per vertex in 2-D,
            and a complex field its real and imaginary halves. Held within ``_DOF_BUDGET_TOL`` (20 %):
            the mesher cannot hit a count exactly, so each remesh is counted before it is applied and
            redone with a corrected target if it misses, and one that cannot be brought under ``1.2 *
            max_dofs`` raises. Steady: the loop stops once a mesh reaches the budget, and no round grows
            past it. Transient: the constant size every remesh holds (default: the starting DOF count).
        eps: Relative-change convergence tolerance: stop once the round's figure of merit stops changing
            by more than ``eps`` between successive rounds (optional). The figure of merit is the ZZ
            estimate for the forward driver (:func:`run_adaptive_solve`) and the recovered parameter for
            the inverse driver (:func:`run_adaptive_inverse`). A **plateau detector** ("the answer has
            stopped moving as I refine"), not a certified error bound -- the lever for more accuracy is
            the ``max_dofs`` / ``max_iters`` budget. Requires two consecutive rounds under ``eps``
            (patience) so a single flat step does not stop the loop prematurely.
        anisotropic: If ``True``, refine the forward loop with an :func:`hessian_metric` (stretched
            elements aligned to the solution's curvature) grown by ``refine_factor``× vertices per
            round, instead of isotropic ZZ + Dörfler marking. Far fewer DOFs for directional features
            (layers, fronts); 2D and 3D scalar. ``hmin`` / ``hmax`` bound the edge sizes. Metric-based
            DOF control is approximate, so ``max_dofs`` is held within 20 % (see there).
        hmin, hmax: Edge-size window for the anisotropic metric (defaults derive from the mesh).
        every: **Transient only** (``FEM.solve(adapt=...)`` on a ``u.t`` problem): remesh every
            ``every`` time steps, carrying the state across each remesh (:func:`transfer_solution`).
            Between remeshes the march is the ordinary differentiable stepper; smaller = the mesh tracks
            a fast feature more tightly, larger = cheaper. Ignored by the steady loop.
        metric_field: **Transient multifield only**: the index of the coupled field whose curvature
            drives the anisotropic metric (which feature the mesh tracks) — first-appearance order in
            the ``jno.fem`` constraints. Default 0. A vector and/or higher-order (P2) metric field is
            reduced to a scalar **per-vertex magnitude** for the (scalar) ZZ / Hessian estimator.
            (Refining on *all* fields at once — metric intersection — is a later refinement.)

    Attributes:
        theta: Dörfler bulk-marking fraction (h-adaptivity).
        max_iters: maximum refine-solve (or relocation) rounds.
        refine_factor: local edge-size reduction of marked cells.
        tol: stop once the global error estimate falls below this.
        max_dofs: DOF budget.
        eps: stop once the round's figure of merit moves less than this.
        anisotropic: Hessian-metric refinement instead of isotropic ZZ + Dörfler.
        hmin: smallest allowed edge length.
        hmax: largest allowed edge length.
        every: transient only, adapt every this many steps.
        alpha: moving meshes only, re-triangulation threshold.
        metric_field: transient multi-field only, the field driving the metric.
        criterion: a traced expression marking cells to refine or enrich.
        split: split marked quadrilaterals/hexahedra with hanging nodes (``jno.solve.refine``).
        enrich: p-adaptivity on a fixed mesh (``jno.solve.enrich``).
        relocate: r-adaptivity, moving vertices (``jno.solve.relocate``).
        quality_floor: relocation, minimum ``|det J|`` a step may leave.
        lr: relocation by descent, base step.
        ma_relax: relocation by Monge–Ampère, relaxation steps.
        ma_dt: relocation by Monge–Ampère, pseudo-time step.
        escalate_growth: DOF growth per escalation round.
        escalate: fall back to h-refinement when relocation leaves the error above this.
        relocate_method: ``"descent"`` or ``"monge_ampere"``.
        remesh_spec: the h-refinement spec used by ``escalate``.
        objective: what relocation equidistributes (``"equidistribution"`` or an expression).
    """

    theta: float = 0.5
    max_iters: int = 8
    refine_factor: float = 2.0
    tol: float | None = None
    max_dofs: int | None = None
    eps: float | None = None
    anisotropic: bool = False
    hmin: float | None = None
    hmax: float | None = None
    every: int = 5
    alpha: float | None = None
    """**Moving meshes only**: re-triangulate the moved NODES every ``every`` steps and keep the
    triangles whose circumradius is below ``alpha`` x the starting mean edge length -- the alpha shape.

    This is the remeshing step of the Particle Finite Element Method (Idelsohn, Oñate & Del Pin, IJNME
    61 (2004) 964-989; alpha shapes: Edelsbrunner & Mücke, ACM TOG 13 (1994) 43-72). Unlike the mesher,
    it keeps every node where the motion left it and only re-decides which nodes form elements -- so the
    TOPOLOGY can change: two bodies whose gap closes below about ``2 alpha h`` become one mesh, which is
    how droplets meshed as separate bodies in a void merge. What :func:`jno.solve.remesh` sets from
    ``alpha=``.
    """
    metric_field: int = 0
    criterion: Any = None
    """Refine on a **traced expression** instead of the recovery error estimator.

    Any jNO expression of the solution and the coordinates: ``jno.np.abs(ui.x)`` for a gradient
    detector, ``phi * (1 - phi)`` for a phase-field interface, ``jno.np.abs(uy.x - ux.y)`` for 2-D
    vorticity, ``d._by_region({...})`` to refine a material. It needs **no test function** -- one is
    supplied internally (:func:`_criterion_weak_term`), because a criterion is a field, not an equation.

    This is how refinement is specified in production AMR codes, which mark on physical quantities
    rather than on an error estimate. Marking (``theta``), sizing (``refine_factor``) and the remesh
    mechanism are unchanged, so a criterion composes with everything else on this spec.
    """
    split: bool = False
    """Switch the h-adaptive loop from **remeshing** to **local refinement with hanging nodes**: split
    each marked cell into 4 (a quadrilateral) or 8 (a hexahedron) rather than rebuilding the mesh at a
    finer size field. What :func:`jno.solve.refine` sets.

    A different algorithm, not a setting on the same one. Remeshing re-runs the mesher, so it needs a
    geometry to rebuild from and produces a mesh that does not nest inside the old one; splitting needs
    neither, works on a mesh loaded from a file, and keeps every existing node and its value. For
    **hexahedra it is the only option** -- no general all-hex mesher exists, so there is nothing to
    remesh to.

    The price is that the mesh stops being conforming, and the nodes left hanging on a coarse facet are
    constrained to it (:mod:`jno.utils.solver.fem_refine`). ``theta``, ``criterion``, ``max_iters``,
    ``max_dofs``, ``tol`` and ``eps`` all mean exactly what they do for remeshing; ``refine_factor``
    does not apply, because a split halves the cell by construction.
    """
    # --- p-adaptivity (enrichment on a fixed mesh) ----------------------------------------------------
    enrich: bool = False
    """Switch ``FEM.solve(adapt=...)`` from h- or r-adaptivity to **p-adaptivity**: raise the local
    polynomial order by switching on interpolation covers at the marked NODES, leaving the mesh --
    points, cells, connectivity -- untouched. Requires a field declared ``space="cover"``.

    This is the one adaptivity here that changes the *space* rather than the geometry, and the reason
    it is cheap is the partition of unity: an enriched node beside an unenriched one already blends
    correctly, so switching a node on needs no constraint equations and no interface bookkeeping. A
    hierarchical p-basis would have to reconcile edge modes wherever the order changes.

    ``theta``, ``criterion``, ``max_iters``, ``max_dofs``, ``tol`` and ``eps`` mean exactly what they
    do for remeshing, except that marking is per NODE rather than per cell -- p-refinement decides
    where to add DOFs, not where to split. ``refine_factor`` does not apply. Compose with
    :attr:`split` in successive ``fem.solve`` calls for hp.

    A FRESH loop starts from plain P1 -- an unmasked ``space="cover"`` field is enriched everywhere,
    and a loop that begins maximal has nothing left to select. A SECOND call resumes from the mask the
    first one left, so two budgeted runs compose. There is deliberately no "enrich this fraction up
    front" knob: which nodes that would pick is a question about the mesh's node ORDER, not about the
    solution, and a starting space chosen by node index is not a choice anyone can defend. The first
    round costs one P1 solve, which is what an h-adaptive loop pays too."""

    # --- r-adaptivity (mesh relocation) --------------------------------------------------------------
    relocate: bool = False
    """Switch ``FEM.solve(adapt=...)`` from h-refinement (add elements) to **r-adaptivity**: relocate the
    mesh vertices tagged with :meth:`Variable.trainable` so the mesh equidistributes the solution's
    features, at fixed connectivity and no new DOFs. Requires at least one coordinate tagged
    ``domain.variable(region)[i].trainable()`` before ``jno.fem`` (else it raises). See
    :func:`run_adaptive_relocate`; :attr:`relocate_method` picks *how* the vertices move."""
    quality_floor: float = 0.1
    """``relocate_method="descent"`` only: a step is backtracked (halved) until no element's ``|det J|``
    falls below this fraction of the initial worst element — the mesh-validity line search that keeps the
    descent from tangling (a stock optimiser / a barrier alone cannot guarantee this on stiff problems).
    Unused by ``"monge_ampere"``, which needs no line search."""
    lr: float = 3e-3
    """``relocate_method="descent"`` only: base step size for the RMS-normalised gradient descent."""
    ma_relax: int = 60
    """``relocate_method="monge_ampere"`` only: relaxation iterations per outer round (McRae et al. §3.1).
    Each is one Poisson solve against a pre-factorized constant matrix, so these are cheap. The relaxation
    is explicit in :attr:`ma_dt`, so more is not monotonically better — see :func:`jno.solve.relocate`."""
    ma_dt: float = 0.1
    """``relocate_method="monge_ampere"`` only: the relaxation pseudo-step ``Δt`` of eq. (3.7). Larger
    converges faster and can overshoot; the nonlinearity is carried entirely by this outer relaxation."""
    escalate_growth: float = 1.2
    """Relocation only: the factor the vertex budget grows by at each :attr:`escalate`. Capped by
    :attr:`max_dofs` when that is set.

    The default is the largest growth measured to survive the default cadence. An escalated mesh is
    finer, so it accumulates more strain between adaptation rounds, and past some refinement it tangles
    before the next round can relieve it. On the 600 W melt ball (74 nodes, ``every=20``, 800 steps):
    growth 1.2 (-> 112 nodes) completes; growth 1.5 (-> 125 nodes) tangles at ``every=20`` and
    ``every=10``, and completes only at ``every=5``. Refine harder than this and shorten ``every`` to
    match."""
    escalate: float | None = None
    """Relocation only: **escalate from r- to h-adaptivity** when the mesh can no longer represent the
    solution, measured as the p90 of :func:`_interp_error_indicator` — the P1 interpolation error
    relative to the field's range. ``None`` (the default) never escalates: relocation holds the node
    set for the whole march. A value such as ``0.2`` means "if 10 % of cells misrepresent the field by
    more than 20 % of its span, stop moving nodes and add some", which then takes the anisotropic
    ``mmg`` path so the new elements are stretched along the feature rather than shrunk in every
    direction.

    This is deliberately **not** a shape-quality floor. On an anisotropically adapted mesh an isotropic
    quality measure is anti-correlated with the mesh being good (see :func:`_interp_error_indicator`),
    so escalating on one refines a mesh that is already right."""
    relocate_method: str = "descent"
    remesh_spec: Any = None
    """Set by :meth:`remesh`: an h-adaptive spec to interleave into a relocation march."""
    """Relocation only: *how* the mesh is moved. ``"descent"`` — the default here and the default
    :func:`jno.solve.relocate` builds — walks the vertices down :attr:`objective` with a mesh-validity
    line search. ``"monge_ampere"`` instead solves a Monge-Ampère equation for a mesh potential ``φ`` and
    takes the mesh as ``x = ξ + ∇φ`` (:func:`_monge_ampere_displacement`): no descent, no line search, and
    non-folding by construction because the displacement is a gradient (for the *whole* map — see that
    function on what holding a subset costs). With it, ``objective`` is only a *diagnostic* and ``lr`` /
    ``quality_floor`` are unused.

    Descent is the default **on the measured answer**, not on convergence rate. Monge-Ampère does converge
    in far fewer rounds (3-6 against 30) and reaches a comparable equidistribution defect, but on the
    Allen-Cahn front the suite measures it loses on accuracy and wrecks element quality: rel-L2 8.879e-02
    against descent's 3.951e-02 (uniform 1.096e-01), min element quality 0.160 against 0.503. See
    :func:`jno.solve.relocate` for the full table and the ``relax_step`` control that recovers part of it.
    (This docstring previously claimed the opposite of all of that.)"""

    def remesh(self, **kwargs: Any) -> "AdaptSpec":
        """Interleave h-adaptivity into this relocation march -- ``relocate(...).remesh(criterion=...)``.

        Relocation moves a FIXED node set, so when the mesh has to stretch further than its elements
        allow there is nothing it can do: ``quality_floor`` is a line search that rejects the step, and
        rejecting a step never adds a node. This says what "too far" means, in the same traced language
        the objective is written in, and remeshes when it happens::

            fem.solve(adapt=jno.solve.relocate(objective=through, max_iters=200)
                                     .remesh(criterion=lambda d: jno.le(d.cell_aspect(), 2.0)))

        The criterion is checked after every descent round and must be a **mesh-geometry** condition
        (it is evaluated on the moved vertices, with no solve). Takes the same arguments as
        :func:`jno.solve.remesh`.

        Args:
            **kwargs: the :func:`jno.solve.remesh` options (``criterion=``, ``theta=``, ``max_iters=``,
                ``refine_factor=``, ``hmin=``, ``hmax=``, ...).

        Returns:
            AdaptSpec: a copy that interleaves the remeshing.
        """
        import copy as _copy

        from ...solve import remesh as _remesh_builder

        out = _copy.copy(self)
        out.remesh_spec = _remesh_builder(**kwargs)
        return out

    objective: Any = "equidistribution"
    """Relocation only: which mesh functional
    to descend. ``"equidistribution"`` (default) is :func:`_equidistribution_jax`, the scale-free
    equidistribution defect of an arclength monitor; ``"huang"`` is :func:`_huang_ea_jax`, Huang's
    equidistribution+alignment functional with the same (isotropic) monitor; ``"energy"`` is the form's
    Ritz functional ``a(u,u) - 2 l(u)`` (:func:`_ritz_weak_terms`), the energy-norm error up to a constant.

    It may instead be a **weak-form expression**, assembled exactly as ``criterion=`` is (same test
    symbol and region recovery) and summed to a scalar. The three strings are mesh-QUALITY functionals
    -- they read the solution only through a monitor -- so they cannot express a goal that names the
    physics. An expression can: ``inner(u, n) ** 2`` on a boundary region relocates that wall until the
    flow through it vanishes, which is a free surface. Volume and boundary regions both assemble; the
    facet normals move with the vertices, so ``n`` in such an expression is the normal of the CURRENT
    mesh rather than the one it started on."""


# Consecutive rounds that must satisfy ``eps`` before the loop stops on convergence.
# Two, not one: a single flat step can be a false plateau (e.g. two coarse rounds that
# barely move the answer before it jumps again), which would stop the loop far too early.
_EPS_PATIENCE = 2


def _rel_change(cur: Any, prev: Any) -> float:
    """Relative L2 change ``||cur - prev|| / ||cur||`` between two (array-like) values."""
    c = np.atleast_1d(np.asarray(cur, dtype=float)).reshape(-1)
    p = np.atleast_1d(np.asarray(prev, dtype=float)).reshape(-1)
    denom = float(np.linalg.norm(c))
    diff = float(np.linalg.norm(c - p))
    return diff / denom if denom > 0.0 else diff


def _solve_vertex_values(fem: Any, solve_fn: Any = None, *, allow_vector: bool = False, **kwargs: Any) -> np.ndarray:
    """Solve ``fem`` and return the nodal solution at the mesh vertices -- complex-valued if the form is
    complex.

    Scalar P1 returns all DOFs as ``(n_vertices,)``; a higher-order scalar field (e.g. P2/TET10) returns
    its **vertex** DOFs (the first ``n_vertices`` entries, which are nodal). With ``allow_vector=True`` a
    P1 **vector** field returns its node-major nodal values reshaped to ``(n_vertices, vec)`` (which the ZZ
    estimator sums over components); without it -- and for a higher-order vector field, whose vertex DOFs
    are not a simple prefix -- a vector problem is rejected (refine on a scalar readout instead)."""
    return _vertex_view(np.asarray(fem.solve(solve_fn, **kwargs)).reshape(-1), fem, allow_vector=allow_vector)


def _cover_block_stride(fem: Any) -> int:
    """``1 + dim`` if the field is an interpolation cover, else ``1`` -- the DOFs one node carries.

    Needed because a cover field's DOFs **interleave**: node ``i`` owns its value and then its ``dim``
    cover coefficients, so the nodal values are every ``blk``-th entry. The "a higher-order scalar
    keeps its vertex values in the first ``n_vert`` DOFs" convention that :func:`_vertex_view` applies
    to a P2 field reads a mixture of values and cover coefficients here -- silently, since the slice
    has the right length. Detected from the term list, which is where ``space='cover'`` is declared.
    """
    cons = getattr(fem, "_constraints", None)
    if not cons:
        return 1
    if not any(str(getattr(n, "space", "")).lower() == "cover" for c in cons for n in _walk_trials(c)):
        return 1
    from .fem_cover import cover_block

    return int(cover_block(int(fem.domain.dimension)))


def _vertex_view(sol: np.ndarray, fem: Any, *, allow_vector: bool = False) -> np.ndarray:
    """The vertex part of an already-computed solution vector.

    Split out of :func:`_solve_vertex_values` so a caller that needs BOTH the full DOF vector and its
    vertex view -- a traced criterion is assembled on the full vector, while the estimator wants the
    vertex one -- gets them from a single solve instead of solving the problem twice per round.
    """
    from jno._fem import _infer_vec, _trial_spaces  # local: fem_adapt is loaded lazily by the domain

    sol = np.asarray(sol).reshape(-1)
    n_vert = int(np.asarray(fem.domain.mesh.points).shape[0])
    vec = _infer_vec(fem._constraints) if getattr(fem, "_constraints", None) else 1
    blk = _cover_block_stride(fem)
    if blk > 1:  # interleaved (value, cover...) per node -- the values are every blk-th entry
        if vec == 1 and sol.shape[0] >= n_vert * blk:
            return sol[: n_vert * blk : blk]
        if vec != 1 and allow_vector and sol.shape[0] >= n_vert * blk * vec:
            return sol[: n_vert * blk * vec].reshape(n_vert, blk, vec)[:, 0, :]
        raise NotImplementedError(
            f"space='cover' with vec={vec}: got {sol.shape[0]} DOFs for {n_vert} nodes at {blk} DOFs "
            "per node per component, which is not the interleaved cover layout this reads."
        )
    if vec != 1:
        if allow_vector and sol.shape[0] == n_vert * vec:
            return sol.reshape(n_vert, vec)  # node-major P1 vector: (n_vert, vec), one column per component
        raise NotImplementedError(
            f"The ZZ estimator supports a scalar field or a P1 vector field; got a vector field (vec={vec})"
            f"{' with a non-P1 DOF layout' if allow_vector else ''}. Refine per component or on a scalar readout."
        )
    if sol.shape[0] == n_vert:
        return sol
    if sol.shape[0] > n_vert:
        # Only higher-order LAGRANGE keeps its P1 vertices as ids 0..n_vert-1 (`_promote_to_degree`).
        # Every other scalar space jNO has orders its DOFs differently -- Hermite carries value and
        # both derivatives per vertex with the VALUE at 3*v, Argyris six per vertex, P0 one per CELL
        # and no vertex value at all -- so slicing the first n_vert entries returns unrelated numbers
        # of the right length and finite value, and the estimator then refines on them. Guard on the
        # SPACE, not on the DOF count.
        _spaces = _trial_spaces(fem._constraints) if getattr(fem, "_constraints", None) else {"Lagrange"}
        _bad = sorted(sp for sp in _spaces if sp != "Lagrange")
        if _bad:
            raise NotImplementedError(
                f"the ZZ / Hessian estimator reads VERTEX values, and the {', '.join(_bad)} space does "
                f"not store them as its first {n_vert} DOFs (only higher-order Lagrange does). Adapting "
                "on this field would refine on a reinterpretation of unrelated DOFs. Drive the "
                "refinement from a Lagrange readout of the solution instead -- FEM.solve(adapt=...) "
                "takes a `criterion` expression."
            )
        return sol[:n_vert]  # higher-order Lagrange: the first n_vert DOFs are the vertex values
    raise NotImplementedError(f"got {sol.shape[0]} DOFs for {n_vert} vertices (fewer than one per vertex).")


def run_adaptive_solve(fem: Any, spec: AdaptSpec, *, solve_fn: Any = None, **kwargs: Any) -> np.ndarray:
    """Drive ``FEM.solve(adapt=spec)``: ``solve -> estimate -> mark -> refine`` in a loop.

    The domain (``fem.domain``) is remeshed **in place** each round and the constraints
    re-assembled on the refined mesh (they reference the domain, so re-tracing picks up
    the new nodes).  Returns the solution on the final adapted mesh.  On return, ``fem``
    and its domain refer to that final mesh and ``fem.adapt_history`` holds the per-round
    trace ``{n_dofs, estimate, n_marked}``.

    Requires ``fem`` to have been built by :func:`jno.fem` (so its constraint recipe was
    retained); a hand-constructed ``FEM`` has no recipe to re-assemble.

    ``n_dofs`` and ``max_dofs`` count DOFs (``fem.dofs``), not vertices. With a budget, a round's growth is
    capped so its mesh stays within 20 % of ``max_dofs`` (:func:`_remesh_holding_dofs`), and the loop stops
    after the round the budget sized. ``split`` (hanging-node refinement) has no size to steer, so there
    the budget only stops the loop, and the last split may overshoot it.
    """
    import jno

    if fem._constraints is None:
        raise ValueError("FEM.solve(adapt=...) requires a FEM built by jno.fem(...) (its constraint list is retained).")
    if spec.split and spec.anisotropic:
        raise NotImplementedError(
            "jno.solve.refine() splits cells isotropically -- a quadrilateral into 4, a hexahedron into 8 "
            "-- so there is no direction for an anisotropic metric to stretch them along. Use "
            "jno.solve.remesh(anisotropic=True) on a simplex mesh for directional adaptation."
        )

    d = fem.domain
    cons = fem._constraints
    kw = fem._fem_kwargs
    history: list[dict] = []
    if isinstance(_resolve_criterion(spec.criterion, d), Constraint) and float(spec.theta) != 0.5:
        raise ValueError(
            f"adapt(criterion=jno.le(...)/jno.ge(...), theta={spec.theta}): a constraint marks every cell "
            "that breaks it, so there is no bulk fraction to choose and `theta` would do nothing. Drop "
            "`theta`, or pass a plain expression if you want Dorfler marking."
        )
    cur = fem
    u = None
    prev_est = None
    n_converged = 0
    budget_bound = False  # did the DOF budget, rather than the round's growth, size the last remesh?
    for it in range(spec.max_iters):
        _full = np.asarray(cur.solve(solve_fn, **kwargs)).reshape(-1)
        # LAZY: a user `criterion=` replaces the recovery estimator entirely and reads the FULL vector,
        # so it needs no vertex view. Taking one unconditionally refused every multifield problem here
        # -- `_vertex_view` assumes a single trial function -- on a value that branch never uses.
        _needs_view = spec.criterion is None or spec.anisotropic
        u = _vertex_view(_full, cur, allow_vector=True) if _needs_view else None
        _crit = _resolve_criterion(spec.criterion, d)
        _is_constraint = isinstance(_crit, Constraint)
        # A ranking criterion drives the anisotropic metric itself (it used to be ignored there: the metric
        # was always the SOLUTION's Hessian, whatever the criterion said). It is a scalar field, so a vector
        # problem can then be adapted anisotropically too.
        _metric_from_criterion = spec.anisotropic and _crit is not None and not _is_constraint
        if u is not None and u.ndim == 2 and spec.anisotropic and not _metric_from_criterion:
            raise NotImplementedError(  # the anisotropic Hessian metric is scalar-only (a single Hessian field)
                "anisotropic (Hessian-metric) adaptation is scalar-only; use isotropic ZZ "
                "(AdaptSpec(anisotropic=False)) to refine a vector field, or pass a scalar criterion= to "
                "drive the metric."
            )
        if _is_constraint:
            # A CONSTRAINT criterion (`jno.le(d.cell_aspect(), 6.0)`) states a condition, not a ranking:
            # its signed margin is positive exactly on the cells that break it. Those are marked --
            # all of them, not a fraction -- and `nothing_marked` below then means "the condition holds
            # everywhere", which is the natural stopping rule and the reason no cadence argument exists.
            _margin = _criterion_margin(cur, _crit, _full, int(spec.metric_field))
            eta = np.maximum(_margin, 0.0)
            est = float(_margin.max()) if _margin.size else 0.0
        elif _crit is not None:
            # A user criterion REPLACES the recovery estimator: it says where to refine directly, which
            # is how production AMR actually marks (a density gradient, an interface, vorticity) rather
            # than by an error estimate. Everything downstream -- theta, refine_factor, the remesh
            # mechanism -- is untouched, so it composes with all of them.
            eta, est = _criterion_indicators(cur, _crit, _full, int(spec.metric_field))
        else:
            eta, est = zz_error_indicators(d, u)
        n_verts = int(np.asarray(d.mesh.points).shape[0])
        # DOFs, not vertices: `max_dofs` used to be compared with the vertex count, which a vector, P2 or
        # multifield problem exceeds several times over (a Taylor-Hood pair has ~9 DOFs per vertex).
        n_dofs = int(cur.dofs)
        if _is_constraint:
            marked = None if spec.anisotropic else np.flatnonzero(_margin > 0.0).astype(np.int64)
        else:
            marked = None if spec.anisotropic else dorfler_mark(eta, spec.theta)
        # points/cells for a refinement animation (connectivity changes each round). Recorded with the
        # mesh's OWN cells rather than through `_mesh_cells`, which requires simplices: recording a
        # quad mesh needs no such thing, and going through it made the h path refuse HERE, one stage
        # before the mesher that is the real limit -- with the relocation driver's name on the message.
        from .fem_native import mesh_cell_type as _mct

        _rec_cells = np.asarray(d.mesh.cells_dict[_mct(d, int(d.dimension))])
        history.append(
            {
                "n_dofs": n_dofs,
                "estimate": est,
                "n_marked": None if marked is None else int(marked.size),
                "points": np.asarray(d.mesh.points)[:, : int(d.dimension)].copy(),
                "cells": np.asarray(_rec_cells).copy(),
            }
        )

        # eps: the estimate stopped improving (plateau) for _EPS_PATIENCE rounds
        if spec.eps is not None and prev_est is not None:
            n_converged = n_converged + 1 if _rel_change(est, prev_est) < spec.eps else 0
        prev_est = est

        last = it == spec.max_iters - 1
        below_tol = spec.tol is not None and est < spec.tol
        # The budget is reached once the mesh has max_dofs DOFs -- or once the budget, rather than the
        # round's own growth, sized the mesh just solved on (the mesher lands within _DOF_BUDGET_TOL of it,
        # possibly just under, and another round would only re-mesh at the same size).
        over_budget = spec.max_dofs is not None and (n_dofs >= spec.max_dofs or budget_bound)
        plateaued = spec.eps is not None and n_converged >= _EPS_PATIENCE
        nothing_marked = marked is not None and marked.size == 0
        if last or below_tol or over_budget or plateaued or nothing_marked:
            break

        if spec.split:
            # Local refinement: split the marked cells and constrain the hanging nodes. No mesher, so
            # this is the branch a hexahedral mesh takes (there is nothing to remesh it to) and the one
            # that works on a mesh with no `shape` plan behind it.
            from .fem_refine import refine_domain

            refine_domain(d, marked, copy=False)
        elif spec.anisotropic:
            if _metric_from_criterion:
                if _criterion_is_geometric(_crit):
                    raise NotImplementedError(
                        "adapt(criterion=<per-cell geometry quantity>, anisotropic=True): a per-cell quantity "
                        "has no nodal field to build a Hessian metric from. Use the isotropic path "
                        "(anisotropic=False), or state it as a condition (jno.le/jno.ge)."
                    )
                u = _criterion_nodal(cur, _crit, _full, int(spec.metric_field))[:n_verts]
            if np.iscomplexobj(u):
                # The metric is a SCALAR estimator, so a complex solution is reduced to |u| here --
                # the same modulus the isotropic ZZ indicator and the transient driver already use.
                # It has to happen before `hessian_metric`: `recover_hessian` preserves the complex
                # dtype and the resulting H is complex SYMMETRIC but not Hermitian, which `eigh`
                # would silently diagonalise as a different matrix.
                #
                # |u| tracks magnitude features. A feature carried purely in the PHASE of an
                # otherwise flat-modulus field is invisible to it; metric intersection of Re and Im
                # is the fuller answer (see `hessian_metric`'s reference) and is not wired.
                u = np.abs(u)
            h_typ = _mean_edge_length(d)
            hmin = spec.hmin if spec.hmin is not None else h_typ / 50.0
            hmax = spec.hmax if spec.hmax is not None else h_typ * 2.0
            # target the vertex count directly (hessian_metric is calibrated per dimension); with a
            # budget, the round's growth is capped so its DOFs stay within tolerance of max_dofs
            target = n_verts * spec.refine_factor
            # a loose size gradation lets adjacent elements change size fast, which is what
            # permits the high aspect ratios that make anisotropic adaptation pay off
            if spec.max_dofs is not None:
                _, budget_bound = _remesh_holding_dofs(
                    d,
                    lambda nv, _u=u: hessian_metric(d, _u, target_complexity=nv, hmin=hmin, hmax=hmax),
                    count=_dof_counter(cur),
                    n_dofs=n_dofs,
                    budget=float(spec.max_dofs),
                    hold=False,
                    first_vertices=target,
                    hmin=hmin,
                    hmax=hmax,
                    hgrad=3.0,
                )
            else:
                metric = hessian_metric(d, u, target_complexity=target, hmin=hmin, hmax=hmax)
                _remesh_to_size(d, metric, copy=False, hmin=hmin, hmax=hmax, hgrad=3.0)
        else:
            size = size_field_from_marks(d, marked, refine_factor=spec.refine_factor)
            if spec.max_dofs is not None:
                # The marked field as it stands, unless it asks for more than the budget: then it is
                # coarsened as a whole (the marked pattern kept) until it fits. The window is the one the
                # mesher would derive from the field itself, unless the spec sets one.
                _lo = spec.hmin if spec.hmin is not None else 0.5 * float(size.min())
                _hi = spec.hmax if spec.hmax is not None else 2.0 * float(size.max())
                _, budget_bound = _remesh_holding_dofs(
                    d,
                    lambda nv, _s=size: _hold_vertex_budget(d, _s, target=nv, hmin=_lo, hmax=_hi, shrink_only=True),
                    count=_dof_counter(cur),
                    n_dofs=n_dofs,
                    budget=float(spec.max_dofs),
                    hold=False,
                    first_vertices=_vertex_count_model(d)(size),
                )
            else:
                _remesh_to_size(d, size, copy=False)  # mutate the domain in place
        # Re-materialize custom coordinate-predicate tags on the refreshed mesh so that
        # surface-integral terms -- Neumann / Robin / absorbing boundary conditions -- re-derive on
        # the new boundary facets. (Dirichlet already re-resolves geometrically via its location
        # function; without this the flux terms reference stale nodes and silently vanish, leaving a
        # homogeneous problem after the first remesh.)
        for _name, _pred in list(getattr(d, "_tag_predicates", {}).items()):
            d.tag(_name, _pred)
        d.__dict__.pop("_gauge_pin_coords", None)  # same reason as the relocation driver above
        cur = jno.fem(cons, **kw)  # re-assemble the same problem on the refined mesh

    # rebind the caller's FEM to the final adapted state so fem.points / A / b match ``u``
    fem.__dict__.update(cur.__dict__)
    fem.adapt_history = history
    # A higher-order Lagrange field has more DOFs than vertices: return the whole field (the vector
    # `fem.dofs` counts and `fem.eval` reads), not the vertex view the estimator worked on.
    if u is None:
        # A criterion run kept the vertex view lazy inside the loop. The caller still gets the solution on
        # the final mesh: its vertex view, or the whole vector where the view is refused (multifield).
        try:
            u = _vertex_view(_full, cur, allow_vector=True)
        except NotImplementedError:
            return _full
    if _cover_block_stride(cur) == 1 and np.size(u) != _full.size:
        return _full
    return u


def run_adaptive_enrich(fem: Any, spec: AdaptSpec, *, solve_fn: Any = None, **kwargs: Any) -> np.ndarray:
    """p-adaptive loop: enrich the marked NODES, keep the mesh.

    Structurally the same round as :func:`run_adaptive_solve` -- solve, estimate, mark, rebuild via
    ``jno.fem(cons, **kw)`` -- with two differences that follow from changing the space instead of
    the geometry:

    * marking is per NODE (``dorfler_mark`` is index-agnostic, so it takes the nodal indicator
      directly) rather than per cell;
    * instead of remeshing, the round stashes the enrichment mask on the domain and lets the
      assembler widen the space, the same seam ``refine_domain`` uses for hanging nodes.

    Because the mesh never changes, there is no field transfer between rounds and the DOF *nodes*
    are identical throughout -- only how many coefficients each carries changes.
    """
    import jno

    if fem._constraints is None:
        raise ValueError(
            "FEM.solve(adapt=jno.solve.enrich(...)) requires a FEM built by jno.fem(...): the loop "
            "re-assembles the same constraint list each round on the widened space, and a "
            "hand-constructed FEM has no recipe to re-assemble."
        )
    d = fem.domain
    cons, kw = fem._constraints, fem._fem_kwargs
    n_vert = int(np.asarray(d.mesh.points).shape[0])
    if not any(str(getattr(n, "space", "")).lower() == "cover" for c in cons for n in _walk_trials(c)):
        raise ValueError(
            "jno.solve.enrich(...) needs a field declared with space='cover': p-adaptivity switches "
            "that field's interpolation covers on and off per node, and a plain Lagrange field has "
            "none to switch. Declare it as d.fem_symbols(space='cover')."
        )

    # `tol` and `eps` both read the global estimate, and with the DEFAULT estimator that number cannot
    # move: the ZZ recovery is built from the vertex values (`zz_error_indicators` takes `u_vertex` and
    # differentiates the P1 basis), so it never sees a cover coefficient -- and cover coefficients are
    # what enrichment adds. Measured on the heat-plate problem: the estimate reads 1.1965e+00 in EVERY
    # round, bit-identical, while the true L2 error falls 1.948e-02 -> 8.480e-04 across six rounds.
    #
    # A frozen estimate does not make these knobs merely useless, it makes them wrong in opposite
    # directions: `tol` can never be crossed that was not already crossed at round 0, and `eps` sees a
    # relative change of exactly 0.0 every round, so it declares a plateau after `_EPS_PATIENCE` rounds
    # and stops a loop that is still converging. Refuse them rather than let either happen quietly. A
    # user `criterion=` is a different matter -- it is whatever the caller wrote, and it is their
    # business whether it moves -- so this guard is scoped to the built-in estimator.
    if spec.criterion is None:
        raise ValueError(
            "jno.solve.enrich(criterion=...) is required. The recovery estimator that would be the "
            "obvious default is blind here -- it reconstructs a gradient from the VERTEX VALUES, and "
            "enrichment lives in the cover coefficients -- so it reports a number anti-correlated "
            "with the error. See jno.solve.enrich for the measurements and a worked criterion."
        )
    if spec.tol is not None or spec.eps is not None:
        raise NotImplementedError(
            "jno.solve.enrich(tol=/eps=) has nothing to compare against. `estimate` is the norm of "
            "whatever drives the marking, and a criterion is a FIELD MAGNITUDE, not an error: measured "
            "on a plate problem it rose 4.2967e+01 -> 4.3068e+01 across eight rounds while the true L2 "
            "error fell by a factor of three. `eps` would read that as a plateau and stop a converging "
            "loop; `tol` would compare against a number with no relation to accuracy. Bound the run "
            "with `max_iters`/`max_dofs` instead."
        )

    # RESUME from whatever enrichment the domain already carries. A second `enrich` call continues
    # where the first stopped instead of throwing its covers away, which is what makes budgeted runs
    # composable -- `enrich(max_dofs=A)` then `enrich(max_dofs=B)` lands where one run to B would.
    # An absent mask means a FRESH run, and that starts from plain P1 by design: a `space="cover"`
    # field with no mask is already enriched everywhere, and a loop that begins maximal has nothing
    # left to select. That asymmetry is the honest one -- resume a selection, do not resume a space.
    _prev = getattr(d, "_fem_enriched_nodes", None)
    _prev = np.asarray(_prev, dtype=bool).reshape(-1) if _prev is not None else None
    mask = _prev.copy() if (_prev is not None and _prev.size == n_vert) else np.zeros(n_vert, dtype=bool)
    d._fem_enriched_nodes = mask.copy()
    history: list[dict] = []
    # Skip the opening rebuild when the caller's FEM was already assembled against THIS mask -- which
    # is precisely the resumed run, since the mask it resumes from is the one the caller last built
    # with. Proven by the stamp the assembler leaves, not inferred from the mask sitting on the domain
    # (a caller may write that attribute between builds, and then the stale operator would be wrong).
    #
    # A round's rebuild is the loop's dominant cost and it is NOT amortised by JAX's compile cache:
    # `compress_eager` drops explicit zeros, so the operator's nnz depends on WHICH DOFs the mask pins,
    # every round presents new shapes, and XLA lowers the assembly afresh (~10 lowerings a round).
    # Measured on 2-D Poisson, 640-6106 vertices, the rebuild is a flat 60-65% of wall regardless of
    # size. Keeping the zeros makes nnz mask-independent and the recompiles vanish -- and is a LOSS at
    # scale: at 18k padded DOFs the operator doubles (2.7 -> 5.8 MiB) and the extra matvec work costs
    # more than the compiles saved (solves 0.79 -> 1.34 s, total 2.26 -> 2.61 s). So the cost stands
    # deliberately; removing it needs the pins applied as a projector in the matvec rather than by
    # elimination, which is a different design and not a tuning knob.
    _built = getattr(d, "_fem_cover_mask_built", None)
    reused = _built is not None and np.asarray(_built).shape == mask.shape and np.array_equal(_built, mask)
    cur = fem if reused else jno.fem(cons, **kw)
    u = None
    prev_est, n_converged = None, 0

    for it in range(spec.max_iters):
        _full = np.asarray(cur.solve(solve_fn, **kwargs)).reshape(-1)
        u = _vertex_view(_full, cur, allow_vector=True)
        fld = int(spec.metric_field)
        stride = max(1, int(np.asarray(cur.field_points[fld]).shape[0]) // max(n_vert, 1))
        g = _criterion_nodal(cur, spec.criterion, _full, fld, stride=stride)
        g = np.asarray(g).reshape(-1)[:n_vert]
        est = float(np.sqrt(np.sum(g**2)))
        # The padded layout is UNIFORM -- every node owns cover slots whether or not it is enriched --
        # so `cur.dofs` is the same number every round, and reporting it would make both the history
        # and `max_dofs` meaningless. What grows is how many of those DOFs are FREE: an unenriched
        # node has its cover slots pinned (the Dirichlet mechanism), and the eliminated system is that
        # much smaller. So the count here is the ACTIVE one, and `max_dofs` budgets against it.
        _pins = getattr(d, "_fem_native_dirichlet_pairs", None) or []
        n_dofs = int(cur.dofs) - len({int(i) for i, _ in _pins})
        # Bulk-mark over the UNENRICHED nodes only. h-refinement can mark on the whole field because
        # splitting a cell drops its indicator, so the next round ranks different cells; enriching a
        # node does not move a geometric criterion at all, so marking globally would re-mark the same
        # top nodes every round, find nothing fresh, and stop after one. Zeroing what is already
        # enriched asks the question the round is actually asking -- which of the REMAINING nodes
        # carry theta of the error still on the table -- and makes the loop progressive.
        marked = dorfler_mark(np.where(mask, 0.0, g), spec.theta)  # index-agnostic: nodal in, nodal out
        history.append(
            {
                "n_dofs": n_dofs,
                "estimate": est,
                "n_enriched": int(mask.sum()),
                "n_marked": int(marked.size),
                "points": np.asarray(d.mesh.points)[:, : int(d.dimension)].copy(),
                "enriched": mask.copy(),
            }
        )

        if spec.eps is not None and prev_est is not None:
            n_converged = n_converged + 1 if _rel_change(est, prev_est) < spec.eps else 0
        prev_est = est

        fresh = marked[~mask[marked]] if marked.size else marked  # already true by the masking above
        last = it == spec.max_iters - 1
        below_tol = spec.tol is not None and est < spec.tol
        over_budget = spec.max_dofs is not None and n_dofs >= spec.max_dofs
        plateaued = spec.eps is not None and n_converged >= _EPS_PATIENCE
        if last or below_tol or over_budget or plateaued or fresh.size == 0:
            break

        mask[fresh] = True
        d._fem_enriched_nodes = mask.copy()
        cur = jno.fem(cons, **kw)  # same mesh, wider space

    # REPLACE the caller's state, not merge into it. `update` leaves behind any key `cur` does not
    # carry, and the caller's `_A` / `_b` -- assembled at its own build, before the mask existed, i.e.
    # with every node enriched -- are exactly such keys when `cur` never materialised its own. The
    # measured symptom: `fem.solve()` after the loop re-solved the FULLY enriched system while the
    # returned field was the adapted one, an inconsistency with nothing to indicate it.
    if cur is not fem:  # `clear()` on the shared dict would wipe the state it is about to copy back
        fem.__dict__.clear()
        fem.__dict__.update(cur.__dict__)
    fem.adapt_history = history
    return u


def _walk_trials(constraint):
    """The TrialFunction nodes inside one constraint (used to check a cover field is present)."""
    from ...trace import TrialFunction
    from .solver_helper import iter_children

    seen = []

    def go(n):
        if isinstance(n, TrialFunction):
            seen.append(n)
        for ch in iter_children(n) or ():
            go(ch)

    go(getattr(constraint, "expr", constraint))
    return seen


def _ritz_weak_terms(fem: Any, mode: str, vals0: dict) -> list:
    """The weak terms whose Ritz functional ``objective="energy"`` descends -- validated, or a named refusal.

    For a linear, symmetric, single-field form ``a(u, v) = l(v)`` the Ritz functional
    ``J(v) = 1/2 a(v, v) - l(v)`` is minimised by ``u`` (Ciarlet, *The Finite Element Method for Elliptic
    Problems*, 1978, §1.1), and Galerkin orthogonality ``a(u - u_h, v_h) = 0`` turns that into
    ``J(u_h) - J(u) = 1/2 ||u - u_h||_E^2`` -- so lowering ``J(u_h)`` over meshes lowers the energy-norm
    error. The objective is ``2 J(u_h) = u . (R(u_h) + R(0))`` with ``R`` the free
    residual of the form's own weak terms -- with no load it is ``a(u_h, u_h)``, the Dirichlet energy this
    objective used to descend unconditionally (#114: with a source, ``J(u_h) = -1/2 a(u_h, u_h)``, and
    descending ``a(u_h, u_h)`` walked AWAY from the solution -- the true error rose 6x on an L-shape).

    Refused by name where no minimum exists: a nonlinear or transient form (no Ritz functional), a
    complex one (no real energy to minimise), several fields (typically a saddle point, where ``J`` has no
    minimum), and a non-symmetric operator (advection; detected with one bilinear-symmetry probe)."""
    import jax.numpy as jnp

    from ...trace import TestFunction
    from .solver_helper import contains_node_type

    def _refuse(why):
        raise NotImplementedError(
            f"relocate(objective='energy') descends the Ritz functional 1/2 a(u,u) - l(u), which is the "
            f"energy-norm error only for a LINEAR, SYMMETRIC, single-field steady form; {why}. Use the default "
            "objective ('equidistribution'), 'huang', or a weak-form expression objective."
        )

    if mode != "linear":
        _refuse(f"this form is {mode!r}")
    if getattr(fem, "_complex_n", None) is not None or getattr(fem, "is_complex", False):
        _refuse("this form is complex")
    off = getattr(fem, "offsets", None)
    if off is not None and len(off) > 2:
        _refuse(f"this form has {len(off) - 1} fields (a coupled form is typically a saddle point, with no minimum)")
    terms = [
        t for t in (getattr(fem, "_constraints", None) or []) if contains_node_type(getattr(t, "expr", t), TestFunction)
    ]
    if not terms:
        _refuse("no weak term carrying a test function was found")
    # Symmetry: a(x, y) == a(y, x) for two probe vectors, with a(x, y) = x . (R(y) - R(0)).
    n = int(fem.dofs)
    rng = np.random.default_rng(0)
    x, y = (jnp.asarray(rng.standard_normal(n)) for _ in range(2))
    r0 = jnp.asarray(fem.eval(terms, jnp.zeros(n), args=vals0)).reshape(-1)
    ax_y = float(jnp.vdot(x, jnp.asarray(fem.eval(terms, y, args=vals0)).reshape(-1) - r0))
    ay_x = float(jnp.vdot(y, jnp.asarray(fem.eval(terms, x, args=vals0)).reshape(-1) - r0))
    if abs(ax_y - ay_x) > 1e-8 * max(abs(ax_y), abs(ay_x), 1e-300):
        _refuse(f"its operator is not symmetric (a(x,y) = {ax_y:.6e} vs a(y,x) = {ay_x:.6e} on a probe pair)")
    return terms


def _dirichlet_energy_jax(pts, u_nodal, cells, dim):
    """``Σ_cells |∇u|² · vol`` for a P1 field — differentiable in the vertices ``pts`` and the nodal values
    ``u_nodal`` (shape ``(n_verts,)`` or ``(n_verts, n_comp)``). Field-agnostic (scalar / vector / a
    primary field), 2-D triangle and 3-D tet: the relocation objective (concentrate nodes where the
    solution's gradient is large). ``pts`` are the *moved* vertices, so this is the shape derivative's
    integrand -- differentiating it w.r.t. the coordinate parameters is the r-adaptivity gradient."""
    import jax.numpy as jnp

    v = pts[cells]  # (n_cell, dim+1, dim)
    u_nodal = u_nodal[:, None] if u_nodal.ndim == 1 else u_nodal
    s = u_nodal[cells]  # (n_cell, dim+1, n_comp)
    e = jnp.stack([v[:, i + 1] - v[:, 0] for i in range(dim)], axis=1)  # (n_cell, dim, dim): rows = edge vectors
    du = jnp.stack([s[:, i + 1] - s[:, 0] for i in range(dim)], axis=1)  # (n_cell, dim, n_comp): du along each edge
    grad = small_matmul(small_inv(e), du)  # (n_cell, dim, n_comp): ∇u, since du = E·∇u with E the edge matrix
    vol = jnp.abs(small_det(e)) / (2.0 if dim == 2 else 6.0)
    return jnp.sum(jnp.sum(grad**2, axis=(1, 2)) * vol)


def _equidistribution_jax(pts, u_nodal, cells, dim):
    """Equidistribution defect of a **monitor function** over a P1 mesh — the r-adaptivity objective.

    Classic moving-mesh r-adaptivity equidistributes a monitor ``ρ``: every element should carry the same
    share of ``∫ρ``, which puts small elements where ``ρ`` is large (Huang & Russell, *Adaptive Moving Mesh
    Methods*, Springer 2011, §2.1 — the equidistribution principle; Winslow / MMPDE build the same idea into
    a mesh PDE).  Here ``ρ_T = sqrt(1 + |∇u_T|² / ⟨|∇u|²⟩)`` — the **arclength** monitor, normalised by the
    mesh average so the functional is dimensionless and one ``lr`` works across problems.  The ``1 +`` floor
    keeps a flat region from being emptied entirely.

    Returns ``Σ_T (w_T − w̄)² / (n_T · w̄²)`` with ``w_T = ρ_T · |T|``: zero exactly when every element carries
    an equal share, and scale-free.  Differentiable in ``pts`` (the moved vertices) and in ``u_nodal``.

    **Why not the Dirichlet energy.**  Descending ``Σ|∇u|²·vol`` w.r.t. the vertices looks like the same idea
    and is not: for a non-convex functional (Allen–Cahn's double well) the mesh can *lower* it by
    under-resolving the layer.  Measured on the Allen–Cahn interface at 377 nodes, the energy objective cut
    the energy 4.949 → 4.422 while making the final-time error 10.7× worse (1.68e-2 → 1.78e-1) and visibly
    coarsening the mesh across the front.  Equidistribution targets resolution directly.

    **Why arclength and not a Hessian monitor.**  P1 interpolation error is governed by curvature, so a
    Hessian monitor is the textbook choice — but ``∇u`` is constant per P1 element, so the Hessian has to be
    recovered (ZZ patch averaging), and that recovery is meaningless exactly where adaptivity matters: a
    front spanning ~1 element gives a noisy Hessian, and equidistributing noise scatters nodes.  Measured
    against a uniform mesh at equal node count (Allen–Cahn, ``h = 0.06``), relocated/uniform final error:

    ==================  ==========  =================  ================
    front width         arclength   recovered Hessian  verdict
    ==================  ==========  =================  ================
    0.47 (≈8 cells)     4.98        2.61               both worse
    0.19 (≈3 cells)     **0.86**    1.36               arclength wins
    0.09 (≈1.5 cells)   **0.55**    1.22               arclength wins
    ==================  ==========  =================  ================

    Arclength wins wherever relocation is worth doing.  Both lose on an already over-resolved front — there
    is nothing to redistribute there, and moving nodes only costs; see the scope note on
    :func:`run_adaptive_relocate`.
    """
    import jax.numpy as jnp

    v = pts[cells]  # (n_cell, dim+1, dim)
    u_nodal = u_nodal[:, None] if u_nodal.ndim == 1 else u_nodal
    s = u_nodal[cells]
    e = jnp.stack([v[:, i + 1] - v[:, 0] for i in range(dim)], axis=1)
    du = jnp.stack([s[:, i + 1] - s[:, 0] for i in range(dim)], axis=1)
    grad = small_matmul(small_inv(e), du)  # (n_cell, dim, n_comp)
    vol = jnp.abs(small_det(e)) / (2.0 if dim == 2 else 6.0)

    g2 = jnp.sum(grad**2, axis=(1, 2))  # |∇u|² per element, summed over components/blocks
    scale = jnp.mean(g2) + 1e-30  # normalise so the monitor (and the step size) is problem-independent
    rho = jnp.sqrt(1.0 + g2 / scale)  # the "1 +" floor keeps flat regions from being emptied entirely
    w = rho * vol  # each element's share of ∫ρ
    wbar = jnp.mean(w) + 1e-30
    return jnp.mean((w - wbar) ** 2) / wbar**2


def _huang_ea_jax(pts, pts0, u_nodal, cells, dim, *, theta=1.0 / 3.0, p=1.5):
    r"""Huang's **equidistribution–alignment** meshing functional — the variational r-adaptivity objective.

    Huang, *Variational mesh adaptation: isotropy and equidistribution* (2001); stated as Example 2.2 and
    discretized as eq. (6) of Huang & Kamenski, *A geometric discretization and a simple implementation for
    variational mesh generation and adaptation*, J. Comput. Phys. **301** (2015) 322–337
    (arXiv:1410.7872)::

        I[ξ] = θ ∫_Ω √det(M) · tr(J M⁻¹ Jᵀ)^(dp/2) dx
             + (1−2θ)·d^(dp/2) ∫_Ω √det(M) · (det(J)/√det(M))^p dx

    **Conventions, because both are easy to invert and the wrong one equidistributes backwards.**
    ``J = ∂ξ/∂x`` is the Jacobian of the *inverse* map (computational-from-physical) — meshing functionals
    are written in terms of it because the transformation so determined is less likely to be singular
    (Dvinsky 1991). The integral is over the **physical** domain, so the discrete sum is weighted by the
    **physical** element volume ``|K|``, and ``J`` is discretized as ``(F'_K)⁻¹`` with ``F_K: K_c → K`` the
    affine element map — not by differentiating anything on the mesh, which is what preserves the
    functional's geometric structure.

    Here ``pts`` is the physical (moving) mesh and ``pts0`` the computational (fixed) one, so with ``E``
    the physical and ``Ê`` the computational edge matrix, ``J_K = Ê E⁻¹`` and ``|K| = |det E|/d!``.

    The two terms are the **alignment** condition (elements shaped and oriented by ``M``) and the
    **equidistribution** condition (equal share of ``∫√det M``). :func:`_equidistribution_jax`, the
    objective this one is measured against, is a scale-free proxy for the *second* term alone with an
    isotropic monitor; the first term has no counterpart there.

    ``M`` is isotropic here — ``M = ρ^(2/d) I`` for the same arclength density ``ρ`` that
    :func:`_equidistribution_jax` uses, so a comparison between the two isolates the functional rather than
    confounding it with a change of monitor. A genuine metric-tensor ``M`` (the anisotropic case, where the
    alignment term earns its keep) needs a differentiable recovered Hessian and is deferred.

    Defaults ``θ = 1/3``, ``p = 3/2`` are MMPDElab's (Huang, arXiv:1904.05535). They sit inside the
    coercivity + polyconvexity conditions ``0 < θ ≤ 1/2``, ``dp ≥ 2``, ``p ≥ 1``, which is what underwrites
    the mesh-nonsingularity result; ``1 − 2θ = θ`` there, so the two conditions carry equal weight.

    **The barrier is the point.** ``det J → 0`` drives the second term to ``+∞``: an element cannot flatten
    without paying infinite energy. That is the coercivity that replaces a ``det J`` step-control heuristic
    — so ``det J`` is deliberately *not* clamped here. The gradient is only ever taken at a valid mesh.
    """
    import jax.numpy as jnp

    v, v0 = pts[cells], pts0[cells]  # (n_cell, dim+1, dim)
    u_nodal = u_nodal[:, None] if u_nodal.ndim == 1 else u_nodal
    s = u_nodal[cells]
    e = jnp.stack([v[:, i + 1] - v[:, 0] for i in range(dim)], axis=1)  # Eᵀ, physical
    e0 = jnp.stack([v0[:, i + 1] - v0[:, 0] for i in range(dim)], axis=1)  # Êᵀ, computational
    du = jnp.stack([s[:, i + 1] - s[:, 0] for i in range(dim)], axis=1)
    grad = small_matmul(small_inv(e), du)  # (n_cell, dim, n_comp)

    g2 = jnp.sum(grad**2, axis=(1, 2))  # |∇u|² per element
    rho = jnp.sqrt(1.0 + g2 / (jnp.mean(g2) + 1e-30))  # arclength density, as in _equidistribution_jax

    # J = Ê E⁻¹, so Jᵀ = (E⁻¹)ᵀ Êᵀ = solve(Eᵀ, Êᵀ) = solve(e, e0). Frobenius norm and det are
    # transpose-invariant, so the transpose never has to be formed.
    a = small_matmul(small_inv(e), e0)  # = Jᵀ
    fro2 = jnp.sum(a**2, axis=(1, 2))  # tr(J Jᵀ)
    det_j = small_det(a)
    vol = jnp.abs(small_det(e)) / (2.0 if dim == 2 else 6.0)  # |K|, PHYSICAL

    m_inv = rho ** (-2.0 / dim)  # M = ρ^(2/d)·I  ⇒  M⁻¹ = ρ^(-2/d)·I
    align = rho * (m_inv * fro2) ** (dim * p / 2.0)
    equi = rho * (det_j / rho) ** p
    return jnp.sum(vol * (theta * align + (1.0 - 2.0 * theta) * dim ** (dim * p / 2.0) * equi))


_MA_JIT_CACHE: dict = {}


def _ma_round_jitted(cells_np, n_verts: int, dim: int, n_relax: int, dt: float):
    """A jitted ``(monitor, ops...) -> displacement`` for one Monge-Ampere round, cached by SHAPE.

    ``n_relax`` is a PYTHON loop bound inside :func:`_monge_ampere_displacement`, so the traced graph is
    proportional to it. Called bare, every round retraces and recompiles that whole unrolled relaxation:
    measured ~3.5 s a round at ``relax=60`` on a 74-node mesh -- XLA compilation, not arithmetic, which
    is why dropping to ``relax=10`` looked like a 6x speedup when it was really a 6x smaller graph.

    The steady driver avoids this by calling it inside its own ``@jax.jit`` (`_ma_round`). A march has no
    such enclosing jit, so cache one here. The key is shapes only -- the mesh GEOMETRY changes every
    round and rightly so (unlike the steady case, a marching mesh moves by physics between rounds, so
    the computational mesh cannot be hoisted), but geometry rides through as a traced value.
    """
    import jax as _jax  # this module imports jax per-function, not at top level

    # SHAPES only: geometry and connectivity both ride through as traced values, so neither the mesh
    # moving each round nor a reconnection changing the elements forces a recompile.
    key = (
        int(n_verts),
        int(np.asarray(cells_np).shape[0]),
        int(np.asarray(cells_np).shape[1]),
        int(dim),
        int(n_relax),
        float(dt),
    )
    fn = _MA_JIT_CACHE.get(key)
    if fn is None:

        def _round(monitor, sg, meas, wsum, kmat, cells_j):
            return _monge_ampere_displacement(monitor, (sg, meas, wsum, kmat), cells_j, dim, n_relax=n_relax, dt=dt)

        fn = _jax.jit(_round)
        _MA_JIT_CACHE[key] = fn
    return fn


def _constrain_boundary_slide(disp, pts, cells, dim):
    """Project boundary-vertex displacements onto the chord joining their neighbours; interior free.

    A moving mesh must not let relocation change the BODY, only the sampling of it. The exact statement
    in 2-D: the polygon area

        A = 1/2 sum_i (x_i y_{i+1} - x_{i+1} y_i)

    is a LINEAR function of each vertex, so dA/dP is a fixed vector perpendicular to the chord joining
    P's two boundary neighbours. Moving P parallel to that chord therefore changes the enclosed area by
    EXACTLY zero -- not to first order, exactly -- while still letting the node slide to where the
    monitor wants it. Perimeter is not conserved by this and should not be: a free surface stretches.

    Interior vertices keep the full displacement. In 3-D the same argument needs the vertex's incident
    boundary-triangle fan, which is not wired here, so boundary vertices are simply pinned.
    """
    out = np.array(disp, dtype=float, copy=True)
    bnd = _boundary_edges_from_triangles(cells) if dim == 2 else None
    if bnd is None or len(bnd) == 0:
        return out
    bnd = np.asarray(bnd)
    nb: dict[int, list[int]] = {}
    for a, b in bnd:
        nb.setdefault(int(a), []).append(int(b))
        nb.setdefault(int(b), []).append(int(a))
    for v, ns in nb.items():
        if len(ns) != 2:  # a corner where three boundary edges meet: pin it, the chord is ambiguous
            out[v] = 0.0
            continue
        chord = pts[ns[1]] - pts[ns[0]]
        n2 = float(chord @ chord)
        out[v] = 0.0 if n2 <= 0.0 else chord * (float(out[v] @ chord) / n2)

    # The chord projection kills the FIRST-order area change only. Area is linear in each vertex
    # SEPARATELY, so one vertex sliding is exact -- but all of them sliding at once leaves the quadratic
    # cross terms (1/2) sum d_i x d_{i+1}. Measured: 4.7e-3 relative on a 0.05 move, i.e. O(|d|^2) as
    # that predicts. So drive it out: offset the boundary along its outward normal by the uniform amount
    # that restores the area, and repeat. Each pass is first-order in a residual that is already
    # second-order, so a couple of rounds reach machine precision.
    vs = sorted(nb)
    a0 = _tri_area(pts, cells)
    for _ in range(8):
        cur = pts + out
        da = a0 - _tri_area(cur, cells)
        if abs(da) <= 1e-15 * max(abs(a0), 1e-300):
            break
        # normals and perimeter from the MOVED boundary, not the original -- recomputing them is what
        # lets the correction converge past its own linearisation error (4.6e-7 -> machine, measured).
        nrm = np.zeros((len(vs), 2))
        for k, v in enumerate(vs):
            e = cur[nb[v][1]] - cur[nb[v][0]]
            t = e / max(float(np.hypot(*e)), 1e-300)
            nrm[k] = (t[1], -t[0])
        if float(((cur[vs] - cur[vs].mean(axis=0)) * nrm).sum()) < 0.0:
            nrm = -nrm  # outward
        per = float(np.hypot(*(cur[bnd[:, 1]] - cur[bnd[:, 0]]).T).sum())
        if per <= 0.0:
            break
        out[vs] += (da / per) * nrm
    return out


def _tri_area(pts, cells):
    """Total area of the triangulation -- the meshed body's area, which is what mass conservation sees."""
    a, b, c = pts[cells[:, 0]], pts[cells[:, 1]], pts[cells[:, 2]]
    return float(0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum())


def _interp_error_indicator(pts, cells, u_nodal, dim):
    """Per-cell **P1 interpolation error**, relative to the field's range — the r→h escalation signal.

    For a P1 space the interpolation error on a cell is bounded by the solution's curvature measured
    ALONG that cell's own edges: ``max_e eᵀ|H|e`` over the cell's edge vectors ``e``, with ``|H|`` the
    Hessian made positive by taking ``|λ|`` in its own eigenbasis (Alauzet & Loseille, *J. Comput.
    Phys.* **229** (2010) §2.2). Pairing each curvature with the extent **in its own direction** is the
    whole point: an element stretched ALONG an isotherm is long where the solution is flat and short
    where it curves, so it carries a small error despite a large aspect ratio. Multiplying the largest
    curvature by the longest edge regardless of direction — which is what an isotropic measure amounts
    to — reports the opposite and penalises exactly the elements that are doing their job.

    Divided by the field's range so the result is dimensionless and comparable across time, fields and
    meshes: 0.1 means the worst cell misrepresents the field by ~10 % of its span.

    Why this and not a shape-quality floor. Measured on the 600 W melt ball at three resolutions, the
    p90 of this indicator falls 0.306 → 0.172 → 0.078 as the mesh goes 26 → 74 → 163 nodes, while the
    number of cells an isotropic floor (``4√3A/Σl²`` < 0.2) rejects RISES 1 → 5 → 8. On an
    anisotropically adapted mesh the isotropic ruler is anti-correlated with the mesh being good, so
    triggering h-refinement on it refines a mesh that is already right.

    The Hessian is recovered from the P1 gradients (constant per cell) by area-weighted patch averaging
    to the vertices and one further differentiation — the standard Zienkiewicz–Zhu route, and the only
    one available when the basis has no second derivative of its own.
    """
    pts = np.asarray(pts, dtype=float)[:, :dim]
    cells = np.asarray(cells, dtype=np.int64)
    u = np.asarray(u_nodal, dtype=float).reshape(-1)[: len(pts)]
    if dim != 2 or cells.shape[1] != 3:
        raise NotImplementedError(
            f"_interp_error_indicator: P1 triangles in 2-D; got dim={dim}, {cells.shape[1]} nodes per cell."
        )
    a, b, c = pts[cells[:, 0]], pts[cells[:, 1]], pts[cells[:, 2]]
    jac = np.stack([b - a, c - a], axis=-1)  # (nc, 2, 2)
    area = 0.5 * np.abs(np.linalg.det(jac))
    jt = np.transpose(jac, (0, 2, 1))
    du = np.stack([u[cells[:, 1]] - u[cells[:, 0]], u[cells[:, 2]] - u[cells[:, 0]]], axis=-1)
    grad = np.linalg.solve(jt, du[..., None])[..., 0]  # (nc, 2), constant per cell

    gv = np.zeros((len(pts), 2))
    wt = np.zeros(len(pts))
    for k in range(3):  # area-weighted patch recovery to the vertices
        np.add.at(gv, cells[:, k], grad * area[:, None])
        np.add.at(wt, cells[:, k], area)
    gv /= np.maximum(wt, 1e-300)[:, None]

    hess = np.zeros((len(cells), 2, 2))
    for comp in range(2):  # differentiate each recovered gradient component again
        dg = np.stack(
            [gv[cells[:, 1], comp] - gv[cells[:, 0], comp], gv[cells[:, 2], comp] - gv[cells[:, 0], comp]], axis=-1
        )
        hess[:, comp, :] = np.linalg.solve(jt, dg[..., None])[..., 0]
    hess = 0.5 * (hess + np.transpose(hess, (0, 2, 1)))

    ev, evec = np.linalg.eigh(hess)
    habs = np.einsum("cij,cj,ckj->cik", evec, np.abs(ev), evec)  # |H| = V|Λ|Vᵀ
    edges = (b - a, c - b, a - c)
    err = np.max([np.einsum("ci,cij,cj->c", e, habs, e) for e in edges], axis=0)
    span = float(np.nanmax(u) - np.nanmin(u))
    return err / max(span, 1e-300)


def _p1_operators(pts, cells, dim):
    """Constant P1 operators on a **fixed** mesh: ``(sg, measure, wsum, stiffness+null-space shift)``.

    ``sg`` ``(n_cell, dim+1, dim)`` barycentric gradients, ``measure`` the cell volumes, ``wsum`` the
    per-vertex incident volume (the denominator of patch recovery), and ``K`` the P1 stiffness matrix
    with a rank-one shift ``(1/n)·11ᵀ`` that removes its constant null space *without* perturbing the
    solution: ``K·1 = 0``, so on the mean-zero subspace — which is where a compatible right-hand side
    puts the answer — the shifted operator acts identically to ``K``.

    Everything here depends only on the mesh geometry, and in :func:`_monge_ampere_displacement` that
    mesh is the *computational* one, which never moves. So this is assembled and factorized **once** and
    reused across every relaxation step and every outer round — the reason the Monge-Ampère route costs
    no re-factorization, unlike a mesh flow whose operator changes as the mesh does.
    """
    v = pts[cells]
    edge = v[:, 1:, :] - v[:, :1, :]
    einv = np.linalg.inv(edge)
    measure = np.abs(np.linalg.det(edge)) / (2.0 if dim == 2 else 6.0)
    sg = np.zeros((cells.shape[0], dim + 1, dim))
    sg[:, 1:, :] = np.transpose(einv, (0, 2, 1))
    sg[:, 0, :] = -sg[:, 1:, :].sum(axis=1)

    n = pts.shape[0]
    wsum = np.zeros(n)
    for lv in range(cells.shape[1]):
        np.add.at(wsum, cells[:, lv], measure)

    k = np.zeros((n, n))
    loc = np.einsum("cid,cjd->cij", sg, sg) * measure[:, None, None]  # (n_cell, d+1, d+1)
    for a in range(dim + 1):
        for b in range(dim + 1):
            np.add.at(k, (cells[:, a], cells[:, b]), loc[:, a, b])
    # The shift must remove ONE constant mode PER CONNECTED COMPONENT, not one overall: `K·1_c = 0`
    # holds separately on each component, so a mesh of `m` disjoint bodies has an m-dimensional null
    # space and a single rank-one `(1/n)·11ᵀ` leaves m-1 of it. Verified on two disjoint disks: null
    # dim 1 survives the flat shift (smallest singular value 8.1e-17) and 0 with this one. Left
    # singular, the Monge-Ampère potential is undetermined by a constant per body -- an arbitrary
    # RELATIVE DISPLACEMENT between them -- which showed up as a relocation round that would have
    # inverted 116 of 296 cells on a two-ball melt problem.
    comp = _connected_components(cells, n)
    k = k + _component_mean_shift(comp, n)
    return sg, measure, np.maximum(wsum, 1e-300), k


def _connected_components(cells, n_vert: int) -> np.ndarray:
    """Component id per vertex, by union-find over the cells. Vertices in no cell get their own id."""
    parent = np.arange(int(n_vert), dtype=np.int64)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = int(parent[a])
        return int(a)

    cl = np.asarray(cells, dtype=np.int64)
    for tri in cl:
        r = find(int(tri[0]))
        for v in tri[1:]:
            rv = find(int(v))
            if rv != r:
                parent[rv] = r
    roots = np.array([find(int(i)) for i in range(int(n_vert))], dtype=np.int64)
    _, comp = np.unique(roots, return_inverse=True)
    return comp.astype(np.int64)


def _component_mean_shift(comp: np.ndarray, n_vert: int) -> np.ndarray:
    """``Σ_c (1/n_c)·1_c 1_cᵀ`` -- the projector-scaled shift that kills every component constant."""
    out = np.zeros((int(n_vert), int(n_vert)), dtype=float)
    for c in range(int(comp.max()) + 1 if comp.size else 0):
        idx = np.flatnonzero(comp == c)
        if idx.size:
            out[np.ix_(idx, idx)] += 1.0 / idx.size
    return out


def _nodal_grad_jax(f, sg_j, meas_j, wsum_j, cells_j, n_local, dim):
    """Patch-recovered nodal gradient of a P1 field, in JAX — the volume-weighted average of the incident
    elementwise-constant gradients. The JAX mirror of :func:`_recover_nodal_gradient` (which is numpy and
    so cannot sit inside a trace), and the ``Π_[P1]^d`` projection of McRae et al. eq. (3.5)."""
    import jax.numpy as jnp

    g_cell = jnp.einsum("cld,cl->cd", sg_j, f[cells_j])  # (n_cell, dim), constant per element
    num = jnp.zeros((wsum_j.shape[0], dim), dtype=g_cell.dtype)
    for lv in range(n_local):
        num = num.at[cells_j[:, lv]].add(meas_j[:, None] * g_cell)
    return num / wsum_j[:, None]


def _arclength_monitor_jax(u_nodal, sg_j, meas_j, wsum_j, cells_j, n_local, dim):
    """Per-**vertex** arclength density ``ρ = sqrt(1 + |∇u|²/⟨|∇u|²⟩)`` — the same monitor
    :func:`_equidistribution_jax` and :func:`_huang_ea_jax` use, but recovered at vertices (a P1 field on
    the computational mesh) because that is what the Monge-Ampère solve integrates against. Summed over
    components, so a vector field contributes all of them."""
    import jax.numpy as jnp

    u_nodal = u_nodal[:, None] if u_nodal.ndim == 1 else u_nodal
    g2 = sum(
        jnp.sum(_nodal_grad_jax(u_nodal[:, c], sg_j, meas_j, wsum_j, cells_j, n_local, dim) ** 2, axis=1)
        for c in range(u_nodal.shape[1])
    )
    return jnp.sqrt(1.0 + g2 / (jnp.mean(g2) + 1e-30))


def _monge_ampere_displacement(monitor, ops, cells, dim, *, n_relax=60, dt=0.1):
    r"""Vertex displacement ``Π_[P1]^d ∇φ`` from one **Monge–Ampère** mesh solve — pure JAX.

    Solves ``m(x)·det(I + H(φ)) = θ`` for a scalar mesh potential ``φ`` on the fixed computational mesh,
    from which the adapted mesh is ``x(ξ) = ξ + ∇φ(ξ)``. Because the displacement is a *gradient*, the
    map cannot fold — non-tangling is structural here, not a step-control heuristic, which is what makes
    this route differentiable without a validity line search.

    Reference: McRae, Cotter & Budd, *Optimal-transport-based mesh adaptivity on the plane and sphere
    using finite elements*, SIAM J. Sci. Comput. **40**(2) (2018) A1121–A1148 (arXiv:1612.08077), §3.1 —
    the relaxation method, their eqs. (3.5)–(3.8). Each iteration is

    1. ``σᵏ = H(φᵏ)`` — recovered by patch averaging (their eq. (3.8) recovers it by a mass solve;
       the P1 patch recovery already in this module plays the same role and needs no extra matrix),
    2. ``θᵏ = ∫ m·det(I + σᵏ) / ∫ 1``  (eq. (3.6)) — the normalisation that makes the next system
       *solvable*: it is exactly what makes the right-hand side orthogonal to the constant null space,
    3. ``⟨∇v, ∇φᵏ⁺¹⟩ = ⟨∇v, ∇φᵏ⟩ + Δt⟨v, m·det(I + σᵏ) − θᵏ⟩``  (eq. (3.7)) — one Poisson solve.

    So a step is a Poisson solve against a **pre-factorized constant** matrix plus a mass apply; the
    nonlinearity is carried entirely by the outer relaxation in ``dt``.

    **Scope — stated, not hidden.**

    - ``m`` is taken as a function of the *computational* coordinate ``ξ``, not of ``x``. That is the
      paper's "very straightforward" case (§3, above eq. (3.5)); the genuine problem has ``m = m(x)``,
      an extra nonlinearity, and dropping it means the monitor lags the mesh it produces. The outer
      loop in :func:`run_adaptive_relocate` recovers it approximately by re-solving and re-sampling.
    - ``φ`` is P1 here, so ``∇φ`` is elementwise-constant and both it and ``σ`` are patch-recovered.
      The paper takes ``φ ∈ P_n, n ≥ 2`` and L²-projects ``∇φ`` into ``[P1]^d`` (eq. (3.5)); patch
      recovery is the cheaper stand-in and is the same order.
    - Natural (Neumann) boundary treatment only. The caller decides which vertices may move and the
      driver holds every untagged vertex exactly — but note that **holding vertices is what can tangle
      the mesh**, not this solve. Non-folding is a property of the *whole* map ``x = ξ + ∇φ``; apply it
      to a subset and the truncated map carries no such guarantee. Measured on a 21² unit square with a
      diagonal front: applied to every vertex ``min det J`` stays positive across ``dt ∈ [0.01, 0.2]`` and
      ``n_relax ∈ [40, 300]``, while freezing the boundary reaches ``-1.2e-03``. Freeing each boundary
      edge's *tangential* axis only (``x`` on a horizontal edge, ``y`` on a vertical one — which per-axis
      :meth:`~jno.trace.Placeholder.trainable` tagging expresses directly) recovers almost all of it and
      equidistributes better, because the held component is then only the one normal to the wall.
      Whatever the tagging, :func:`run_adaptive_relocate` checks ``det J`` and keeps the last valid mesh.
    - The relaxation is **explicit in** ``dt`` and has a stability limit, so more iterations is not
      monotonically better: at ``dt = 0.2`` the equidistribution spread on that same mesh *degrades*
      from 0.111 at ``n_relax = 40`` to 0.292 at 300. Lower ``dt`` before raising ``n_relax``.

    **The map is global, and that is intrinsic.** ``det(I + H(φ)) = θ/m`` carries a single *global* ``θ``, so
    concentrating elements where ``m`` is large forces every region where ``m`` is small to stretch — area has
    to come from somewhere. Elements far from the feature are therefore distorted whether or not that helps:
    measured on the Allen-Cahn front, largest/smallest element area ratio 8.3 and worst radius-ratio quality
    0.160, against 2.4 and 0.834 for the uniform mesh it started from (and 3.3 / 0.503 for ``"descent"``,
    which reaches partial equidistribution in damped steps and so stays gentler).

    The lever is **under-relaxation**, not a boundary condition: lowering ``dt`` stops short of exact
    equidistribution and keeps the map closer to the identity away from the feature (``dt`` 0.10 → 0.02 moved
    quality 0.160 → 0.318 and the error ratio 0.811 → 0.633). Imposing ``φ = 0`` on the held vertices does
    *not* localize it — ``φ = 0`` does not make ``∇φ = 0``, so the recovered displacement at a held vertex
    beside a free one is if anything *larger* (0.107 against 0.075 measured), and the truncation gets worse
    rather than better. Genuine confinement needs the problem restricted to the tagged sub-mesh, which is not
    implemented.

    **Graded computational meshes.** What this solves equidistributes ``m`` against the *ratio*
    ``|K_phys|/|K_comp|``, not against ``|K_phys|`` — so on a graded ξ (an already h-adapted mesh, i.e. the
    ``remesh`` → ``relocate`` composition) the grading and the monitor would compound and the adaptation
    would be applied twice. ``monitor`` is therefore pre-multiplied here by the local computational cell
    size, after which ``m·|K_phys| = θ`` — true equidistribution — holds on any ξ. The size is the *mean*
    incident element volume, not ``wsum`` (the incident volume *sum*, which halves at an edge and quarters
    at a corner purely from patch arity and would push nodes off the boundary of a perfectly uniform mesh).
    On a uniform ξ the factor is constant and this is a no-op.
    """
    import jax
    import jax.numpy as jnp

    sg, measure, wsum, k_shift = ops
    sg_j, meas_j, wsum_j = jnp.asarray(sg), jnp.asarray(measure), jnp.asarray(wsum)
    cells_j = jnp.asarray(cells)
    lu = jax.scipy.linalg.lu_factor(jnp.asarray(k_shift))  # constant mesh ⇒ factorize ONCE
    n_vert = wsum.shape[0]
    # GEOMETRY stays traceable; only CONNECTIVITY is host-side. The steady driver can hand this
    # function numpy operators because its computational mesh never moves, so they constant-fold. A
    # MARCHING mesh moves by physics between rounds, so the operators change every round -- and
    # `float(measure.sum())` alone forced them concrete, which meant the whole relaxation had to be
    # re-traced each time (measured ~3.5 s a round at relax=60 on 74 nodes: compilation, not
    # arithmetic). `counts` genuinely needs concrete `cells`, and connectivity IS fixed across a
    # relocation, so that one stays on the host.
    total = jnp.sum(jnp.asarray(measure))

    # `.at[].add` takes TRACED indices, so the patch arity needs no host round-trip either -- which
    # leaves nothing in this function that has to be concrete, and lets a caller jit it once per SHAPE
    # rather than once per mesh.
    counts = jnp.zeros((n_vert,)).at[jnp.asarray(cells).ravel()].add(1.0)  # incident elements per vertex
    k_comp = jnp.asarray(wsum) / jnp.maximum(counts, 1.0)  # mean incident element volume
    monitor = monitor * (k_comp / jnp.mean(k_comp))  # a global scale cancels in θ; kept O(1) for dt
    fac = 1.0 / ((dim + 1) * (dim + 2))  # P1 consistent mass: ∫φᵢφⱼ = |K|·(1+δᵢⱼ)/((d+1)(d+2))

    n_local = cells.shape[1]

    def nodal_grad(f):
        return _nodal_grad_jax(f, sg_j, meas_j, wsum_j, cells_j, n_local, dim)

    def mass_apply(g):
        """``(M g)ᵢ`` for the P1 consistent mass matrix, assembled on the fly (no matrix stored)."""
        gc = g[cells_j]  # (n_cell, d+1)
        s = gc.sum(axis=1, keepdims=True)
        loc = fac * meas_j[:, None] * (s + gc)
        out = jnp.zeros((n_vert,), dtype=g.dtype)
        for lv in range(cells.shape[1]):
            out = out.at[cells_j[:, lv]].add(loc[:, lv])
        return out

    eye = jnp.eye(dim)

    def step(phi, _):
        g = nodal_grad(phi)
        sigma = jnp.stack([nodal_grad(g[:, j]) for j in range(dim)], axis=1)  # (n_vert, dim, dim)
        sigma = 0.5 * (sigma + jnp.swapaxes(sigma, 1, 2))  # H(φ) is symmetric; recovery need not be
        f = monitor * small_det(eye + sigma)  # m·det(I + σ)
        theta = jnp.sum(meas_j * f[cells_j].mean(axis=1)) / total  # eq. (3.6)
        rhs = jnp.asarray(k_shift) @ phi + dt * mass_apply(f - theta)  # eq. (3.7)
        return jax.scipy.linalg.lu_solve(lu, rhs), None

    phi, _ = jax.lax.scan(step, jnp.zeros((n_vert,), dtype=monitor.dtype), None, length=n_relax)
    return nodal_grad(phi)


def _transient_march_fn(block):
    """Build a differentiable ``args -> time-averaged nodal state`` for a :class:`SemidiscreteTimeBlock`.

    The time grid / dt / theta are constants (independent of the runtime parameters), so they are captured
    once here; the returned closure is a plain ``lax.scan`` over the block's one-step primitive, reverse-mode
    differentiable in ``args`` (the coordinate gradient flows). The relocation driver averages the trajectory
    in time -- it optimises the mesh for the whole run, not one snapshot."""
    import jax
    import jax.numpy as jnp

    from .backend_blocks import _block_time_grid

    state0 = jnp.asarray(block.state0).reshape(-1)
    ts = jnp.asarray(np.asarray(_block_time_grid(block)))  # constant grid, materialised outside the trace
    dt = float(block.dt)
    theta = float(block.metadata.get("theta", 1.0)) if block.metadata else 1.0

    def march(args):
        def _scan_step(u, t):
            un = block.step(u, t, dt, args=args, theta=theta)
            return un, un

        _, traj = jax.lax.scan(_scan_step, state0, ts[:-1])
        return jnp.mean(jnp.concatenate([state0[None, :], traj], axis=0), axis=0)

    return march


def _mesh_margin_fn(fem: Any, criterion: Any):
    """Build ONCE a ``(arrs) -> per-cell margin`` for the interleaved mesh condition.

    Built once and called every round, rather than rebuilt per round, because rebuilding is not free:
    a geometry node captures the vertices when it is constructed, so re-creating it each round re-traces
    and re-compiles, and 40 rounds of that exhausted the GPU outright (``cuSolver allocation failed``
    from the objective's own solve, on a march that is fine without the check).

    The trick that makes one build enough is that the node's closure already takes the trainable
    coordinates as its arguments -- the same ``arrs`` the descent is stepping -- so calling it with the
    current values asks about the current mesh without touching the domain at all.
    """
    crit = _resolve_criterion(criterion, fem.domain)
    if not isinstance(crit, Constraint):
        raise ValueError(
            "relocate(...).remesh(criterion=...): the interleaved criterion must be a CONDITION -- "
            "`jno.le(d.cell_aspect(), 2.0)` / `jno.ge(...)`. A plain expression is a ranking, and a "
            "ranking cannot say whether the mesh is bad enough to stop and remesh, only which cells "
            "are worst. Pass a constraint, or use `fem.solve(adapt=jno.solve.remesh(...))` on its own."
        )
    if not _criterion_is_geometric(crit.residual):
        raise ValueError(
            "relocate(...).remesh(criterion=...): the interleaved criterion must be a MESH-GEOMETRY "
            "condition (`cell_aspect`, `cell_volume`, `cell_angles`). It is checked after every descent "
            "round, on the moved vertices and with no solve, so a criterion reading the solution has "
            "nothing to read. Put a solution criterion on a standalone jno.solve.remesh(...) instead."
        )
    fn = getattr(crit.expr, "fn", None)
    if fn is None:
        raise NotImplementedError(
            "relocate(...).remesh(criterion=...): the bound must be placed directly on a geometry node "
            "-- `jno.le(d.cell_aspect(), 2.0)` -- so it can be evaluated once per round from the moving "
            f"coordinates. This criterion wraps a composite expression ({type(crit.expr).__name__}), "
            "which would have to be re-traced every round; reduce it to a single node, or drive it from "
            "a standalone jno.solve.remesh(...)."
        )
    bound, sense = float(crit.bound), crit.sense

    def margin(arrs):
        v = np.asarray(fn(*arrs)).reshape(-1)
        return (v - bound) if sense == "le" else (bound - v)

    return margin


def _mesh_margin_now(fem: Any, criterion: Any) -> np.ndarray:
    """The margin on the mesh AS IT STANDS -- used once the motion has been applied.

    The trainable registry is put aside while the criterion is built and read. With it in place the
    geometry node depends on the coordinate PARAMETERS, and evaluating it then refuses ("the graph
    contains trainable parameter(s), whose trained weights live in the core") -- which is right, and
    beside the point here: the vertices are already where they belong, so the question is about the
    mesh itself and not about any design variable over it.
    """
    dom = fem.domain
    saved_tc = list(getattr(dom, "_trainable_coords", None) or [])
    dom._trainable_coords = []
    try:
        crit = _resolve_criterion(criterion, dom)
        return _criterion_percell(fem, crit.residual)
    finally:
        dom._trainable_coords = saved_tc


def _boundary_vertices(dom: Any) -> set:
    """Vertex ids on the mesh's topological boundary."""
    mask = dom.tag_node_mask("boundary", np.asarray(dom.mesh.points))
    return set() if mask is None else {int(i) for i in np.flatnonzero(np.asarray(mask))}


def _reregister_trainable(dom: Any, coord_specs: list, on_boundary: dict | None = None) -> None:
    """Re-derive the movable vertices on a mesh whose node set has just changed.

    Vertex indices do not survive a remesh; the region they came from does. Each spec records its
    `tag`, so the same region is re-resolved against the new mesh and re-tagged `.trainable()`.

    ``on_boundary`` names the specs whose vertices were ALL on the boundary before the remesh, and
    those are held to the boundary afterwards. Without it a moving wall quietly recruits the interior:
    a region predicate is positional (`y > f(x)` for the wall's ORIGINAL line), so once relocation has
    carried the wall above it, every interior vertex the remesh creates in the space between also
    satisfies it. MEASURED on a free surface that rose from y=1.0 to y=1.47: the movable set went
    9 -> 17 -> 32 -> 53 vertices, of which 7, 18 and 34 were interior. They are not free to move --
    moving them degrades elements, so the line search shrinks the step for everyone -- and per-round
    motion fell 19x then 42x. The wall stops advancing while appearing to still be relocating.
    """
    dom._trainable_coords = []
    bnd = _boundary_vertices(dom) if on_boundary else set()
    for sp in coord_specs:
        tag = sp.get("tag")
        if not isinstance(tag, str):
            raise NotImplementedError(
                "relocate(...).remesh(...): a trainable coordinate was registered without the region it "
                "came from, so it cannot be re-derived after a remesh (vertex indices do not survive "
                "one). Re-tag it with `domain.variable(<region>, split=True)[axis].trainable()`."
            )
        parts = list(dom.variable(tag, split=True))
        parts[int(sp["axis"])].trainable(name=sp["name"])
        if on_boundary and on_boundary.get(sp["name"]):
            fresh = dom._trainable_coords[-1]
            keep = np.asarray([i for i in np.asarray(fresh["ids"], int) if int(i) in bnd], dtype=int)
            if keep.size == 0:
                raise RuntimeError(
                    f"relocate(...).remesh(...): region {tag!r} named only boundary vertices before the "
                    "remesh and names none after it, so there is nothing left to move. Its predicate no "
                    "longer describes the surface -- write one that tracks it, or drive the surface from "
                    "the outer loop."
                )
            fresh["ids"] = keep


def _remesh_between_rounds(fem: Any, rspec: Any, coord_specs: list, margin: np.ndarray) -> bool:
    """Refine the cells breaking the criterion, then put the problem back together on the new mesh.

    Returns False when nothing breaks it (there is then nothing to do). Mirrors what the steady
    h-driver does after a refinement -- re-tag the predicates, drop the gauge-pin cache -- plus the
    part only a relocation march needs: the movable vertices have to be re-derived, because the ones
    it was moving no longer exist.
    """
    import jno

    dom = fem.domain
    marked = np.flatnonzero(np.asarray(margin) > 0.0).astype(np.int64)
    if marked.size == 0:
        return False
    # Which movable sets were purely boundary BEFORE the mesher runs -- afterwards the old mesh, and
    # with it the only evidence of what the tag used to mean, is gone.
    _bnd_before = _boundary_vertices(dom)
    _on_boundary = {str(sp["name"]): all(int(i) in _bnd_before for i in np.asarray(sp["ids"], int)) for sp in coord_specs}
    if rspec.split:
        from .fem_refine import refine_domain

        refine_domain(dom, marked, copy=False)
    elif rspec.max_dofs is not None:
        # the budget caps the round, exactly as on the steady loop (see `_remesh_holding_dofs`)
        size = size_field_from_marks(dom, marked, refine_factor=rspec.refine_factor)
        _lo = rspec.hmin if rspec.hmin is not None else 0.5 * float(size.min())
        _hi = rspec.hmax if rspec.hmax is not None else 2.0 * float(size.max())
        _remesh_holding_dofs(
            dom,
            lambda nv: _hold_vertex_budget(dom, size, target=nv, hmin=_lo, hmax=_hi, shrink_only=True),
            count=_dof_counter(fem),
            n_dofs=int(fem.dofs),
            budget=float(rspec.max_dofs),
            hold=False,
            first_vertices=_vertex_count_model(dom)(size),
        )
    else:
        _remesh_to_size(dom, size_field_from_marks(dom, marked, refine_factor=rspec.refine_factor), copy=False)
    for _name, _pred in list(getattr(dom, "_tag_predicates", {}).items()):
        dom.tag(_name, _pred)
    dom.__dict__.pop("_gauge_pin_coords", None)  # same reason as every other rebuild in this file
    # A SURFACE objective does not survive this rebuild yet. Its region resolves fine twice -- once on
    # the old mesh and once eagerly on the new one (measured: 50 then 62 points, both concrete) -- and
    # then a THIRD time from inside the traced objective, where `tag_node_mask` intersects with the
    # catch-all "boundary" region through `jax.vmap` and converts the result to numpy, which a traced
    # mask cannot do. A volume objective is unaffected. Clearing the trainable registry before the
    # mesher, and re-sampling every region and its normals eagerly here, were both tried and neither
    # helps: the third resolution happens regardless, because `fem.eval` builds a fresh term list on
    # every call and so never hits the assembler's memo.
    _reregister_trainable(dom, coord_specs, _on_boundary)
    cur = jno.fem(fem._constraints, **fem._fem_kwargs)
    fem.__dict__.update(cur.__dict__)
    return True


def run_adaptive_relocate(fem: Any, spec: AdaptSpec, *, solve_fn: Any = None, **kwargs: Any) -> np.ndarray:
    """Drive ``FEM.solve(adapt=AdaptSpec(relocate=True, ...))`` -- **r-adaptivity** (mesh relocation).

    Relocate the mesh vertices tagged with :meth:`Variable.trainable` at **fixed connectivity** and no new
    DOFs, so a *fixed* node set concentrates at the solution's features; the relocation companion of the
    h-refinement :func:`run_adaptive_solve`. ``spec.relocate_method`` picks how:

    - ``"monge_ampere"`` (what :func:`jno.solve.relocate` builds) re-solves a Monge-Ampère problem each
      round from the **original** mesh with a freshly sampled monitor, so rounds never compound. Needs no
      line search -- the map is a gradient -- but each round is still validity-checked, because holding the
      untagged vertices truncates that map (:func:`_monge_ampere_displacement`).
    - ``"descent"`` walks the vertices down ``spec.objective`` -- evaluated *through the differentiable
      solve* (``∂(solve)/∂X``) -- with a **backtracking line search on ``det J``**, since on a stiff problem
      neither a stock optimiser nor an energy barrier can guarantee validity from outside the step control.

    Either way the loop keeps the **last valid mesh**: a round that would invert or diverge is dropped and
    the loop stops there rather than returning a broken mesh.

    Requires ≥1 coordinate tagged ``domain.variable(region)[i].trainable()`` before ``jno.fem`` (else raises).
    Mutates ``fem`` / its domain to the relocated mesh (like the refinement loop) and returns the solution there;
    ``fem.adapt_history`` traces the per-round objective and energy.

    **Scope.** 2D and 3D; scalar or vector; **any nodal-Lagrange order** (P1/P2/P3 measured); linear,
    nonlinear, transient, periodic and complex — everything but complex-*transient*, which ``jno.fem``
    rejects at build time. It does **not** compose with a geometry term (``coord.d(t) - v``): that driver
    owns the march.

    **The monitor only ever sees VERTEX values** (:func:`_vertex_values`), whatever the element order. At
    P2 and above the mid-edge DOFs are invisible to it, so the mesh adapts to the P1 sub-sampling of the
    field rather than to everything the field resolves. That is a real ceiling on what r-adaptivity buys
    at higher order, not merely an implementation note — a monitor built on the full basis would see more.
    """
    import jax
    import jax.numpy as jnp

    dom = fem.domain
    coord_specs = list(getattr(dom, "_trainable_coords", None) or [])
    if not coord_specs:
        raise ValueError(
            "FEM.solve(adapt=AdaptSpec(relocate=True)) found no trainable mesh coordinates to move. Tag the "
            "vertices to relocate with `x, y[, z] = domain.variable(region, split=True); x.trainable()` "
            "(per component) BEFORE `jno.fem(...)` -- otherwise there is nothing to relocate."
        )
    mode = getattr(fem, "_mode", "linear")
    if mode not in ("linear", "nonlinear", "transient"):
        # A complex *linear* form is mode "linear" (a real 2N block system) and relocates fine. A complex
        # *transient* problem is caught earlier at jno.fem build time (its assembly builds static real blocks
        # and does not thread runtime parameters, so it cannot carry a trainable coordinate yet).
        raise NotImplementedError(f"AdaptSpec(relocate=True): unsupported problem mode {mode!r}.")

    dim = int(dom.dimension)
    cells, _ = _mesh_cells(dom, "r-adaptivity (relocation)")
    cells_j = jnp.asarray(cells)
    pts0 = np.asarray(dom.mesh.points)[:, :dim].copy()
    pts0_j = jnp.asarray(pts0)
    n_verts = pts0.shape[0]
    names = [sp["name"] for sp in coord_specs]

    def _scatter(vals):
        p = pts0_j
        for sp in coord_specs:
            p = p.at[jnp.asarray(sp["ids"]), sp["axis"]].set(vals[sp["name"]])
        return p

    # Per-block value shape, needed to read VERTEX values out of a solution block. DOFs are node-major
    # (``node*vec + comp``) and a nodal Lagrange element numbers the mesh vertices FIRST, so every
    # component's vertex values are ``blk[: n_verts*vec].reshape(n_verts, vec)``.
    #
    # ``vec`` cannot be guessed from the block LENGTH, which is what this used to do. For a P2 vector
    # field ``nb % n_verts != 0`` (634 against 88 vertices), so the guess fell through to ``blk[:n_verts]``
    # -- the first ``n_verts/vec`` NODES times their components, read as though it were one value per
    # vertex. It did not raise. It relocated against a misread array (measured 1.4e-02 away from the true
    # component-0 vertex values, the scale of the solution itself), and it was the one configuration in a
    # sweep where element quality got WORSE: min |det J| 8.7e-03 -> 4.7e-03. The sibling h-adaptive path,
    # `_solve_vertex_values`, refuses this case outright -- so one of the two silently mangled what the
    # other declined to touch.
    #
    # ``field_points`` and ``offsets`` are per-FEM snapshots (unlike the domain's ``_fem_native_*``
    # records, which the next assembly clobbers), so reading them here is safe.
    _fpts = getattr(fem, "field_points", None)
    _off0 = list(fem.offsets) if getattr(fem, "offsets", None) is not None else None
    _vecs = None
    if _fpts is not None and _off0 is not None and len(_fpts) == len(_off0) - 1:
        _vecs = []
        for _i in range(len(_fpts)):
            _nn = int(np.asarray(_fpts[_i]).shape[0])
            _nb = int(_off0[_i + 1] - _off0[_i])
            _vecs.append(_nb // _nn if _nn and _nb % _nn == 0 else 1)

    def _vertex_values(blk, i):
        """Block ``i``'s values at the mesh VERTICES: ``(n_verts,)`` scalar or ``(n_verts, vec)`` vector."""
        nb = int(blk.shape[0])
        vec = (
            _vecs[i] if (_vecs is not None and i < len(_vecs)) else (nb // n_verts if n_verts and nb % n_verts == 0 else 1)
        )
        if vec > 1:
            if nb < n_verts * vec:
                raise NotImplementedError(
                    f"AdaptSpec(relocate=True): solution block {i} has {nb} DOFs for {n_verts} vertices at "
                    f"vec={vec}, so its vertex values are not a prefix and the monitor cannot be built."
                )
            return blk[: n_verts * vec].reshape(n_verts, vec)
        return blk[:n_verts]

    def _block_energy(u, pts, bounds):
        """Total Dirichlet energy summed over EVERY solution block (``bounds``) — so a scalar, a vector (per
        component), a **complex** field (its real + imaginary blocks) and a coupled multifield all contribute.
        A higher-order block reads its vertex DOFs (see :func:`_vertex_values`)."""
        e = 0.0
        for i in range(len(bounds) - 1):
            e = e + _dirichlet_energy_jax(pts, _vertex_values(u[bounds[i] : bounds[i + 1]], i), cells_j, dim)
        return e

    _march = _transient_march_fn(fem.operator) if mode == "transient" else None

    def _solve_at(vals):
        """The solution at the coordinate values ``vals`` -- differentiable in them (the keystone).
        Linear: ``A(X)⁻¹ b(X)``. Nonlinear: Newton (``custom_root`` keeps ``∂u/∂X`` exact). Transient:
        the *time-averaged* nodal state over the marched trajectory (relocate the mesh for the whole run)."""
        if mode == "linear":
            a_mat, b_vec = fem.operator.evaluate(vals)
            b = jnp.asarray(b_vec).reshape(-1)
            if hasattr(a_mat, "indices"):  # BCOO: differentiable sparse-direct — no O(n²) densify / O(n³) solve
                from .linear import sparse_lu_solve

                return sparse_lu_solve(a_mat, b)  # reverse-mode diff in A(X)'s values and b, so ∂u/∂X still flows
            return jnp.linalg.solve(jnp.asarray(a_mat), b)  # already dense (vertex C¹ / 1D): small, keep dense
        if mode == "nonlinear":
            from .newton_krylov import newton_default

            op = fem.operator
            u0 = jnp.zeros((int(op.size),), dtype=jnp.result_type(float))
            jac = (lambda uu: op.jacobian(uu, vals)) if getattr(op, "jacobian", None) is not None else None
            return newton_default(lambda uu: op.residual(uu, vals), u0, jacobian=jac)
        return _march(vals)  # transient: time-averaged nodal state over the marched trajectory

    # A TRACED objective: any weak-form expression, assembled like a `criterion=` and summed to the
    # scalar the descent already minimises. The three strings are mesh-quality functionals written in
    # terms of a monitor; an expression says what the MESH IS FOR instead -- e.g. a free surface found
    # by minimising the through-flow it should not carry.
    _obj_expr = None if isinstance(spec.objective, str) else spec.objective
    if _obj_expr is None and spec.objective not in ("energy", "equidistribution", "huang"):
        raise ValueError(
            f"AdaptSpec.objective must be 'energy', 'equidistribution', 'huang', or a weak-form "
            f"expression; got {spec.objective!r}."
        )
    if _obj_expr is not None:
        # The objective is a SCALAR, so it needs a scalar test function to be a weak term: multiplying a
        # scalar by a vector field's test function gives one entry per component, which assembles to a
        # different length than the scalar it came from and fails as a bare broadcasting error. On a
        # multifield problem (a velocity/pressure saddle -- the case this feature is for) the pressure
        # test is scalar, so pick the first scalar-valued field rather than making the caller know to.
        _fidx = int(getattr(spec, "metric_field", 0) or 0)
        if _vecs is not None and _fidx < len(_vecs) and _vecs[_fidx] > 1:
            _scalar_fields = [i for i, vc in enumerate(_vecs) if vc == 1]
            if not _scalar_fields:
                raise NotImplementedError(
                    "adapt(relocate=..., objective=<expression>): every field of this problem is "
                    f"vector-valued (components per field: {list(_vecs)}), so there is no scalar test "
                    "function to assemble a scalar objective against. Add a scalar field, or use one of "
                    "the string objectives."
                )
            _fidx = _scalar_fields[0]
        # Assembled ONCE, outside the descent: `_criterion_weak_terms` walks the form to recover the
        # test symbol and the region, which is Python-level work that must not repeat per iteration.
        _obj_weak, _ = _criterion_weak_terms(fem, _obj_expr, _fidx)
    if spec.relocate_method not in ("descent", "monge_ampere"):
        raise ValueError(f"AdaptSpec.relocate_method must be 'descent' or 'monge_ampere'; got {spec.relocate_method!r}.")
    # `objective="energy"` descends the RITZ functional of the form's own weak terms (#114), checked here
    # once -- before any descent -- for the conditions under which it has a minimum at all.
    _ritz_terms = (
        _ritz_weak_terms(fem, mode, {sp["name"]: jnp.asarray(pts0[sp["ids"], sp["axis"]]) for sp in coord_specs})
        if spec.objective == "energy"
        else None
    )

    def _block_defect(u, pts, bounds):
        """Mesh functional summed over every solution block — the mirror of :func:`_block_energy`, so a
        scalar / vector / complex / coupled multifield all contribute their own monitor. Which functional
        is :attr:`AdaptSpec.objective`; both take the same arclength monitor, so switching between them
        changes the functional alone."""
        d_ = 0.0
        for i in range(len(bounds) - 1):
            bf = _vertex_values(u[bounds[i] : bounds[i + 1]], i)
            if spec.objective == "huang":  # ("energy" never reaches here: it is the Ritz functional, `_ritz`)
                d_ = d_ + _huang_ea_jax(pts, pts0_j, bf, cells_j, dim)
            else:
                d_ = d_ + _equidistribution_jax(pts, bf, cells_j, dim)
        return d_

    def _ritz(u, vals):
        """``2 J(u) = a(u, u) - 2 l(u) = u . (R(u) + R(0))``, with ``R`` the form's FREE residual (no essential
        elimination) assembled on the moved geometry -- differentiable in the vertices through ``args``."""
        r_u = jnp.asarray(fem.eval(_ritz_terms, u, args=vals)).reshape(-1)
        r_0 = jnp.asarray(fem.eval(_ritz_terms, jnp.zeros_like(u), args=vals)).reshape(-1)
        return jnp.vdot(u, r_u + r_0)

    def _objective(vals):
        """What relocation descends -- :attr:`AdaptSpec.objective`. The FE energy is *also* computed and
        reported in ``adapt_history`` whichever objective is chosen, so the two are always comparable."""
        u = _solve_at(vals)
        pts = _scatter(vals)
        bounds = list(fem.offsets) if fem.offsets is not None else [0, int(u.shape[0])]
        if _ritz_terms is not None:
            obj = _ritz(u, vals)
        elif _obj_expr is not None:
            # `fem.eval` gives the term tested against every basis function, `int g phi_i`. Summing over
            # i is `int g (sum_i phi_i)` = `int g` exactly, because a Lagrange basis is a partition of
            # unity -- so this is the integral of the objective, not a mesh-dependent proxy for it.
            # `args=vals` is what makes it differentiable in the vertex positions: the assembly rebuilds
            # its geometry (and its facet normals) from those coordinates.
            obj = jnp.sum(jnp.asarray(fem.eval(_obj_weak, u, args=vals)))
        else:
            obj = _block_defect(u, pts, bounds)
        return obj, _block_energy(u, pts, bounds)

    val_grad = jax.jit(jax.value_and_grad(lambda arrs: _objective(dict(zip(names, arrs))), has_aux=True))

    def _min_detj(p):
        vv = p[cells]
        ee = np.stack([vv[:, i + 1] - vv[:, 0] for i in range(dim)], axis=1)
        return float(np.min(np.linalg.det(ee.transpose(0, 2, 1))))

    def _moved(arrs):
        p = pts0.copy()
        for i, sp in enumerate(coord_specs):
            p[sp["ids"], sp["axis"]] = np.asarray(arrs[i])
        return p

    floor = spec.quality_floor * _min_detj(pts0)
    arrs = [jnp.asarray(pts0[sp["ids"], sp["axis"]]) for sp in coord_specs]
    history: list[dict] = []

    if spec.relocate_method == "monge_ampere":
        # x = ξ + ∇φ is ABSOLUTE, not incremental: every round re-solves from the same computational
        # mesh with a freshly sampled monitor, so a round never compounds the previous round's error.
        ops = _p1_operators(pts0, cells, dim)
        sg_j, meas_j, wsum_j = (jnp.asarray(o) for o in ops[:3])
        cells_j2, n_local = jnp.asarray(cells), cells.shape[1]

        @jax.jit
        def _ma_round(arrs_in):
            vals = dict(zip(names, arrs_in))
            u = _solve_at(vals)
            pts = _scatter(vals)
            bounds = list(fem.offsets) if fem.offsets is not None else [0, int(u.shape[0])]
            blk = u[bounds[0] : bounds[1]]  # the monitor rides the FIRST field (cf. spec.metric_field)
            nb = int(blk.shape[0])
            veci = nb // n_verts if (n_verts and nb % n_verts == 0) else 1
            bf = blk.reshape(n_verts, veci) if veci > 1 else blk[:n_verts]
            m = _arclength_monitor_jax(bf, sg_j, meas_j, wsum_j, cells_j2, n_local, dim)
            disp = _monge_ampere_displacement(m, ops, cells, dim, n_relax=spec.ma_relax, dt=spec.ma_dt)
            obj = _ritz(u, vals) if _ritz_terms is not None else _block_defect(u, pts, bounds)
            return disp, obj, _block_energy(u, pts, bounds)

        # `max_iters` MOVES need `max_iters + 1` evaluations, so each history entry's ``objective`` is the
        # objective OF its own ``points`` rather than of the mesh one round earlier.
        best = -1
        for it in range(spec.max_iters + 1):
            disp, obj, e = _ma_round(arrs)
            history.append({"step": it, "objective": float(obj), "energy": float(e), "points": _moved(arrs)})
            # Keep the BEST mesh, not the last. Monge-Ampère does not descend this objective -- it solves a
            # different problem -- and holding the untagged vertices truncates its map, so a round genuinely
            # can make the mesh worse (badly, when few vertices are free: 13 of 57 raised the defect ~10%).
            # Descent cannot do this, its line search forbids it; the outer loop has to supply the guarantee.
            if best < 0 or float(obj) < history[best]["objective"]:
                best = it
            if it == spec.max_iters:
                break
            cand = [pts0_j[sp["ids"], sp["axis"]] + disp[jnp.asarray(sp["ids"]), sp["axis"]] for sp in coord_specs]
            # `not (x > 0)` rather than `x <= 0`: the relaxation is explicit in `ma_dt` and diverges past
            # its stability limit, and `nan <= 0` is False -- a diverged solve would sail through the
            # naive test and move the mesh to NaN. Folding should not happen for the whole map (it is a
            # gradient); a truncated map and a diverged relaxation both can.
            if not (_min_detj(_moved(cand)) > 0.0):
                break
            arrs = cand
        # Truncate to the accepted trajectory so the last entry IS the mesh handed back (and an animation
        # of `history` ends on it) rather than a rejected excursion past it.
        history[:] = history[: best + 1]
        arrs = [jnp.asarray(history[best]["points"][sp["ids"], sp["axis"]]) for sp in coord_specs]
        return _finish_relocate(fem, dom, coord_specs, arrs, pts0, n_verts, dim, cells, history, solve_fn, kwargs)

    _rspec = getattr(spec, "remesh_spec", None)
    _margin_of = _mesh_margin_fn(fem, _rspec.criterion) if _rspec is not None else None
    _breach_after = None  # the round on which relocation could no longer honour the condition
    _blocking = None  # per-cell margin of the step that could not be taken -- the cells to refine
    msq = [jnp.zeros_like(a) for a in arrs]  # RMSProp running average (near-feature gradients dwarf the rest)
    for it in range(spec.max_iters):
        (obj, e), g = val_grad(arrs)
        msq = [0.9 * m + 0.1 * gi**2 for m, gi in zip(msq, g)]
        stepdir = [gi / jnp.sqrt(m + 1e-8) for gi, m in zip(g, msq)]
        a = spec.lr
        # What a tight bound costs, MEASURED, so it is not a surprise: the step is full (0 halvings)
        # while the mesh has room, collapses to 21-24 halvings as it reaches the bound -- which is what
        # triggers the remesh -- and comes back at only 1-3 halvings afterwards, because a remesh MEETS
        # the target rather than beating it and so leaves almost no room. Per-round vertex motion is
        # then ~20x smaller than in the first segment, while the gradient is unchanged (4.7e-01 ->
        # 4.1e-01): the descent still wants to move, it is simply not allowed to.
        #
        # Relaxing this to "never worse than the mesh already is" was tried, to let a marginal mesh
        # keep stepping. It changed the motion by nothing at all -- after a remesh the mesh is
        # genuinely admissible, so the relaxed rule IS this rule -- and it cost the guarantee, since
        # the march could then end on a mesh that breaks the condition. Reverted. The fix worth having
        # is slack in the remesh target, not a weaker step test.
        for _ in range(25):  # backtracking line search: shrink the step until no element inverts
            cand = [ai - a * si for ai, si in zip(arrs, stepdir)]
            if _min_detj(_moved(cand)) > floor and (_margin_of is None or float(_margin_of(cand).max()) <= 0.0):
                break
            a *= 0.5
        else:
            # No admissible step. Without a mesh condition that means the relocation has reached the
            # validity limit and stops. WITH one it means relocation can no longer honour the condition
            # by moving nodes alone -- which is precisely when more nodes are the answer, so it becomes
            # the remesh trigger.
            #
            # The condition is tested INSIDE the line search rather than after the round for a measured
            # reason: one accepted step can carry the mesh far past the bound in a single move, and a
            # check that runs afterwards only reports the damage. Breach margins over a march grew
            # +0.019 -> +0.555 -> +1.070 -> +3.375 that way, on a bound of 1.7. Vetting the candidate
            # keeps every accepted mesh admissible instead.
            if _rspec is not None:
                _breach_after = it
                # Mark the cells that BLOCK the step, not the ones violating: the line search keeps the
                # accepted mesh admissible, so at the moment relocation gets stuck nothing violates yet
                # and marking on the current mesh finds nothing at all. The binding set is the cells
                # that would break under the smallest step still tried -- those are what more nodes fix.
                _blocking = _margin_of(cand)
            break
        arrs = cand
        # ``objective`` is what is descended (the equidistribution defect); ``energy`` is kept as a
        # diagnostic. ``points``: the moved vertices, so a relocation run can be animated.
        _entry = {"step": it, "objective": float(obj), "energy": float(e), "points": _moved(arrs)}
        if _rspec is not None:
            # Record the connectivity too, but only when a remesh can change it: without one the cells
            # are fixed and one array describes the whole march, while with one the `points` of two
            # rounds need not even share a length. The h-driver records cells for the same reason -- a
            # picture of the march needs the mesh each round actually had.
            _entry["cells"] = np.asarray(cells).copy()
        history.append(_entry)

    u_out = _finish_relocate(fem, dom, coord_specs, arrs, pts0, n_verts, dim, cells, history, solve_fn, kwargs)
    if _rspec is None or _breach_after is None:
        return u_out
    # The descent stopped because the mesh needs more nodes, not because it converged. Refine the cells
    # that broke the condition and resume with the rounds that are left: `_finish_relocate` has already
    # applied the motion and rebuilt the problem, so the mesh handed to the remesh is the moved one.
    _remaining = int(spec.max_iters) - int(_breach_after)
    _prev_history = list(getattr(fem, "adapt_history", []) or [])

    # Budget and size cap, both from the nested spec. An unreachable bound would otherwise refine
    # without end: MEASURED, before the line search enforced the condition, 44 -> 61 -> 110 -> 243 ->
    # 503 -> 1161 -> 2911 -> 7104 -> 15709 vertices, finishing as an out-of-memory failure inside the
    # solver rather than as anything naming the cause.
    def _give_up(why: str):
        """Stop remeshing -- but never hand back a mesh that breaks the condition without saying so."""
        _left = float(np.max(_mesh_margin_now(fem, _rspec.criterion)))
        if _left > 0.0:
            raise RuntimeError(
                f"relocate(...).remesh(criterion=...): {why}, and the mesh still breaks the condition "
                f"by {_left:.3e}. Relocation keeps every step admissible, so this is a mesh the "
                "refinement could not repair: raise the bound (an unstructured 2-D mesh bottoms out "
                "near cell_aspect 1.2-1.5), or give it more room with remesh(max_iters=/max_dofs=)."
            )
        return u_out

    if int(_rspec.max_iters) <= 0 or _blocking is None:
        return _give_up("the remesh budget is spent")
    if _rspec.max_dofs is not None and int(fem.dofs) >= int(_rspec.max_dofs):
        return _give_up("max_dofs is reached")
    if _remaining <= 0:
        return _give_up("the relocation rounds are spent")
    if not _remesh_between_rounds(fem, _rspec, coord_specs, _blocking):
        return _give_up("no cell could be marked")
    import copy as _copy

    _sub = _copy.copy(spec)
    _sub.max_iters = _remaining
    # One remesh spent. Without this the recursion may remesh once per remaining descent round.
    _sub.remesh_spec = _copy.copy(_rspec)
    _sub.remesh_spec.max_iters = int(_rspec.max_iters) - 1
    out = run_adaptive_relocate(fem, _sub, solve_fn=solve_fn, **kwargs)
    # One march, one history: the rounds before the remesh belong to it as much as the ones after.
    fem.adapt_history = _prev_history + list(getattr(fem, "adapt_history", []) or [])
    return out


def _finish_relocate(fem, dom, coord_specs, arrs, pts0, n_verts, dim, cells, history, solve_fn, kwargs):
    """Land a finished relocation: check validity, move the domain, drop the trainable tags, re-solve.

    Shared by both :attr:`AdaptSpec.relocate_method` branches -- the mesh they hand over is just a set of
    vertex positions, so everything downstream of "where do the nodes go" is identical."""
    import jno

    final = pts0.copy()
    for i, sp in enumerate(coord_specs):
        final[sp["ids"], sp["axis"]] = np.asarray(arrs[i])
    vv = final[cells]
    ee = np.stack([vv[:, i + 1] - vv[:, 0] for i in range(dim)], axis=1)
    # `not (x > 0)`, not `x <= 0`: NaN must fail this test too (a diverged Monge-Ampere relaxation
    # returns a non-finite mesh, and `nan <= 0` is False). Fail loud rather than re-solve on it.
    if not (float(np.min(np.linalg.det(ee.transpose(0, 2, 1)))) > 0.0):
        raise RuntimeError(
            "FEM.solve(adapt=relocate): the mesh is invalid (min det J <= 0, or non-finite). For "
            "relocate_method='descent' lower AdaptSpec.lr or raise AdaptSpec.quality_floor; for "
            "'monge_ampere' lower AdaptSpec.ma_dt (the relaxation is explicit and has a stability limit)."
        )

    # apply the relocation to the domain (connectivity-preserving), drop the trainable tags, re-solve plainly
    disp = np.zeros((n_verts, dim))
    for i, sp in enumerate(coord_specs):
        disp[sp["ids"], sp["axis"]] = np.asarray(arrs[i]) - pts0[sp["ids"], sp["axis"]]
    move_mesh(dom, disp, copy=False, check=True)
    dom._trainable_coords = []  # relocation consumed the tags; the moved vertices are now the geometry
    for _name, _pred in list(getattr(dom, "_tag_predicates", {}).items()):
        dom.tag(_name, _pred)
    # Drop the cached p.pin() gauge nodes so `_lower_gauge_pin` re-creates the single-vertex pin region
    # on the MOVED mesh. `move_mesh` resets the custom-tag state, and the pin's point-region is minted
    # by the front end rather than held in `_tag_predicates`, so nothing above re-derives it: the
    # rebuilt form then carried a trial-without-test term whose region no longer existed and `jno.fem`
    # refused it as a whole-domain volume. The transient driver already does this; this path did not.
    dom.__dict__.pop("_gauge_pin_coords", None)
    cur = jno.fem(fem._constraints, **fem._fem_kwargs)
    _sol = cur.solve(solve_fn, **kwargs)
    if hasattr(_sol, "eval"):
        _sol = _sol.eval()  # a transient (or otherwise deferred) solve is a trace node: evaluate it for its values
    u_final = np.asarray(_sol).reshape(-1)
    fem.__dict__.update(cur.__dict__)
    fem.adapt_history = history
    return u_final


def _drop_region_pools(d, tag: str) -> None:
    """Forget a region's sampled pools, so the next ``d.variable(tag, ...)`` REPLACES rather than aliases.

    ``Domain.sample`` refuses to clobber an existing sample: it walks ``tag``, ``tag_0``, ``tag_1`` ...
    until it finds a free name (`domain_class.py:5202`). That is right for a caller taking two different
    draws of one region, and wrong for a march, which re-samples the SAME region every time the mesh
    changes. Two consequences, both measured:

      * every rebuild adds another full pool -- shaped ``(1, n_steps+1, n_points, dim)``, so it grows
        with the time grid AND with the rebuild count -- and the old ones are never released;
      * the BASE name, which is what the constraints reference, keeps the OLD mesh's points, because the
        fresh sample went to the alias instead.

    Dropping the pools first makes the loop find ``tag`` free, so the new sample lands on the base name.
    """
    ctx = getattr(d, "context", None)
    if ctx is None:
        return
    for _pre in (tag, f"n_{tag}", f"v_{tag}", f"f_{tag}"):
        ctx.pop(_pre, None)
        _i = 0
        while ctx.pop(f"{_pre}_{_i}", None) is not None:
            _i += 1
    ctx.pop(f"__time_{tag}__", None)


def _march_mem_probe(tag: str, d=None) -> None:
    """Env-gated (``JNO_MARCH_MEMDEBUG=1``) breakdown of where a rebuilding march's memory sits.

    Diagnostic only -- the residual per-rebuild growth was chased twice by REASONING about which
    reference was retained, and both guesses were wrong. Measure the split instead: JAX device buffers
    vs Python heap vs the rest of RSS.
    """
    if os.environ.get("JNO_MARCH_MEMDEBUG", "") not in ("1", "true", "yes"):
        return
    import gc as _gc

    import jax as _jax

    try:
        _rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGESIZE") / 2**30
    except Exception:  # noqa: BLE001
        _rss = float("nan")
    _live = _jax.live_arrays()
    _dev = sum(int(getattr(a, "nbytes", 0)) for a in _live) / 2**30
    _counts: dict[str, int] = {}
    for o in _gc.get_objects():
        _t = type(o).__name__
        if _t in ("ndarray", "ArrayImpl", "function", "dict", "list", "Mesh", "Domain", "FEM"):
            _counts[_t] = _counts.get(_t, 0) + 1
    # The biggest live buffers, grouped by shape+dtype: a handful of LARGE arrays, not the many tiny
    # trajectory frames, is what actually moves RSS -- so print sizes, not just counts.
    _by: dict = {}
    for _a in _live:
        _k = (tuple(getattr(_a, "shape", ())), str(getattr(_a, "dtype", "?")))
        _n, _b = _by.get(_k, (0, 0))
        _by[_k] = (_n + 1, _b + int(getattr(_a, "nbytes", 0)))
    _top = sorted(_by.items(), key=lambda kv: -kv[1][1])[:6]
    _fmt = "  ".join(f"{k[0]}{k[1][:3]}x{v[0]}={v[1] / 2**20:.0f}MB" for k, v in _top)
    print(
        f"[memdebug {tag}] rss={_rss:.3f}GB jax_live={len(_live)} ({_dev:.3f}GB) "
        f"objs={ {k: _counts[k] for k in sorted(_counts)} } gc_tracked={len(_gc.get_objects())}\n"
        f"    top buffers: {_fmt}\n"
        f"    domain.context={len(getattr(d, 'context', {}) or {})} keys={sorted(getattr(d, 'context', {}) or {})[:14]}",
        flush=True,
    )


def _cp_take(cp, T_frames, u_frames, X_frames, _cells_for, layout, n_local, **flush_kw):
    """Hand the buffered frame tail to the checkpoint store, write it, and release it.

    ``n_local`` is how many frames this SEGMENT has emitted. The tail's segment-local frame indices --
    which is what ``_cells_for`` is keyed on -- therefore run ``n_local - len(X_frames) + k + 1``; the
    buffer is cleared each time, so it cannot be indexed by ``len(u_frames)`` any more.
    """
    base = n_local - len(X_frames)
    for k in range(len(X_frames)):
        cp.append(T_frames[k], u_frames[k], X_frames[k], _cells_for(base + k + 1), layout)
    cp.flush(**flush_kw)
    T_frames.clear()
    u_frames.clear()
    X_frames.clear()


@dataclass
class AdaptiveTrajectory:
    """Output of a **transient adaptive** solve (``FEM.solve(adapt=...)`` on a ``u.t`` problem).

    The mesh changes with time, so this is *not* a single ``(n_save, n_dofs)`` array — each saved
    frame lives on its own adapted mesh: ``times[i]`` ↔ ``states[i]`` (the nodal field) on
    ``meshes[i]`` (a ``(points, cells)`` pair; ``points`` ``(n_i, dim)``, ``cells`` ``(m_i, dim+1)`` —
    the same mesh object is shared between remeshes). Call :meth:`resample` to project every frame onto
    one reference mesh and get a uniform array for post-processing / plotting.

    Attributes:
        times: the frame times.
        states: one solution per frame.
        meshes: one mesh per frame.
        layouts: per-frame field layout (offsets, orders, cells); ``None`` for a scalar P1 field.
    """

    times: np.ndarray
    states: list
    meshes: list
    layouts: Any = None  # per-frame field layout (offsets/orders/vecs/cells_f/field_points); None = scalar-P1 legacy

    def __len__(self):
        return len(self.times)

    def final(self):
        """``(state, (points, cells))`` at the last time — the solution on the final adapted mesh."""
        return self.states[-1], self.meshes[-1]

    def resample(self, domain: Any, *, field: Any = None, fill: Any = "nearest", tol: float = 1e-9, k: int = 32):
        """Project every saved state onto ``domain``'s vertices. Returns ``(n_save, n_target_vertices)``
        for a single scalar field, ``(n_save, n_fields, n_ref)`` for a coupled all-scalar system, or —
        with ``field=i`` on a vector/mixed (e.g. Taylor-Hood) system — that field's ``(n_save, n_ref)``
        (scalar) / ``(n_save, n_ref, vec_i)`` (vector). The transfer is basis-aware (P1/P2, per component)
        via each frame's recorded per-field layout; a legacy scalar-P1 trajectory (no layouts — e.g. a
        moving-boundary run) uses the plain barycentric transfer of :func:`transfer_solution`. Frames are
        loss-free; this adds one interpolation per frame on demand.

        Args:
            domain: the target domain.
            field: for a vector/mixed system, the field index to return.
            fill: what target vertices outside a frame's mesh get: ``"nearest"`` (the nearest source
                simplex), a float, or ``"error"`` to refuse.
            tol: tolerance of the point location.
            k: candidate cells searched per point.

        Returns:
            The resampled states (shapes above).
        """
        import jax.numpy as jnp

        dim = int(domain.dimension)
        tgt = np.asarray(domain.mesh.points)[:, :dim].astype(np.float64)

        if self.layouts is not None:  # basis-aware / value-shape-aware projection from per-frame layouts
            n_fields = len(self.layouts[0]["offsets"]) - 1
            if field is None and any(v != 1 for v in self.layouts[0]["vecs"]):
                raise ValueError(
                    f"resample: this system has a vector field — pass field=i (0..{n_fields - 1}); a vector "
                    "field returns (n_save, n_ref, vec_i)."
                )
            if field is not None and not 0 <= int(field) < n_fields:
                raise ValueError(f"resample: field={field} out of range for {n_fields} field(s).")
            frames = []
            for u, (pts, cells), lay in zip(self.states, self.meshes, self.layouts):
                pts, cells = np.asarray(pts, np.float64), np.asarray(cells, np.int64)
                vals = _eval_fe_fields_at_points(
                    pts,
                    cells,
                    u,
                    lay["offsets"],
                    lay["orders"],
                    lay["cells_f"],
                    lay["vecs"],
                    [tgt] * n_fields,
                    dim=dim,
                    tol=tol,
                    k=k,
                    fill=fill,
                )
                if field is not None:
                    v = vals[int(field)]
                    frames.append(v[:, 0] if v.shape[1] == 1 else v)
                else:
                    blocks = [v[:, 0] for v in vals]  # all scalar (guarded above)
                    frames.append(blocks[0] if n_fields == 1 else jnp.stack(blocks, axis=0))
            return jnp.stack(frames, axis=0)

        # --- legacy scalar-P1 path (no per-frame layouts: a moving-boundary trajectory) ---
        if field not in (None, 0):
            raise ValueError("resample(field=...) needs a layout-carrying trajectory; this is a legacy scalar-P1 result.")
        frames = []
        for u, (pts, cells) in zip(self.states, self.meshes):
            pts, cells = np.asarray(pts, np.float64), np.asarray(cells, np.int64)
            nv = pts.shape[0]
            uu = jnp.asarray(u)
            if uu.shape[0] % nv:
                raise ValueError(
                    f"resample: a frame's state ({int(uu.shape[0])}) is not a whole number of scalar-P1 fields on {nv} vertices."
                )
            nf = uu.shape[0] // nv
            idx, w, inside = _locate_barycentric(pts, cells, tgt, tol=tol, k=k)
            wj, ij = jnp.asarray(w, dtype=uu.real.dtype), jnp.asarray(idx)
            blocks = [jnp.einsum("qk,qk->q", wj, uu[f * nv : (f + 1) * nv][ij]) for f in range(nf)]
            n_out = int((~inside).sum())
            if n_out and fill == "error":
                raise ValueError(
                    f"resample: {n_out} reference vertices fall outside a frame's mesh; use fill='nearest' or a constant."
                )
            if isinstance(fill, (int, float)) and n_out:
                keep = jnp.asarray(inside)
                blocks = [jnp.where(keep, b, jnp.asarray(fill, dtype=uu.dtype)) for b in blocks]
            frames.append(blocks[0] if nf == 1 else jnp.stack(blocks, axis=0))
        return jnp.stack(frames, axis=0)


def _field_layout(fem: Any) -> dict:
    """Per-field layout of an assembled native-Lagrange FEM, for the transient adaptive transfer:
    ``offsets`` (flat block boundaries), ``field_points`` (per-field DOF coords), ``orders`` (per-field
    element order), ``cells_f`` (per-field P{order} connectivity, cell-aligned with the P1 base mesh),
    ``vecs`` (per-field component count). Reads the per-FEM ``offsets``/``field_points`` snapshots plus
    the domain's ``_fem_native_*`` records -- which the NEXT assembly clobbers, so call this right after
    ``jno.fem(...)``. Fail-loud if the problem is not a native nodal-Lagrange assembly (the basis-aware
    transfer only tabulates nodal Lagrange bases)."""
    import jax.numpy as jnp

    d = fem.domain
    off = fem.offsets
    if off is None:  # single scalar field with no block structure
        n_state = int(jnp.asarray(fem._op.state0).reshape(-1).shape[0])
        _meta = getattr(fem._op, "metadata", None) or {}
        # A fused complex transient marches the stacked [Re; Im] state (2n) but its FIELD layout is the
        # n complex DOFs — halve, or the layout would misread [Re; Im] as an interleaved vec-2 field.
        off = [0, n_state // 2 if _meta.get("complex") else n_state]
    off = [int(x) for x in off]
    n_fields = len(off) - 1
    fpts = fem.field_points
    orders = getattr(d, "_fem_native_field_orders", None)
    cells_f = getattr(d, "_fem_native_assembly_cells_all", None)
    if fpts is None or orders is None or cells_f is None or len(fpts) != n_fields or len(orders) != n_fields:
        raise NotImplementedError(
            "transient adaptive remeshing requires a native nodal-Lagrange assembly (its per-field DOF "
            "coordinates / element orders / connectivity drive the basis-aware transfer); this problem "
            "assembled through another route (e.g. non-nodal RT/Nedelec/P0, or a non-native path)."
        )
    fpts = [np.asarray(p) for p in fpts]
    vecs = [(off[i + 1] - off[i]) // max(1, fpts[i].shape[0]) for i in range(n_fields)]
    return {
        "offsets": off,
        "field_points": fpts,
        "orders": [int(o) for o in orders],
        "cells_f": [np.asarray(c) for c in cells_f],
        "vecs": vecs,
    }


def _double_layout(layout: dict) -> dict:
    """The transfer/metric layout for a fused complex transient: the block state is the stacked
    ``[Re; Im]`` pair, so the imaginary half rides as a SECOND COPY of every field — same nodes, same
    order, same vec, offset by the total. The basis-aware transfer then carries both halves with no
    complex branch, exactly as :func:`jno._fem._duplicate_periodic` doubles the periodic blocks."""
    off = layout["offsets"]
    n_half = off[-1]
    return {
        "offsets": off + [n_half + o for o in off[1:]],
        "field_points": layout["field_points"] + layout["field_points"],
        "orders": layout["orders"] + layout["orders"],
        "cells_f": layout["cells_f"] + layout["cells_f"],
        "vecs": layout["vecs"] + layout["vecs"],
    }


def _scalar_vertex_metric(state: Any, layout: dict, mf: int, n_verts: int) -> np.ndarray:
    """Reduce the metric-driving field (possibly vector and/or P2) to a scalar field on the mesh
    VERTICES, to feed the scalar ZZ / Hessian estimator: per-node magnitude across components,
    restricted to the leading ``n_verts`` DOFs (``_promote_to_degree`` keeps the P1 vertices as ids
    ``0..n_verts-1``, and a P1 field's nodes ARE the vertices)."""
    off, vec = layout["offsets"], int(layout["vecs"][mf])
    blk = np.asarray(state[off[mf] : off[mf + 1]]).reshape(-1, vec)  # (n_nodes, vec)
    mag = blk[:, 0] if vec == 1 else np.sqrt((blk**2).sum(axis=1))
    return np.asarray(mag[:n_verts])


def run_adaptive_transient(
    fem: Any,
    spec: AdaptSpec,
    *,
    solve_fn: Any = None,
    save_ts: Any = None,
    nonlinear: Any = None,
    linear: Any = None,
    precond: Any = None,
    values: Any = None,
    **kwargs: Any,
) -> "AdaptiveTrajectory":
    """Drive ``FEM.solve(adapt=spec)`` for a **transient** problem: march the semidiscrete block and,
    every ``spec.every`` steps, remesh from the current field and carry the state onto the new mesh
    (:func:`transfer_solution`), so the mesh **tracks a moving feature**. Returns an
    :class:`AdaptiveTrajectory` (each frame on its own adapted mesh).

    **What drives a remesh.** ``spec.criterion`` when one is given, evaluated at the remesh time on the live state and the
    current mesh at every remesh: a ranking criterion marks cells (isotropic) or supplies the field whose
    Hessian is the metric (anisotropic); a ``jno.le``/``jno.ge`` **condition** is a trigger, rebuilding the
    mesh only when some cell breaks it (``adapt_history`` records ``remeshed: False`` for the rounds that
    held). Without a criterion, the recovery estimate / Hessian of ``spec.metric_field``. Both paths hold
    the DOF budget -- ``spec.max_dofs``, else the initial DOF count -- within 20 %: the anisotropic metric
    is normalised to it, the isotropic marked size field is scaled to it (:func:`_hold_vertex_budget`), so
    the wake coarsens instead of the mesh ratcheting up by ``refine_factor`` each round, and every remesh
    is counted and redone until it lands (:func:`_remesh_holding_dofs`).

    **Fields**: one or several coupled native-Lagrange fields — scalar or **vector**, **P1 or higher
    order (P2)**, and **mixed spaces** (e.g. Taylor-Hood P2 velocity + P1 pressure). State is carried
    across each remesh by a basis-aware, value-shape-aware transfer (:func:`_eval_fe_fields_at_points`);
    ``spec.metric_field`` picks the field driving the (scalar) metric, reduced to a per-vertex magnitude.
    The between-remesh march is :meth:`SemidiscreteTimeBlock.step` over a ``lax.scan`` — a **linear**
    θ-step, or for a **nonlinear** block (e.g. Navier–Stokes) a per-step Newton solve; the
    ``nonlinear=``/``linear=``/``precond=`` slots configure it. The remesh is the non-differentiable outer
    Python loop; the time grid is the block's fixed ``t0..t1`` at ``dt`` (remeshing never drifts time).

    **Scope — fail-loud on the rest** (a mis-transferred solve is silently wrong): **real**,
    **non-periodic**, native nodal-Lagrange fields only (non-nodal RT/Nédélec/P0 raise via
    :func:`_field_layout`); the driver owns the march (no whole-march ``solve_fn``, and ``x0=``/``time=``
    do not compose with a remesh — the DOF layout changes). The forward march is differentiable within
    each fixed-mesh chunk and through the transfers, but the *remesh decisions* are not (the AFEM-inverse
    pattern — freeze the mesh sequence, differentiate the chunks — applies).

    **Runtime parameters** are marched at the values named in the call, ``fem.solve(adapt=..., k=2.0)``
    (``values``); a parametric form without them is refused rather than marched at the parameters' stored
    values (0.0 for a fresh ``jno.np.parameter``) -- which is what happened, silently, before."""
    import jax
    import jax.numpy as jnp

    import jno

    from .backend_blocks import _block_time_grid

    if kwargs:
        raise TypeError(
            f"fem.solve(adapt=...) on a transient problem got unexpected keyword(s) {sorted(kwargs)!r}; "
            "a runtime parameter is passed by its name, the solver slots as nonlinear=/linear=/precond=."
        )
    if fem._constraints is None:
        raise ValueError("FEM.solve(adapt=...) requires a FEM built by jno.fem(...) (its constraint list is retained).")
    _pnames = list(getattr(fem._op, "runtime_parameter_exprs", None) or {})
    if _pnames and values is None:
        raise NotImplementedError(
            f"fem.solve(adapt=...) on a transient problem carrying runtime parameters {sorted(_pnames)!r}: the "
            "remeshing march is a host loop, so it returns frames, not a trace node `crux` could resolve, and "
            "marching at the parameters' stored values would silently answer a different problem. Name the "
            "values: " + ", ".join(f"{n}=..." for n in _pnames) + " in the same call."
        )
    step_args = None
    if values is not None:
        from ...trace import check_runtime_values

        check_runtime_values(dict(getattr(fem._op, "runtime_parameter_exprs", None) or {}), values)
        step_args = {n: jnp.asarray(v) for n, v in values.items()}
    if solve_fn is not None:
        raise NotImplementedError(
            "fem.solve(adapt=..., solve_fn=...) is not supported on a transient problem: the adaptive driver "
            "owns the time march (it steps between remeshes). Drop solve_fn (use the default θ-stepper), or drop adapt."
        )
    if getattr(fem, "_periodic", None) is not None:
        raise NotImplementedError(
            "fem.solve(adapt=...) with periodic ties on a transient problem is not supported yet "
            "(the remesh would need a periodic-aware state transfer)."
        )

    d = fem.domain
    dim = int(d.dimension)
    if dim not in (1, 2, 3):
        raise NotImplementedError(f"transient adaptive remeshing supports 1D/2D/3D meshes; got dimension {dim}.")

    cons, kw = fem._constraints, fem._fem_kwargs
    block = fem._op
    n_verts = int(np.asarray(d.mesh.points).shape[0])
    state = jnp.asarray(block.state0).reshape(-1)
    if jnp.iscomplexobj(state):
        raise NotImplementedError(
            "transient adaptive remeshing found a complex-dtype block state — a supported complex "
            "transient marches the REAL stacked [Re; Im] block; this one assembled through another route."
        )
    # A fused COMPLEX transient marches the real stacked [Re; Im] state: the transfer/metric see the
    # DOUBLED layout (the Im half rides as a second copy of every field), the remesh metric is the
    # MODULUS |u| = sqrt(Re² + Im²), and each saved frame is recombined to the complex field the user
    # authored against.
    is_cx = bool(block.metadata and block.metadata.get("complex"))
    # Per-field block layout (offsets / orders / vecs / P{order} connectivity / DOF coords), generalised
    # beyond scalar-P1: vector, higher-order (P2), and mixed (Taylor-Hood) fields are carried across a
    # remesh by the basis-aware transfer below. Read right after assembly — the domain's per-field
    # metadata is clobbered by the next one.
    layout = _field_layout(fem)  # the (complex) FIELD layout — what saved frames are described by
    tlayout = _double_layout(layout) if is_cx else layout  # what the stacked block state is laid out as
    off = layout["offsets"]
    n_fields = len(off) - 1
    cur_nverts = n_verts  # current mesh's vertex count (updates each remesh; drives the metric slice)
    mf = int(spec.metric_field)
    if not 0 <= mf < n_fields:
        raise ValueError(f"AdaptSpec.metric_field={spec.metric_field} is out of range for {n_fields} field(s).")

    def _frame(s):  # a saved frame: the complex field for a fused complex transient, the state itself else
        if not is_cx:
            return s
        half = s.shape[0] // 2
        return s[:half] + 1j * s[half:]

    key = _simplex_cell_key(dim)
    ts = np.asarray(_block_time_grid(block))  # fixed t0..t1 at dt -- unchanged by remeshing
    dt = float(block.dt)
    theta = float(block.metadata.get("theta", 1.0)) if block.metadata else 1.0
    n_steps = len(ts) - 1
    every = max(1, int(spec.every))

    # A criterion is read on this path too: it used to be ignored here, silently, so a phase-field
    # `criterion=phi*(1-phi)` refined on the recovery estimate of `metric_field` instead of on the interface.
    if isinstance(_resolve_criterion(spec.criterion, d), Constraint) and float(spec.theta) != 0.5:
        raise ValueError(
            f"adapt(criterion=jno.le(...)/jno.ge(...), theta={spec.theta}): a constraint marks every cell "
            "that breaks it, so there is no bulk fraction to choose and `theta` would do nothing. Drop "
            "`theta`, or pass a plain expression if you want Dorfler marking."
        )
    if spec.criterion is not None and is_cx:
        raise NotImplementedError(
            "adapt(criterion=...) on a complex transient is not wired: the criterion is assembled against the "
            "real stacked [Re; Im] state, whose halves it cannot tell apart. Drop criterion= to remesh on the "
            "modulus of `metric_field`."
        )

    # Transient budget: a CONSTANT DOF count + a FIXED edge-size window (from the initial mesh), so each
    # remesh REDISTRIBUTES ~the same number of DOFs to follow the moving feature — the mesh tracks it and
    # coarsens the wake, instead of ratcheting up by refine_factor every remesh like the steady loop (which
    # grows the mesh toward convergence). Budget = max_dofs if given, else the initial DOF count. It is
    # counted in DOFs, not vertices: it used to be handed to the mesher as a vertex count, so a Taylor-Hood
    # march (~9 DOFs per vertex) asked for max_dofs=4000 came back with 23,793 DOFs.
    h_typ0 = _mean_edge_length(d)
    hmin = spec.hmin if spec.hmin is not None else h_typ0 / 50.0
    hmax = spec.hmax if spec.hmax is not None else h_typ0 * 2.0
    budget = float(spec.max_dofs) if spec.max_dofs is not None else float(fem.dofs)

    def _snapshot():
        return (np.asarray(d.mesh.points)[:, :dim].astype(np.float64), np.asarray(d.mesh.cells_dict[key]).astype(np.int64))

    cur_mesh = _snapshot()
    times, states, meshes, layouts = [float(ts[0])], [_frame(state)], [cur_mesh], [layout]
    history: list[dict] = []
    cur = fem

    i = 0
    while i < n_steps:
        chunk = int(min(every, n_steps - i))
        blk = block  # capture the current-mesh block for the scan closure
        # Per-step solve config (nonlinear=/linear=/precond= slots) composed on the CURRENT-mesh block, so
        # a Navier-Stokes chunk gets its Newton (picard/damping) driver — re-composed after each remesh.
        # No slots -> (None, None) -> block.step's defaults (theta linear solve / newton_krylov), unchanged.
        if nonlinear is not None or linear is not None or precond is not None:
            from .solver_api import compose_transient_step_solvers

            lin_s, nonlin_s = compose_transient_step_solvers(nonlinear, linear, precond, cur, blk)
        else:
            lin_s, nonlin_s = None, None

        def _body(u, t, _blk=blk, _l=lin_s, _n=nonlin_s):
            un = _blk.step(u, t, dt, step_args, theta=theta, linear_solve=_l, nonlinear_solve=_n)
            return un, un

        state, traj = jax.lax.scan(_body, state, jnp.asarray(ts[i : i + chunk], dtype=state.dtype))
        for j in range(chunk):
            i += 1
            times.append(float(ts[i]))
            states.append(_frame(traj[j]))
            meshes.append(cur_mesh)
            layouts.append(layout)
        if i >= n_steps:
            break

        # Remesh (at the fixed budget above), then carry every field's block over. A criterion, when given,
        # says where to refine -- evaluated on the LIVE state and the current mesh (a callable criterion is
        # rebuilt against it). A CONDITION criterion is a trigger: the mesh is rebuilt only when some cell
        # breaks it, and a march on which it always holds never remeshes at all.
        crit = _resolve_criterion(spec.criterion, d) if spec.criterion is not None else None
        is_condition = isinstance(crit, Constraint)
        _full = np.asarray(state)
        # ...and at the time the state is AT. FEM.eval assembles at t = 0, so a criterion that reads the
        # time (a moving source, a switch-on) was otherwise marked where things stood at the start.
        _t_now = float(ts[i])
        marked = None
        if is_condition:
            marked = np.flatnonzero(_criterion_margin(cur, crit, _full, mf, t=_t_now) > 0.0).astype(np.int64)
            if marked.size == 0:
                history.append(
                    {"t": float(ts[i]), "n_dofs": int(tlayout["offsets"][-1]), "fields": n_fields, "remeshed": False}
                )
                continue
        old_pts, old_cells = cur_mesh
        if spec.anisotropic:
            if crit is not None and not is_condition:
                if _criterion_is_geometric(crit):
                    raise NotImplementedError(
                        "adapt(criterion=<per-cell geometry quantity>, anisotropic=True): a per-cell quantity has "
                        "no nodal field to build a Hessian metric from. Use the isotropic path "
                        "(anisotropic=False), or state it as a condition (jno.le/jno.ge) to trigger remeshes."
                    )
                # the criterion's own curvature drives the metric: an interface indicator `1 - phi^2` is a
                # ridge, and its Hessian stretches the elements along the interface and packs them across it
                u_v = _criterion_nodal(cur, crit, _full, mf, t=_t_now)[:cur_nverts]
            elif is_cx:  # the modulus drives the metric — refining on Re alone would miss a rotating phase
                _re = _scalar_vertex_metric(state, tlayout, mf, cur_nverts)
                _im = _scalar_vertex_metric(state, tlayout, mf + n_fields, cur_nverts)
                u_v = np.sqrt(_re**2 + _im**2)
            else:
                u_v = _scalar_vertex_metric(state, tlayout, mf, cur_nverts)  # scalar VERTEX field (vector/P2 reduced)
            _remesh_holding_dofs(
                d,
                lambda nv, _u=u_v: hessian_metric(d, _u, target_complexity=nv, hmin=hmin, hmax=hmax),
                count=_dof_counter(cur),
                n_dofs=int(cur.dofs),
                budget=budget,
                hold=True,
                hmin=hmin,
                hmax=hmax,
                hgrad=3.0,
            )
        else:
            if marked is None:
                if crit is not None:
                    eta, _est = _criterion_indicators(cur, crit, _full, mf, t=_t_now)
                elif is_cx:
                    _re = _scalar_vertex_metric(state, tlayout, mf, cur_nverts)
                    _im = _scalar_vertex_metric(state, tlayout, mf + n_fields, cur_nverts)
                    eta, _est = zz_error_indicators(d, np.sqrt(_re**2 + _im**2))
                else:
                    eta, _est = zz_error_indicators(d, _scalar_vertex_metric(state, tlayout, mf, cur_nverts))
                marked = dorfler_mark(eta, spec.theta)
            # Refine the marked cells by refine_factor RELATIVE to the rest, then scale the whole field to
            # the budget -- so the wake coarsens as the feature moves on, instead of the mesh ratcheting up.
            size = size_field_from_marks(d, marked, refine_factor=spec.refine_factor)
            _remesh_holding_dofs(
                d,
                lambda nv, _s=size: _hold_vertex_budget(d, _s, target=nv, hmin=hmin, hmax=hmax),
                count=_dof_counter(cur),
                n_dofs=int(cur.dofs),
                budget=budget,
                hold=True,
            )
        for _name, _pred in list(getattr(d, "_tag_predicates", {}).items()):  # flux tags re-derive on the new facets
            d.tag(_name, _pred)
        # Drop the cached p.pin() gauge nodes so `_lower_gauge_pin` re-creates the single-vertex pin region
        # on the NEW mesh (its point-region does not survive a remesh) — needed for a Taylor-Hood pressure
        # gauge under adapt=. Harmless when there is no pin.
        d.__dict__.pop("_gauge_pin_coords", None)
        cur = jno.fem(cons, **kw)  # re-assemble the same transient problem on the refined mesh
        block = cur._op
        cur_mesh = _snapshot()
        new_n = int(cur_mesh[0].shape[0])
        new_layout = _field_layout(cur)  # per-field layout on the refined mesh (read now, before any re-assembly)
        new_tlayout = _double_layout(new_layout) if is_cx else new_layout
        # Basis-aware, value-shape-aware state transfer: evaluate each OLD field at its NEW per-field DOF
        # coordinates using the OLD element's shape functions (P1 vertices / P2 midpoints / vector comps).
        # For a fused complex transient the doubled layout carries the Re and Im halves separately.
        vals = _eval_fe_fields_at_points(
            old_pts,
            old_cells,
            state,
            tlayout["offsets"],
            tlayout["orders"],
            tlayout["cells_f"],
            tlayout["vecs"],
            new_tlayout["field_points"],
            dim=dim,
        )
        state = jnp.concatenate([v.reshape(-1) for v in vals])
        off, layout, tlayout, cur_nverts = new_layout["offsets"], new_layout, new_tlayout, new_n
        history.append({"t": float(ts[i]), "n_dofs": int(tlayout["offsets"][-1]), "fields": n_fields, "remeshed": True})

    fem.__dict__.update(cur.__dict__)  # rebind to the final adapted mesh (matches the steady driver)
    fem.adapt_history = history
    return AdaptiveTrajectory(np.asarray(times), states, meshes, layouts=layouts)


def _geometry_motion_specs(fem: Any, dom: Any) -> list[dict]:
    """One record per geometry term: which mesh vertices it moves, along which axis, and the residual to
    evaluate. See :func:`jno.trace.mesh_velocity` for what makes a term a geometry term."""
    from ...trace import Variable, frozen_fields_in, mesh_velocity, substitute

    pts = np.asarray(dom.mesh.points)
    specs = []
    for term in fem._geometry:
        term = _unretagged(term)
        coord, _tvar, jac = mesh_velocity(term)
        ids = np.asarray(Variable._region_vertex_ids(dom, coord.tag, pts), dtype=int)
        if ids.size == 0:
            raise ValueError(f"jno.fem: the geometry term on region {coord.tag!r} matches no mesh vertices.")
        # Store the BARE Placeholder, not a typed view. A velocity like `0.05*(Tf.x*nx + Tf.y*ny)*ny` comes
        # back wrapped, and both `substitute` and `frozen_fields_in` walk the graph -- handed the wrapper
        # they find nothing, so the frozen field is never re-pinned and the derivative is never replaced.
        # The term then evaluates as `d(static coordinate)/dt`, which is identically zero: no motion, no error.
        bare = term._expr if hasattr(term, "_expr") else term
        # The two probe expressions are built ONCE here, not per step. They are what recovers the velocity
        # from the residual (see :func:`_geometry_velocity`), and their structure does not depend on the
        # mesh -- only their *values* do. Building them once is what lets `Crux.eval`'s compiled-function
        # cache, which is keyed on the op object, hit for the whole march instead of compiling every step.
        zero = 0.0 * coord
        specs.append(
            {
                "ids": ids,
                "axis": int(coord.dim[0]),
                "term": bare,
                "jac": jac,
                "coord": coord,
                "expr0": substitute(bare, {jac: zero}),
                "expr1": substitute(bare, {jac: zero + 1.0}),
            }
        )
    for s in specs:
        s["frozen"] = frozen_fields_in(s["term"])
        s["frozen_blocks"] = _frozen_blocks(fem, dom, s["frozen"], coord_tag=s["coord"].tag)
    return specs


def _still_regions(geometry: list) -> tuple:
    """``(held, moving)`` region tags of the geometry terms: ``held`` those whose velocity is the literal zero
    (``coord.d(t) - 0`` or ``coord.d(t)``), ``moving`` every other. A vertex named by any term is held on the
    axes no term names, so a region in ``held`` and in no ``moving`` term does not move."""
    from ...trace import BinaryOp, Jacobian, Literal, mesh_velocity

    held, moving = set(), set()
    for term in geometry:
        term = _unretagged(term)
        bare = term._expr if hasattr(term, "_expr") else term
        coord = mesh_velocity(term)[0]
        zero = isinstance(bare, Jacobian) or (
            isinstance(bare, BinaryOp)
            and bare.op in ("-", "+")
            and isinstance(bare.left, Jacobian)
            and isinstance(bare.right, Literal)
            and not np.any(np.asarray(bare.right.value))
        )
        (held if zero else moving).add(coord.tag)
    return tuple(sorted(held)), tuple(sorted(moving))


def _unretagged(expr: Any) -> Any:
    """``expr`` with every coordinate the quadrature retag rebound put back on its own region.

    ``jno.fem`` retags a weak term's coordinate Variables IN PLACE to the quadrature pool (see
    ``_retag_coords_for_quadrature``). A geometry term holding the same objects -- a free surface written
    the natural way reuses ``xs, ys`` in the capillary term and in the kinematic law -- then names region
    ``'fem_gauss'`` / ``'gauss_<tag>'``, which no vertex set answers to, and the march raised "has no
    location function". The weak form keeps its retag (its lazy operators re-read ``.tag``); the law gets
    clones on the recorded region, ``_jno_region_tag`` -- the recovery ``_region_and_support`` does."""
    import copy

    from ...trace import Placeholder, Variable, _iter_placeholder_children, substitute

    node = expr._expr if hasattr(expr, "_expr") else expr
    seen: set = set()
    mapping: dict = {}

    def visit(n):
        if not isinstance(n, Placeholder) or id(n) in seen:
            return
        seen.add(id(n))
        tg = getattr(n, "tag", None) if isinstance(n, Variable) else None
        if isinstance(tg, str) and (tg == "fem_gauss" or tg.startswith("gauss_")):
            clone = copy.copy(n)
            clone.tag = getattr(n, "_jno_region_tag", None) or (tg[6:] if tg.startswith("gauss_") else tg)
            mapping[n] = clone
        for kind, _attr, val in _iter_placeholder_children(n):
            for c in val if kind == "list" else (val,):
                visit(c)

    visit(node)
    return substitute(node, mapping) if mapping else expr


def _frozen_blocks(fem: Any, dom: Any, frozen: list, *, coord_tag: str = "?") -> dict:
    """``{frozen_id: (start, stop, vec)}`` — where each frozen field's OWN values sit in the flat state.

    A frozen field in a geometry law stands for a solved field, and the driver delivers the live state to
    it each step. It used to deliver the WHOLE flat state to every frozen field, and the readout then took
    its first ``n_vertices`` entries -- the first field's block. A law reading any other field of a coupled
    problem read the wrong field without a symptom (a law on a field that is 0 moved the mesh 0.1).

    Resolved from the field key the frozen field shares with its source, against this FEM's own block
    snapshot (``_block_field_keys`` / ``offsets`` / ``field_points``), so it is right whatever order the
    assembler put the blocks in. A frozen field of a symbol no weak form solves has no values in the state
    and is refused by name."""
    if not frozen:
        return {}
    n_state = int(np.asarray(fem._op.state0).reshape(-1).shape[0])
    keys = list(getattr(fem, "_block_field_keys", None) or [])
    offs = [int(o) for o in (fem.offsets or [0, n_state])]
    fpts = fem.field_points
    if not keys:  # a single field with no block structure
        keys = [getattr(frozen[0], "field_key", None)] if len(offs) == 2 else []
    if len(keys) != len(offs) - 1 or fpts is None or len(fpts) != len(keys):
        raise NotImplementedError(
            f"jno.fem: the geometry term on region {coord_tag!r} reads the solved field, but this problem's "
            "per-field block layout is not available (a non-native assembly), so the law cannot be handed "
            "its own field's values."
        )
    n_verts = int(np.asarray(dom.mesh.points).shape[0])
    blocks = {}
    for f in frozen:
        key = getattr(f, "field_key", None)
        if key not in keys:
            name = getattr(f, "name", "frozen[?]")
            raise ValueError(
                f"jno.fem: the geometry term on region {coord_tag!r} reads {name}, a field this problem does "
                "not solve -- no weak form in the list carries it, so the state holds no values for it. A "
                "geometry law can read only a solved field: add its equation, or write the law without it."
            )
        i = keys.index(key)
        s0, s1 = offs[i], offs[i + 1]
        n_nodes = int(np.asarray(fpts[i]).shape[0])
        vec = (s1 - s0) // max(1, n_nodes)
        if vec != int(getattr(f, "num_components", 1)):
            raise ValueError(
                f"jno.fem: the geometry term on region {coord_tag!r} reads {getattr(f, 'name', '?')} as a "
                f"{f.num_components}-component field, but its block holds {vec} component(s) per node."
            )
        # The readout maps VERTEX values onto the sample points, so a higher-order block is read through its
        # vertex DOFs, which the assembly numbers first (`_promote_to_degree` keeps the P1 vertices as DOFs
        # 0..n_verts-1; `_scalar_vertex_metric` relies on the same). A varying P2 field pins it in
        # tests/test_fem_geometry_law_reads_its_field.py. The coordinates are not compared against the mesh
        # here: after a move the FEM's DOF snapshot is the seed mesh while the domain has moved on.
        if n_nodes < n_verts:
            raise NotImplementedError(
                f"jno.fem: the geometry term on region {coord_tag!r} reads {getattr(f, 'name', '?')}, whose "
                f"block has {n_nodes} nodes for {n_verts} mesh vertices, so its vertex values cannot be read off it."
            )
        blocks[f.frozen_id] = (s0, s1, vec)
    return blocks


def _frozen_block_values(state: Any, block: tuple, n_verts: int) -> Any:
    """A frozen field's own VERTEX values out of the flat ``state``: ``(n_verts,)`` for a scalar field,
    ``(n_verts, vec)`` for a vector one (the state is node-major, ``node*vec + comp``)."""
    import jax.numpy as jnp

    s0, s1, vec = block
    blk = jnp.asarray(state).reshape(-1)[s0:s1]
    blk = blk if vec == 1 else blk.reshape(-1, vec)
    return blk[:n_verts]


def _tags_read(expr) -> list:
    """Every region tag the expression reads, in first-seen order.

    The mesh-motion driver rewrites a context entry per tag it hands to the compiled velocity, and it has
    to rewrite **all** of them: everything left at its seed value is frozen for the whole march. A law
    reading a second region's coordinates was silently stale -- with two tags over the identical vertex
    set and ``dy/dt = y``, reading its own tag compounded to 1.46410 while reading the twin returned
    1.40000, exactly the frozen-seed answer, with no error.

    Walks with :func:`jno.trace._iter_placeholder_children`, the single traversal shape the other trace
    walks use (:func:`mesh_velocity`, :func:`frozen_fields_in`)."""
    from ...trace import Placeholder, Variable, _iter_placeholder_children

    node = expr._expr if hasattr(expr, "_expr") else expr
    seen: set = set()
    tags: list = []

    def visit(n):
        if not isinstance(n, Placeholder) or id(n) in seen:
            return
        seen.add(id(n))
        if isinstance(n, Variable):
            t = getattr(n, "tag", None)
            if isinstance(t, str) and t not in tags:
                tags.append(t)
        for kind, _attr, val in _iter_placeholder_children(n):
            for c in val if kind == "list" else (val,):
                visit(c)

    visit(node)
    return tags


def _tag_facet_vertex_ids(dom: Any, tag: str, dim: int) -> np.ndarray:
    """The tag's boundary facets as MESH-VERTEX INDICES ``(E, k)``, ``k`` its vertex count.

    ``BoundaryRegion`` stores facets as vertex *coordinates*; under a connectivity-preserving move the
    incidence never changes, so resolving it to indices once lets the normals be recomputed from moved
    positions without touching the domain object."""
    from scipy.spatial import cKDTree

    region = (getattr(dom, "_boundary_regions", None) or {}).get(tag)
    ents = None if region is None else region.facets
    if ents is None or len(ents) == 0:
        return np.zeros((0, dim), dtype=np.int64)
    ents = np.asarray(ents)[:, :, :dim]
    tree = cKDTree(np.asarray(dom.mesh.points)[:, :dim])
    return np.asarray(tree.query(ents.reshape(-1, dim))[1]).reshape(ents.shape[0], ents.shape[1]).astype(np.int64)


def _facet_outward_sign(dom: Any, facet_ids: np.ndarray, dim: int) -> np.ndarray:
    """``(E,)`` of ±1 fixing the outward orientation of each tag facet, from the mesh **topology**.

    Delegates to :func:`jno.utils.solver.fem_facets.compute_face_normals`, which orients each boundary
    facet *away from its parent cell's opposite vertex*. That is exact for any topology; the mesh-centroid
    rule this replaces is only exact for a star-shaped domain, and on an annulus it gave the inner hole a
    normal pointing into the solid (``n·r̂`` = +1 where outward-from-material is -1). The old test did not
    see it because it asserted *agreement* with ``domain.normals_by_tag`` -- and both carried the same
    wrong convention, which is exactly how a shared representation hides a defect.

    The sign is resolved once on the seed mesh and then frozen, exactly as ``assemble_fem_native`` freezes
    it for :func:`~jno.utils.solver.fem_native._face_normals_jax`: it is locally constant, flipping only
    at element inversion, which the march's tangle check already rejects."""
    from .fem_facets import build_facet_connectivity, compute_face_normals

    facet_ids = np.asarray(facet_ids, dtype=np.int64)
    if facet_ids.size == 0:
        return np.zeros((0,), dtype=float)
    # Simplex-only, like everything else on the relocation path; `_mesh_cells` has already refused a
    # tensor-product mesh by name before any caller reaches here. Left as a literal rather than
    # derived from the mesh so it cannot half-work: deriving it would make this function *look*
    # cell-generic while the measures and gradients around it stayed barycentric.
    cell_type = "triangle" if dim == 2 else "tetrahedron"
    cells, _ = _mesh_cells(dom)
    conn = build_facet_connectivity(cells, cell_type)
    good = compute_face_normals(np.asarray(dom.mesh.points), conn, cells, cell_type)

    # Match each tag facet to its global boundary facet by its (order-independent) vertex set. Sorted
    # rows viewed as single records give a lexicographic key, so this is one searchsorted rather than a
    # dict lookup per facet -- 29 ms at 2340 facets and growing, on a library whose cost is its build.
    def _rowkey(a):
        a = np.ascontiguousarray(np.sort(np.asarray(a, dtype=np.int64), axis=1))
        return a.view([("", a.dtype)] * a.shape[1]).ravel()

    gkey, tkey = _rowkey(conn.face_nodes), _rowkey(facet_ids)
    order = np.argsort(gkey, kind="stable")
    pos = np.searchsorted(gkey[order], tkey)
    ok = pos < gkey.size
    j = order[np.clip(pos, 0, max(gkey.size - 1, 0))]
    ok &= gkey[j] == tkey
    if not ok.all():
        raise ValueError(
            f"jno.fem: a moving region names {int((~ok).sum())} facet(s) that are not boundary facets of "
            "the mesh. An interior facet has no outward normal -- tag the region on the boundary."
        )

    v = np.asarray(dom.mesh.points)[facet_ids, :dim]  # (E, k, dim)
    if dim == 2:
        t = v[:, 1] - v[:, 0]
        raw = np.stack([t[:, 1], -t[:, 0]], axis=1)
    else:
        raw = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    return np.where(np.einsum("ij,ij->i", raw, good[j]) >= 0.0, 1.0, -1.0)


def _vertex_normals_jax(pts, facet_ids, dim: int, sign):
    """Per-vertex outward unit normals from moved vertex positions -- pure JAX, differentiable in ``pts``.

    The facet normals come from :func:`~jno.utils.solver.fem_native._face_normals_jax` -- the one traced
    normal builder in the library, already used by the native surface assembly -- with the frozen outward
    ``sign`` from :func:`_facet_outward_sign`. Only the per-vertex averaging is here: accumulate each
    facet's normal at its vertices and renormalise, mirroring ``domain_class.py:1450-1458``. With the
    incidence resolved to indices that averaging is a scatter-add, which is what makes it traceable.

    This used to carry its own facet-normal geometry *and* its own orientation rule, i.e. a second copy of
    a quantity the library already computes. That is the shape this codebase's normal bugs keep taking, so
    there is now one producer and this is a consumer of it."""
    import jax.numpy as jnp

    from .fem_native import _face_normals_jax

    n = _face_normals_jax(pts, facet_ids, jnp.asarray(sign, dtype=pts.dtype))
    acc = jnp.zeros_like(pts)
    for a in range(facet_ids.shape[1]):
        acc = acc.at[facet_ids[:, a]].add(n)
    return acc / (jnp.linalg.norm(acc, axis=1, keepdims=True) + 1e-30)


def _geometry_velocity_fn(spec: dict, dom: Any):
    """Build ``velocity(pts, state, params, t) -> (n_ids,)`` for one geometry term: a **traced,
    differentiable** function of the vertex positions, evaluated in the spec's own ``ids`` order.

    This is what lets the march be scanned. :func:`Crux.eval` compiles each expression to
    ``raw_fn(models, ctx, ...)`` where ``ctx`` is a pytree of **arrays** (``jno/core.py:5016-5029``), so
    handing it a ctx whose tag entries are built from the *carried* positions makes the whole evaluation
    traceable -- rather than going through ``prepare_domain_data``, which mutates host state and cannot run
    inside ``lax.scan``. The compiler is reused rather than a second velocity evaluator written: two
    evaluators for one expression drift apart silently.

    Everything position-independent is resolved ONCE here -- the compiled expressions, the base context,
    the sample<->vertex permutations, the facet incidence. Only values are rebuilt per call.

    The two-point recovery is unchanged (see :func:`_geometry_velocity`): the term is a residual
    ``a·d(coord)/dt - v``, so evaluating it with the derivative replaced by 0 and by 1 gives ``-v`` and
    ``a - v``, hence ``v = -r0/(r1 - r0)``."""
    import functools

    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from scipy.spatial import cKDTree

    import jno

    from ...core import cse, fuse_laplacian
    from ...trace_compiler import TraceCompiler

    dim = int(dom.dimension)
    tag = spec["coord"].tag
    crux = jno.core([spec["expr0"], spec["expr1"]], domain=dom)
    base_ctx = dict(crux.prepare_domain_data(dom).context)
    models = eqx.tree_inference(crux._unwrapped_models)

    def _compile(op):
        raw = TraceCompiler.compile_traced_expression(cse(fuse_laplacian(op)), crux.all_ops)
        return eqx.filter_jit(functools.partial(raw, min_consecutive=1))

    fn0, fn1 = _compile(spec["expr0"]), _compile(spec["expr1"])

    # How EVERY tag the law reads relates to mesh vertices -- not just the driven one. A tag is sampled as
    # (B, T, N, D) on a transient domain; the samples are a spatial snapshot, so one (N, D) slice describes
    # them all. Resolved on the SEED mesh and then held fixed, which is the material-set (Lagrangian)
    # convention a moving driven set needs -- re-deriving it from moved points is what let a `where=`
    # region drift out of its own tag.
    verts = np.asarray(dom.mesh.points)[:, :dim]
    vtree = cKDTree(verts)
    live_tags: dict = {}  # tag -> {"sample_vid", "nkey", "facet_ids"}
    for _t in _tags_read(spec["term"]):
        # `n_<tag>` is that tag's NORMALS, not a point set -- `domain.variable(tag, normals=True)` hands
        # back normal components carrying it as their own tag. It is refreshed together with its owning
        # tag below; matching it against vertices would (and did) fail with a gap of exactly 1.0, a unit
        # normal compared against a coordinate.
        if _t.startswith("n_") and _t[2:] in base_ctx:
            continue
        _e = base_ctx.get(_t)
        if _e is None:
            continue  # not a context-backed region (a bare symbol / a parameter tag): nothing to refresh
        _a = np.asarray(_e)
        if _a.ndim < 2 or _a.shape[-1] < dim:
            continue
        _n = int(_a.shape[-2])
        _pts = _a.reshape(-1, _a.shape[-1])[:_n, :dim]
        _gap, _vid = vtree.query(_pts)
        # A tag whose samples are NOT mesh vertices (a `gauss_*` quadrature pool, a mesh-free resampled
        # region) cannot be moved with the mesh, so its values would go stale exactly as the second-tag
        # defect did. Refuse, rather than march on frozen coordinates.
        _tol = 1e-6 * max(float(np.ptp(_pts)), 1.0) if _pts.size else 1.0
        if _pts.size and float(np.max(_gap)) > _tol:
            raise NotImplementedError(
                f"jno.fem: the geometry term on region {tag!r} reads region {_t!r}, whose sample points are "
                f"not mesh vertices (worst gap {float(np.max(_gap)):.2e} > {_tol:.1e}) -- a quadrature pool "
                "or a mesh-free region. The driver cannot move those with the mesh, so the law would read "
                "the seed positions for the whole march. Write the law in terms of a vertex-backed region."
            )
        _nk = f"n_{_t}"
        _fids = _tag_facet_vertex_ids(dom, _t, dim) if _nk in base_ctx else None
        live_tags[_t] = {
            "sample_vid": np.asarray(_vid, dtype=np.int64),
            "nkey": _nk if _nk in base_ctx else None,
            "facet_ids": _fids,
            "sign": None if _fids is None else _facet_outward_sign(dom, _fids, dim),
        }

    # vertex -> sample, for the spec's DRIVEN ids: which entry of the evaluated residual belongs to which
    # driven vertex. Position-based, as the boundary readout is.
    ctx_tag = np.asarray(base_ctx[tag])
    n_samp = int(ctx_tag.shape[-2])
    tag_pts = ctx_tag.reshape(-1, ctx_tag.shape[-1])[:n_samp, :dim]
    gap, perm = cKDTree(tag_pts).query(verts[np.asarray(spec["ids"], dtype=int)])
    tol = 1e-6 * max(float(np.ptp(tag_pts)), 1.0)
    if float(np.max(gap)) > tol:
        raise ValueError(
            f"jno.fem: could not match region {tag!r}'s sample points to its mesh vertices "
            f"(worst gap {float(np.max(gap)):.2e} > {tol:.1e}). The velocity cannot be attributed to vertices."
        )
    perm = np.asarray(perm, dtype=np.int64)
    # A state-reading interface law (a Stefan front reading the solved field) carries FrozenField nodes.
    # Their nodal values and the mesh they sit on are delivered through the context -- see
    # `trace_evaluator._eval_frozen_field`. Baking them into the graph with `refreeze` is what forced a
    # host sync and pinned the law to the SEED state on the SEED mesh.
    frozen_ids = [getattr(f, "frozen_id", None) for f in (spec.get("frozen") or [])]

    # A parameter written INTO the law (`yb.d(tb) - v0*yb`) is what makes the interface law itself a
    # design variable. It reaches the compiled expression through `models`, which is an ARGUMENT of
    # `raw_fn`, so substituting a traced value there keeps `d/d(v0)` connected. Without this the
    # parameter is not merely non-differentiable but INERT: a geometry term is pulled out before the
    # weak-form assembly, so it never reaches the block's `runtime_parameter_exprs`, and the march ran
    # with the parameter's seed (measured: no motion at all, and no error).
    from .parametric_helpers import _collect_runtime_parameter_exprs

    _law_nodes: dict = {}
    for _e in (spec["expr0"], spec["expr1"]):
        _collect_runtime_parameter_exprs(_e, _law_nodes)
    law_param_lids = {nm: int(node.model.layer_id) for nm, node in _law_nodes.items()}

    def _with_value(model, value):
        """Replace a parameter model's single array leaf with ``value`` (traced or concrete)."""
        arrs, static = eqx.partition(model, eqx.is_inexact_array)
        leaves, treedef = jax.tree_util.tree_flatten(arrs)
        if len(leaves) != 1:
            raise NotImplementedError(
                f"jno.fem: a geometry-term parameter must be a plain `jno.np.parameter`; this one carries "
                f"{len(leaves)} array leaves, so its value cannot be substituted unambiguously."
            )
        new = jax.tree_util.tree_unflatten(treedef, [jnp.asarray(value, dtype=leaves[0].dtype).reshape(leaves[0].shape)])
        return eqx.combine(new, static)

    def _write(entry, values):
        """Broadcast an (N, D) spatial array into a context entry's (..., N, D) layout.

        Every leading (batch / time) slice gets the same positions: the mesh is one geometry per step, not
        one per sampled time. Writing only the first slice happens to work for a purely spatial expression
        and silently would not for anything that reads across the time axis."""
        e = jnp.asarray(entry)
        return jnp.broadcast_to(values.reshape((1,) * (e.ndim - 2) + values.shape), e.shape)

    def velocity(pts, state=None, params=None, t=None):
        mdl = models
        for _nm, _lid in law_param_lids.items():
            if params is not None and _nm in params:
                mdl = {**mdl, _lid: _with_value(mdl[_lid], params[_nm])}
        ctx = dict(base_ctx)
        for _t, _lt in live_tags.items():
            ctx[_t] = _write(base_ctx[_t], pts[_lt["sample_vid"]])
            if _lt["facet_ids"] is not None:
                ctx[_lt["nkey"]] = _write(
                    base_ctx[_lt["nkey"]],
                    _vertex_normals_jax(pts, _lt["facet_ids"], dim, _lt["sign"])[_lt["sample_vid"]],
                )
        if t is not None and "__time__" in base_ctx:
            # The TIME the velocity is evaluated at. A temporal variable does not live in the tag's own
            # pool -- the tag entry is (B, T, N, D) with D = dim, purely spatial -- it resolves from the
            # separate `__time__` context key (``trace_evaluator._eval_variable``, axis == "temporal").
            # Left at the seed grid, `r.reshape(-1)[perm]` reads the FIRST time slice, so a law with an
            # explicit `t` marched at t = ts[0] forever: `yb.d(tb) - tb` gave no motion at all, and
            # `- (1 + tb)` gave 1.40000 where forward Euler is 1.46000. No error either way.
            #
            # Every slice is filled with the SAME value rather than the step's sub-grid, which is what
            # makes the existing `[perm]` gather correct by construction: the mesh has one geometry (and
            # therefore one velocity) per step, not one per sampled time.
            ctx["__time__"] = jnp.full_like(jnp.asarray(base_ctx["__time__"]), t)
        if frozen_ids:
            if state is None:
                raise ValueError(
                    f"jno.fem: the geometry term on region {tag!r} reads the solved field, so its velocity "
                    "needs the current state. This is a driver bug -- report it."
                )
            ctx["__mesh_points__"] = pts
            # Each frozen field gets ITS OWN field's vertex values (see `_frozen_blocks`), not the whole flat
            # state: the readout takes the first n_vertices entries it is handed, which is the first field.
            _blocks = spec["frozen_blocks"]
            ctx["__frozen_values__"] = {
                fid: _frozen_block_values(state, _blocks[fid], verts.shape[0]) for fid in frozen_ids
            }
        r0 = jnp.asarray(fn0(mdl, ctx, batchsize=None, key=None)).reshape(-1)
        r1 = jnp.asarray(fn1(mdl, ctx, batchsize=None, key=None)).reshape(-1)
        # `[perm]` gathers the driven vertices out of the driven tag's FIRST (B, T) slice. With `__time__`
        # held constant above every slice carries the same value, so which one is read does not matter.
        return (-r0 / (r1 - r0))[perm]

    velocity.law_params = frozenset(law_param_lids)  # names the driver must accept from `fem.solve(...)`
    return velocity


def _geometry_velocity(spec: dict, dom: Any, state: Any) -> np.ndarray:
    """Evaluate one geometry term's velocity on the current mesh and state.

    The term is a *residual* ``a·d(coord)/dt - v = 0``, not a velocity, so the velocity is recovered by
    evaluating it twice with the derivative node replaced by a **constant field**: at 0 it reads ``-v``, at 1
    it reads ``a - v``, hence ``a`` by difference and ``v = -r0/a``. Two evaluations, no symbolic
    rearrangement, and it handles any term linear in the derivative (``2*yb.d(tb) - 1`` gives ``v = 0.5``).
    The stand-in is ``0*coord`` rather than a bare float so the expression keeps its shape *and* its domain
    reference -- a constant velocity would otherwise leave nothing for the evaluator to infer a domain from.

    A frozen field in the term is re-pinned to the live ``state`` first, which is what lets an interface law
    read the solution (a Stefan front ``-(k/L)·∇T·n``). ``substitute`` matches by identity and leaves nodes
    off the replacement path shared, so the derivative node survives that first pass and can still be found.

    **Not used by the march** — :func:`_geometry_velocity_fn` is, because this one goes through
    ``Crux.eval``, which mutates host state and so cannot run inside a ``lax.scan``. This is kept as the
    independent *oracle* the traced route is checked against (two evaluators for one expression drift
    apart silently, so the parity test is what keeps them honest).

    **Oracle scope: time-independent laws only.** It evaluates against the domain's own ``__time__`` grid
    and takes no ``t``, where the traced route is given the step time. Giving it one would mean a third
    substitution on top of the frozen-field/derivative pair below, whose ordering is already load-bearing
    (see :func:`_at`). A law with an explicit ``t`` is checked against its closed-form forward-Euler answer
    instead, which is a stronger oracle than this one anyway.
    """
    from ...trace import refreeze, substitute

    # Each frozen field is re-pinned to ITS OWN field's vertex values (see `_frozen_blocks`). Pinning the
    # whole flat state had the same defect as the traced route, which is why the parity test between the
    # two could not catch it.
    _nv = int(np.asarray(dom.mesh.points).shape[0])
    live = {
        f: refreeze(f, np.asarray(_frozen_block_values(np.asarray(state), spec["frozen_blocks"][f.frozen_id], _nv)))
        for f in spec["frozen"]
    }

    def _ev(node):
        # One `Crux` per term, built once and reused. `Crux.eval` keys its compiled-function cache on the
        # op OBJECT, so a *static* expression hits that cache and is compiled once for the whole march;
        # `domain=` is what makes it re-read the moved mesh (without it the call returns the mesh the crux
        # was built on). A term reading a frozen field still misses, because `refreeze` mints fresh nodes
        # each step by design -- that is the 3b half, and it needs the state delivered through the context
        # rather than baked into the graph.
        crux = spec.get("_crux")
        if crux is None:
            import jno

            crux = spec["_crux"] = jno.core([spec["expr0"], spec["expr1"]], domain=dom)
        return np.asarray(crux.eval([node], domain=dom)).reshape(-1)

    def _at(value):
        """Replace the derivative node with ``value``, THEN re-pin the frozen fields — not the other way
        round. ``substitute`` rebuilds every ancestor of what it replaces, so re-pinning first would rebuild
        the derivative node's parents and lose the identity this second substitution matches on; the
        replacement would silently do nothing and the recovered coefficient would read zero everywhere."""
        return _ev(substitute(value, live) if live else value)

    r0, r1 = _at(spec["expr0"]), _at(spec["expr1"])
    a = r1 - r0
    if not np.all(np.abs(a) > 1e-30):
        raise ValueError(
            f"jno.fem: the geometry term on region {spec['coord'].tag!r} has a vanishing coefficient on "
            "d(coord)/dt somewhere, so it states no velocity there. Write it as `coord.d(t) - velocity`."
        )
    v = -r0 / a

    # The velocity comes out in the region's SAMPLE order, which is not the mesh-vertex order and need not
    # even have the same length (a tag may sample a point that is not a vertex). Align by position, as the
    # boundary readout does -- never by index, which would silently permute the motion.
    #
    # The sample coordinates are read straight out of `domain.context` rather than evaluated through the
    # trace: it is the very array the trace would gather from, in the same order (checked at 2 mesh sizes),
    # and evaluating it instead cost two evaluations per term per step -- half of this driver's trace work.
    #
    # Reusing one compiled `jno.core` across steps IS safe, as long as `domain=` is passed on every call:
    # `Crux.eval` re-prepares the domain data when given one and reuses the cached data when not, so a bare
    # `core.eval([expr])` returns the mesh it was built on (measured 0.5 where the moved mesh gives 0.75)
    # while `core.eval([expr], domain=d)` returns 0.75 correctly. It is not done here because it is not
    # worth much: measured 1.10x over 12 steps, since the per-call cost is the domain re-preparation rather
    # than compilation. Cache the core when the re-preparation itself gets cheaper, not before.
    dim = int(dom.dimension)
    ctx = np.asarray(dom.context[spec["coord"].tag])
    tag_pts = ctx.reshape(-1, ctx.shape[-1])[: ctx.shape[-2], :dim] if ctx.ndim > 2 else ctx[:, :dim]
    if v.shape[0] != tag_pts.shape[0]:
        raise ValueError(
            f"jno.fem: the geometry term on region {spec['coord'].tag!r} evaluated to {v.shape[0]} values but the "
            f"region samples {tag_pts.shape[0]} points. A velocity must be one value per sample point; an explicit "
            "dependence on the time variable is not supported here (a region samples space x time) -- write the "
            "law in terms of the coordinates and the solved field instead."
        )
    from scipy.spatial import cKDTree

    verts = np.asarray(dom.mesh.points)[spec["ids"], :dim]
    dist, perm = cKDTree(tag_pts).query(verts)
    # 1e-6, not 1e-8: the sampled context is float32, so an exact match still lands ~1e-7 out. A genuine
    # mismatch is a point that is not a vertex at all, i.e. ~one element away -- five orders clear of this.
    tol = 1e-6 * max(float(np.ptp(tag_pts)), 1.0)
    if float(np.max(dist)) > tol:
        raise ValueError(
            f"jno.fem: could not match region {spec['coord'].tag!r}'s sample points to its mesh vertices "
            f"(worst gap {float(np.max(dist)):.2e} > {tol:.1e}). The velocity cannot be attributed to vertices."
        )
    return v[perm]


def _moving_mesh_condition(fem: Any, adapt: Any, d: Any, kwargs: dict) -> Any:
    """The ``adapt=`` spec of a moving-mesh march, validated -- or ``None`` without one.

    On a moving mesh ``adapt=`` means one of two things, checked between chunks of the march:

    * ``remesh(criterion=<mesh-geometry condition>)`` -- rebuild the mesh (new nodes, same topology)
      when the condition breaks on the moved vertices, e.g. ``jno.le(d.cell_aspect(), 3.0)``;
    * ``remesh(alpha=...)`` -- RECONNECT: keep every node where the motion left it and re-decide which
      of them form elements (the alpha shape). The topology may change, which is how two bodies that
      come within about ``2 alpha h`` merge.

    The rest is refused by name rather than run as something else:

    * another adapt kind, or a remesh with neither a condition nor ``alpha`` (it would remesh on the
      solution);
    * a law reading a region a remesh cannot re-derive. Vertex ids do not survive a remesh; the whole
      ``boundary`` (the topological boundary) and ``interior`` re-derive from the new mesh, but any other
      region is a positional predicate or a distance to the SEED facets, which names the wrong vertices
      once the surface has moved;
    * a traced solve: the remesh is a host decision and cuts the gradient through the vertex positions.
    """
    import jax

    from ...trace import mesh_velocity

    if adapt is None:
        return None
    head = (
        "jno.fem: on a moving mesh, adapt= rebuilds the mesh when a mesh-geometry CONDITION breaks -- "
        "`fem.solve(adapt=jno.solve.remesh(criterion=lambda d: jno.le(d.cell_aspect(), 3.0)))`. "
    )
    # `relocate()` is NOT in here: r-adaptivity is the one kind that composes cheaply with a moving
    # mesh. Vertex positions ride the CARRY, so relocating is a new `X` for the same compiled program --
    # no new nodes, no new connectivity, no rebuild and no XLA compilation. h-adaptivity is the opposite:
    # it changes shapes, which is what costs 8-15 s a time.
    # `anisotropic=True` is NOT in here either: it is the same mmg rebuild the criterion path
    # already takes, with a Hessian METRIC instead of a scalar size -- so it costs what an isotropic
    # remesh costs and buys direction. It still needs a criterion to say WHEN (see below).
    kinds = {"split": "refine()", "enrich": "enrich()"}
    kind = next((name for flag, name in kinds.items() if getattr(adapt, flag, False)), None)
    if kind is not None:
        raise NotImplementedError(head + f"jno.solve.{kind} is not supported with a geometry term.")
    if adapt.alpha is not None:
        # RECONNECT: the trigger is the cadence `every`, not a condition -- the point is to re-decide the
        # elements often enough to catch a gap as it closes, and the filter itself decides what survives.
        if int(d.dimension) != 2:
            raise NotImplementedError(
                f"jno.solve.remesh(alpha=...) is 2-D only; this domain is {int(d.dimension)}-D. In 3-D the "
                "Delaunay + alpha filter leaves sliver tetrahedra, a known PFEM problem needing its own fix."
            )
        if adapt.criterion is not None:
            raise NotImplementedError(
                "jno.solve.remesh(alpha=..., criterion=...): reconnection (re-triangulating the moved nodes) "
                "and a condition-triggered remesh (meshing the geometry afresh) are different operations, "
                "and combining them is not supported. Use one per solve."
            )
    elif getattr(adapt, "relocate", False):
        # r-ADAPTIVITY: like alpha, the trigger is the cadence `every`, not a condition -- there is no
        # "has the mesh gone bad" test to make, the vertices simply slide down the monitor each round.
        if int(d.dimension) != 2:
            raise NotImplementedError(
                f"jno.solve.relocate() on a moving mesh is 2-D only; this domain is {int(d.dimension)}-D. "
                "The area-preserving boundary slide needs the vertex's two boundary neighbours, which in "
                "3-D is an incident-triangle fan and is not wired."
            )
    else:
        if adapt.criterion is None:
            raise NotImplementedError(
                head + "A remesh with neither a criterion nor alpha= remeshes on the solution every few "
                "steps, which a moving mesh does not support."
            )
        saved = list(getattr(d, "_trainable_coords", None) or [])
        d._trainable_coords = []  # the condition asks about the mesh itself, not about coordinate parameters
        try:
            crit = _resolve_criterion(adapt.criterion, d)
        finally:
            d._trainable_coords = saved
        if not isinstance(crit, Constraint) or not _criterion_is_geometric(crit.residual):
            raise NotImplementedError(
                head + "This criterion is not one: a plain expression only ranks cells, and a condition on "
                "the solution says nothing about whether the moved elements are still fit to march on."
            )
    for term in fem._geometry:
        law = _unretagged(term)
        coord = mesh_velocity(law)[0]
        for tg in _tags_read(law):
            if tg in ("boundary", "interior", "n_boundary", "cell_size", "cell_metric") or tg.startswith("__time"):
                continue
            raise NotImplementedError(
                f"jno.fem: the geometry term on region {coord.tag!r} reads region {tg!r}, which cannot "
                "re-derive after a remesh: vertex ids do not survive one, and that region is found by a "
                "position (a predicate, or the distance to the seed facets), which names the wrong vertices "
                "once the surface has moved. With adapt=, state the motion on 'boundary' (the whole "
                "surface, re-derived from the topology) or 'interior'."
            )
    if any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(kwargs)):
        raise NotImplementedError(
            "jno.fem: adapt= on a moving mesh inside a traced solve (jax.grad / jax.jit). The remesh is a "
            "host decision and cuts the gradient through the vertex positions; differentiate the march "
            "without adapt=."
        )
    return adapt


def run_mesh_motion(
    fem: Any,
    *,
    adapt: Any = None,
    solve_fn: Any = None,
    nonlinear: Any = None,
    linear: Any = None,
    precond: Any = None,
    checkpoint: Any = None,
    _resume: Any = None,
    **kwargs: Any,
) -> "AdaptiveTrajectory":
    """March a transient problem whose ``jno.fem([...])`` list contains **geometry terms** — the mesh moves
    as those terms say, the physics marches on the moved mesh, and the state is carried across each move.

    Each step: evaluate every geometry term's velocity on the current mesh and state, scatter it into the
    vertices and axes those terms name, harmonically extend over everything they do *not* name
    (:func:`harmonic_extension`), move, re-assemble, and carry the state onto the moved mesh by
    conservative L2 projection (:func:`_l2_transfer_jax`) -- or, when a weak form reads the mesh velocity
    ``xi.d(ti)``, let the nodal values ride with their vertices (ALE, below). Returns an
    :class:`AdaptiveTrajectory`, one frame per moved mesh.

    **Method / scope** (house rule: fail loud on the rest).

    - **Operator-split ALE, explicit in the velocity.** The velocity is evaluated from the state at the
      *start* of each move, not solved implicitly with the interface position, so the scheme is first-order
      in the step — **measured**, not asserted: against a manufactured solution on a translating domain
      the observed rates are 1.14 / 1.12 / 1.12 / 1.10 moving, and 0.99 / 1.01 / 1.04 / 1.10 still. The
      motion multiplies the error *constant* by ~3x (that is the state transfer) and leaves the *order*
      intact. Refining ``h`` converges too, at 1.51 → 1.76 toward the expected 2 for P1, and P2 is ~18x
      more accurate than P1 on the same moving mesh, so higher order still pays here.

      A caveat for anyone repeating that measurement: the temporal and spatial errors have **opposite
      signs**, so comparing directly against ``u*`` shows rates of +1.4 then −0.4 as they cancel and
      separate again. That looks like a scheme that stops converging and is only a contaminated
      measurement — compare against a fine-``dt`` reference on the *same* mesh instead, which cancels the
      spatial error exactly.

      The term-list spelling reads like a coupled equation and this is not one — moving the mesh
      implicitly would need the coordinates as unknowns in the monolithic system.
    - **Two ways to carry the state**, chosen by the weak form:

      * *No weak form reads the mesh velocity:* the state is re-projected onto the moved mesh, which
        transports the field under the mesh motion. Right for a field whose material is quasi-stationary
        while the domain deforms.
      * *A weak form reads it* (``xi.d(ti)``, ``yi.d(ti)`` -- ``jno.fem`` rewrites them into one internal
        vertex field ``w``): ALE. The form states transport relative to the mesh, ``u_t + (c - w)·∇u``, so
        the nodal values ride with their vertices and nothing is transferred; each step receives
        ``w = (X_{n+1} - X_n)/dt`` for every vertex, harmonically extended ones included. This is the
        non-conservative ALE form (mass and operator on the end configuration), backward Euler. Measured
        (``tests/test_fem_ale_mesh_velocity.py``): a mesh translating rigidly with the material
        reproduces the fixed-mesh diffusion march to 1.1e-15, and a Gaussian advected past a mesh
        moving at half its speed meets its closed form to 2.0 % (5.2 % on the fixed mesh). The field
        needs a P1 Lagrange field in the problem to borrow the vertex basis from.
    - **The transfer is diffusive**, though far less so than the pointwise re-interpolation it replaced
      (a marginally-resolved peak loses ~9 % rather than ~33 %, and refining ``dt`` now helps instead of
      hurting). See :func:`_l2_transfer_jax` for the measurements and for what would remove it entirely.
    - **Backward Euler only** in practice: ``θ`` is read from the block's metadata, and the only way to
      set it is ``fem.solve(time=jno.solve.theta(...))``, which the slot guard below rejects. Crank–
      Nicolson on a moving mesh is not reachable today.
    - **Connectivity-preserving, unless told to remesh.** A move that would invert an element raises
      (:func:`move_mesh` ``check``). With ``adapt=jno.solve.remesh(criterion=jno.le(d.cell_aspect(), b))``
      the march runs in chunks of ``every`` steps; after each, the condition is checked on the moved
      mesh, and where it breaks the mesh is rebuilt (mmg, at the starting vertex budget), the problem
      re-assembled on it, and the state carried across by basis-aware interpolation. Measured on a top
      edge bulging as ``y' = 2 y sin(pi x)`` (``tests/test_fem_moving_mesh_remesh.py``): worst aspect
      6.27 -> 3.19 with one remesh, the surface where the plain march puts it, a constant field exact
      to 4e-16. A condition that always holds reproduces the plain march exactly. Scope: the laws may
      read only ``boundary`` and ``interior`` (any other region is found by a position that does not
      follow a moved surface), the remesh is a host decision (refused under ``jax.grad``), and a
      ``.trainable()`` starting geometry is refused. Each remesh also drifts a curved boundary's
      enclosed area (mmg, ~6e-3 measured on a disk).
    - Boundary conditions on a moving surface must be **natural** or tied to a whole-boundary / held tag —
      those re-derive on the moved mesh. A Dirichlet BC pinned to the moving surface by a spatial
      sub-predicate would not follow the motion.
    - **Any nodal-Lagrange field(s), real, non-periodic** — scalar or vector, P1 or higher, mixed orders
      across a coupled system (a Taylor–Hood pair moves as one), in 2D or 3D, linear or **nonlinear** (the
      block's Newton branch). All of those are covered by tests. Complex, periodic, a non-nodal family
      (RT / Nédélec / Hermite / Argyris / Morley) and a custom ``solve_fn`` each raise. Note the nonlinear
      branch takes the composed ``nonlinear=``/``linear=``/``precond=`` slots instead of ``_step_solve``
      (``SemidiscreteTimeBlock.step`` threads ``linear_solve`` only through the linear path), so a
      nonlinear march reaches a sparse-direct Newton rather than ``newton_krylov`` at its own defaults.
    - **Needs ``jax_enable_x64``** and raises without it — see the guard below for the measurement.
    - **Every frame on the block's own time grid.** There is no ``save_ts=``: it used to be accepted here
      and silently ignored (a request for 3 frames returned the grid's 4), and it evaded the
      unknown-keyword check below precisely by being a named parameter. It now raises with everything
      else. Sampling *between* frames would mean interpolating a state across two different meshes — a
      second transfer error on top of the march's own, not a formatting choice.
    """
    import jax
    import jax.numpy as jnp

    import jno

    from .backend_blocks import _block_time_grid

    if fem._constraints is None:
        raise ValueError("A geometry term requires a FEM built by jno.fem(...) (its constraint list is retained).")
    if solve_fn is not None:
        raise NotImplementedError(
            "fem.solve(solve_fn=...) with a geometry term is not supported: the mesh-motion driver owns the "
            "time march. Drop solve_fn (use the default θ-stepper), or drop the geometry term."
        )
    if getattr(fem, "_periodic", None) is not None:
        raise NotImplementedError("A geometry term with periodic ties is not supported yet.")
    if not jax.config.jax_enable_x64:
        # The state transfer projects onto the moved mesh, which means locating each cell's QUADRATURE
        # points in the old mesh -- interior points, where the barycentric solve is far less accurate than
        # it is at a vertex. Measured in float32: the located weights carry 3.9e-04 against the reference
        # basis, and a mesh that does not move at all then drifts 1.5e-03 from the fixed-mesh march. With
        # x64 the same case matches to 2.6e-10. Refusing beats returning that quietly; the assembly is
        # float64 regardless (see `SemidiscreteTimeBlock.solve`).
        raise NotImplementedError(
            "jno.fem: a geometry term (`coord.d(t) - velocity`) needs jax_enable_x64. The state transfer "
            "locates quadrature points in the previous mesh, and in float32 that carries ~4e-4, enough for "
            "a stationary mesh to drift 1.5e-3 over a march. Enable x64:\n"
            "    jax.config.update('jax_enable_x64', True)"
        )

    d = fem.domain
    dim = int(d.dimension)
    if dim not in (2, 3):
        raise NotImplementedError(f"mesh motion supports 2D/3D simplicial meshes; got dimension {dim}.")
    _cp_resumed = False
    if checkpoint is not None and _resume is None and getattr(checkpoint, "resume", True):
        # Continue an interrupted march rather than starting over. `latest.npz` holds both the SOURCE
        # mesh+state the next segment transfers FROM and the domain it starts ON -- restore the domain,
        # then hand the rest to the ordinary resume path, the same one every rebuild takes.
        from .march_checkpoint import load as _cp_load

        # Only a MISSING store means "start fresh". A store that exists but cannot be read is a
        # broken checkpoint, and silently restarting would throw away the run it was meant to save --
        # so that raises. (It used to be swallowed, and a tuple budget that failed to deserialise
        # restarted the march without a word.)
        if os.path.exists(os.path.join(os.path.expanduser(checkpoint.path), "manifest.json")):
            _man_r, _res_r, _ = _cp_load(checkpoint.path)
        else:
            _res_r = None
        if _res_r is not None:
            _dm = _res_r.pop("domain", None)
            if _dm is not None:
                _dc = np.asarray(_dm[1]).astype(np.int64)
                _domain_from_arrays(d, np.asarray(_dm[0]), _dc, _boundary_edges_from_triangles(_dc), copy=False)
            _resume, _cp_resumed = _res_r, True
    _cond = _moving_mesh_condition(fem, adapt, d, kwargs)

    cons, kw = fem._constraints, fem._fem_kwargs
    if _cp_resumed:
        # The domain now carries the CHECKPOINT's mesh, but its region pools still hold the sample
        # points of the mesh this process meshed at startup, and a geometry law bound to those would
        # read seed positions for the whole march. Re-tag and re-sample before anything binds -- the
        # same refresh a rebuild does after it swaps the mesh, just driven off the constraints because
        # the motion specs do not exist yet.
        for _name, _pred in list(getattr(d, "_tag_predicates", {}).items()):
            d.tag(_name, _pred)
        d.__dict__.pop("_gauge_pin_coords", None)
        # Re-sample what the domain ACTUALLY holds. The motion specs do not exist yet, so there is no
        # spec list to read tags off; `context` is the set of regions already materialised on the old
        # mesh, which is exactly the set that is now stale. `initial_0`/`initial_1` are split
        # components of `initial` -- refreshing the base tag regenerates them.
        _ctx = {k for k in getattr(d, "context", {}) if not k.startswith("__")}
        _bases = set()
        for _k in _ctx:
            _h = _k.rsplit("_", 1)
            _bases.add(_h[0] if len(_h) == 2 and _h[1].isdigit() else _k)
        for _tag in sorted(_bases & (_ctx | set(getattr(d, "_mesh_pool", {}) or {}))):
            _drop_region_pools(d, _tag)
            for _kw in ({"normals": True, "split": True}, {"split": True}):
                try:
                    d.variable(_tag, **_kw)
                    break
                except Exception:  # noqa: BLE001 -- an interior region has no normals; coordinates suffice
                    continue
    block = fem._op
    n_verts = int(np.asarray(d.mesh.points).shape[0])
    state = jnp.asarray(block.state0).reshape(-1)
    if jnp.iscomplexobj(state):
        raise NotImplementedError("mesh motion is real-only (the state transfer / mesh motion are); complex is future.")
    # The layout the transfer needs is read from the REBUILT problem below, since that is the one the
    # march actually steps; this early `off` only sizes the complex check above.

    # Make the assembly a FUNCTION of the vertex positions, once, instead of rebuilding it every step.
    # `Variable.trainable()` on a spatial coordinate registers it as a runtime parameter that
    # `_apply_coord_params` scatters into the P1 geometry before the element Jacobian is formed; the
    # transient block then re-forms A and M from `args` inside `step` (see `SemidiscreteTimeBlock`). One
    # spec per axis, covering EVERY vertex, since any of them may move.
    #
    # ONE route, for prescribed and state-reading velocities alike. An earlier version split them, on the
    # belief that a state-reading law needed the rebuild to refresh a host array behind the frozen-field
    # readout. That was wrong twice over: `move_mesh` does refresh `domain.mesh_connectivity` (measured
    # 1.0 -> 1.5 across a move), and the actual cause of the NaN was the BiCGStab breakdown that
    # `_step_solve` now avoids. With that fixed, forcing the state-reading case down this route reproduces
    # the rebuild route exactly (final ymax 0.9902 either way), so the split bought nothing and is gone.
    _axis_names = [f"__meshmotion_x{a}__" for a in range(dim)]
    # A coordinate the USER tagged `.trainable()` is where the mesh STARTS; the driver's own registration
    # is where the mesh IS at each step. Different roles, so they compose -- this used to raise, on the
    # reading that "two specs writing the same axis would silently let one win". They cannot: the user's
    # tag seeds the scan's initial carry and is never put in `args`, while the driver's axis params carry
    # the evolving positions and are supplied every step from that carry. Together they complete the
    # coordinate table -- free AND determined = the march moves it, from a design-variable start.
    #
    # The driver's own registration from an earlier `solve()` on the same domain is neither: it is dropped
    # and re-made below, so a second solve behaves like the first (without that distinction, solving twice
    # raised).
    _init_coords = [sp for sp in (getattr(d, "_trainable_coords", None) or []) if sp["name"] not in _axis_names]
    _init_specs = [
        {"ids": np.asarray(sp["ids"], dtype=int), "axis": int(sp["axis"]), "name": str(sp["name"])} for sp in _init_coords
    ]
    if _cond is not None and _init_specs:
        raise NotImplementedError(
            "jno.fem: a `.trainable()` starting geometry does not survive a remesh -- its vertices are replaced. "
            "Drop adapt=, or the trainable coordinate."
        )
    d._trainable_coords = []  # re-registered from the CURRENT mesh just below
    _all_parts = d.variable("__meshmotion_all__", where=lambda *c: np.ones_like(np.asarray(c[0]), dtype=bool), split=True)
    for _a, _nm in enumerate(_axis_names):
        _all_parts[_a].trainable(name=_nm)
    _coord_ids = np.asarray(d._trainable_coords[0]["ids"], dtype=int)
    # The sides the geometry terms hold still (`xl.d(tl) - 0`): an essential value g(x, t) there is read at
    # positions that do not change, so the build may take it. Only for this build, never left on the domain.
    d.__dict__["_mesh_motion_still"] = _still_regions(fem._geometry)
    try:
        cur = jno.fem(cons, **kw)  # rebuilt ONCE, now parametric in the vertex positions
    finally:
        d.__dict__.pop("_mesh_motion_still", None)
    block = cur._op
    state = jnp.asarray(block.state0).reshape(-1)

    # Per-field element order / value shape / P{k} connectivity, for the state transfer. Read HERE,
    # immediately after the rebuild, because the next assembly on this domain overwrites the
    # `_fem_native_*` records it comes from. It also raises for a non-nodal family (RT / Nedelec /
    # Hermite / Argyris / Morley), which is the fail-loud this driver wants: the transfer tabulates a
    # nodal Lagrange basis, and there is nothing sensible it could do with an edge or a normal-moment DOF.
    # The layout is CONSTANT over the march -- the move preserves topology, so every field's connectivity
    # and DOF count are the same at every frame; only the vertex positions differ.
    try:
        layout = _field_layout(cur)
    except NotImplementedError as _e:
        raise NotImplementedError(f"jno.fem: a geometry term needs a nodal-Lagrange assembly. {_e}") from _e
    off = [int(x) for x in layout["offsets"]]
    if _cond is not None and _cond.alpha is not None and any(int(o) != 1 for o in layout["orders"]):
        raise NotImplementedError(
            "jno.solve.remesh(alpha=...) carries the state across a reconnection by identity -- every node "
            "stays where it is, so every P1 value is still its own. A P2 (or higher) field has DOFs on the "
            f"EDGES, and reconnection makes new ones: this problem has orders {list(layout['orders'])}, and a "
            "new edge bridging two bodies has its midpoint in the void, where no old element can be read. "
            "Use P1 fields (a stabilised equal-order pair for flow)."
        )
    if _resume is not None and _resume.get("carry") == "identity":
        # After a RECONNECTION the node set is unchanged, in the same order -- only the elements differ --
        # so a P1 state is already the state on the new mesh. Nothing to interpolate, nothing to lose.
        state = jnp.asarray(_resume["old"][2])
    elif _resume is not None:
        # A segment after a remesh: carry the state across a CHANGED NODE SET. Pointwise nodal
        # interpolation is what `_l2_transfer_jax`'s docstring warns about (27.6 % of a peak over 2
        # steps), and it showed: on a laser-heated drop, whose field is a 300 -> 3000 K layer a few
        # cells thick, one remesh cost 540 K of peak and 6 % of the thermal energy. Use the conservative
        # Galerkin projection where it applies -- P1 only, because the point-location stencil is P1.
        _opts, _ocells, _ostate, _olay = _resume["old"]
        _p1_ok = all(int(o) == 1 for o in _olay["orders"]) and all(int(o) == 1 for o in layout["orders"])
        # `key` is resolved further down; this block is guarded to dim == 2, so the cell type is known.
        _new_cells_now = np.asarray(d.mesh.cells_dict["triangle"]).astype(np.int64) if dim == 2 else None
        if _p1_ok and dim == 2:
            state = jnp.asarray(
                _l2_project_across_meshes(
                    np.asarray(_opts),
                    np.asarray(_ocells),
                    np.asarray(_ostate),
                    _olay,
                    np.asarray(d.mesh.points),
                    _new_cells_now,
                    layout,
                    dim,
                    total_dst=int(layout["offsets"][-1]),
                )
            )
        else:
            _vals = _eval_fe_fields_at_points(
                _opts,
                _ocells,
                jnp.asarray(_ostate),
                _olay["offsets"],
                _olay["orders"],
                _olay["cells_f"],
                _olay["vecs"],
                layout["field_points"],
                dim=dim,
            )
            state = jnp.concatenate([jnp.asarray(v).reshape(-1) for v in _vals])

    # Runtime parameter VALUES (a coefficient, a neural field) travel with the coordinates. Without this
    # they were accepted by `**kwargs` and silently discarded: the block exposes them in
    # `runtime_parameter_exprs` and the assembly reads them from `args`, but `args` only ever held the
    # mesh-motion axes -- so a moving-mesh solve used each parameter's SEED value and reported no error,
    # and any gradient with respect to one was identically zero. An unknown name raises rather than being
    # swallowed, matching what the ordinary (non-motion) transient path does.
    # A parameter can live in the WEAK FORM (reaches the assembly through `args`) or in a GEOMETRY TERM
    # (reaches the velocity through its compiled expression's `models`), and the two take different
    # routes. Both are validated together and split below, once the velocity functions exist; the names
    # are disjoint sets, so a parameter used in both places is delivered to both.
    _step_params = set(getattr(block, "runtime_parameter_exprs", None) or {}) - set(_axis_names)
    _user_args: dict = {}
    _law_args: dict = {}

    def _coord_args(pts_now):
        """The moved vertices, in the layout `_apply_coord_params` scatters from (one per axis), plus any
        weak-form parameter values the caller supplied."""
        out = {nm: jnp.asarray(pts_now[_coord_ids, ax]) for ax, nm in enumerate(_axis_names)}
        out.update(_user_args)
        return out

    def _step_solve(step_op, rhs, u0, diag_fn):
        """The θ-step solve for this march, GMRES rather than the block's default BiCGStab.

        BiCGStab **breaks down** on the parametric branch's step operator and returns NaN. Measured on a
        29-dof heat problem whose step matrix has condition number 2.5: a direct solve gives a clean
        answer, CG with the very same Jacobi preconditioner converges to 2.4e-10, BiCGStab *without* the
        preconditioner converges to 1.4e-10 -- and BiCGStab *with* it returns NaN. The parametric branch
        imposes Dirichlet by ROW REPLACEMENT, which leaves the operator non-symmetric, and JAX's BiCGStab
        carries no breakdown handling. GMRES does not break down there (the same reason the complex
        real-equivalent block already asks for it).

        This is a **general** defect of that branch, not of mesh motion; it is repaired here rather than in
        `SemidiscreteTimeBlock.step` because changing the default Krylov method for every parametric
        transient is a wider blast radius than this change should carry.

        **Tolerance and budget -- this is what the march's wall time was.** Two defects compounded:

        1. ``tol=1e-10`` is below float32 eps (1.2e-7), the default working precision, so the termination
           test could never fire and every solve ran to its cap.
        2. ``maxiter=None`` means ``10*n`` OUTER iterations, each of ``restart`` inner ones -- 10140 outer
           at 1014 dofs. That is a scipy convention for un-restarted GMRES and is wildly wrong here.

        Jacobi-preconditioned GMRES on this row-replaced (non-symmetric) operator stagnates rather than
        converging quickly, so the cap, not the tolerance, sets the price. Measured at 1014 dofs over 5
        steps, all giving an IDENTICAL answer (final ymax 1.02525 against the forward-Euler reference
        1.02525, field finite, max 1.0000):

        ===========================  ==============
        ``tol=1e-10``, no cap          159 s/step
        ``tol=1e-6``, no cap          30.8 s/step
        ``tol``=eps-scaled, cap 20    **0.80 s/step**
        ===========================  ==============

        i.e. ~200x, for a solve that was already converged after two outer iterations -- the previous
        state is an excellent initial guess and the step correction is small.

        **Limitation:** the budget is fixed, so a stiffer step (much larger ``dt*kappa``, or a mesh fine
        enough that Jacobi is too weak) can exhaust it and return an under-solved step *silently* -- a
        residual check here would be traced away, since this runs inside the jitted step. The march's
        accuracy is covered instead by the first-order convergence test against the analytic domain.
        """

        dd = diag_fn()
        inv = 1.0 / jnp.where(jnp.abs(dd) > 1e-30, dd, 1.0)
        n = int(jnp.asarray(rhs).shape[0])
        eps = float(jnp.finfo(jnp.asarray(rhs).dtype).eps)
        from .krylov import gmres as _scaled_gmres

        out, _ = _scaled_gmres(
            step_op,
            rhs,
            x0=u0,
            tol=max(1e-10, 100.0 * eps),  # a tolerance the working precision can actually reach
            atol=0.0,
            restart=min(n, 40),
            maxiter=20,  # bounded: this operator stagnates, so the cap is the price
            M=lambda x: inv * x,
        )
        return out

    key = _simplex_cell_key(dim)
    ts = np.asarray(_block_time_grid(block))  # fixed t0..t1 grid; moving the mesh never changes the grid
    dt = float(block.dt)
    theta = float(block.metadata.get("theta", 1.0)) if block.metadata else 1.0
    _start = 0 if _resume is None else int(_resume["start"])
    ts = ts[_start:]  # a segment after a remesh marches the rest of the grid
    n_steps = len(ts) - 1
    if _cond is not None:
        # The remesh budget is fixed ONCE, from the mesh the march started on, exactly as the transient
        # remesher fixes it: each remesh redistributes the same DOF count inside the same edge window.
        if _resume is None:
            # Two different length scales, deliberately. The mmg CLAMPS are global bounds on what the
            # mesher may produce, so they stay scalars; the ALPHA FILTER's threshold is per-cell and on
            # a graded mesh has no single value, so slot 3 is a per-node field.
            _h0 = _per_node_edge_length(d)
            _budget = (
                _cond.hmin if _cond.hmin is not None else float(np.min(_h0)) / 50.0,
                _cond.hmax if _cond.hmax is not None else 2.0 * float(np.max(_h0)),
                float(_cond.max_dofs) if _cond.max_dofs is not None else float(cur.dofs),  # DOFs, not vertices
                _h0,  # the STARTING length scale: the alpha filter's threshold must not drift as cells stretch
            )
        else:
            _budget = _resume["budget"]
        _every = max(1, int(_cond.every))

    # The step is compiled ONCE and reused, so the march re-traces nothing per step. `dt`, `theta` and the
    # linear solve are closed over as constants; only the state, the time and the moved vertices are
    # traced. Worth **2.9x** end-to-end (21.1 s -> 7.3 s, 1014 vertices, 20 steps, identical answer).
    #
    # That win is only visible once `_step_solve` has a reachable tolerance and a bounded budget: while
    # every step was burning its whole GMRES budget, the same jit measured 1.0x and looked worthless. A
    # microbenchmark here once claimed 574x for it, which was wrong in the other direction -- it timed the
    # jitted step without `block_until_ready`, measuring how long it took to QUEUE the step, not to run it.
    # The per-step slots, composed once: `nonlin_s` drives the implicit solve inside a step (and a
    # sparse-direct Newton assembles the backward-Euler step tangent itself -- `step` handles that),
    # `lin_s` replaces the built-in theta-step solve. With no slots given both are None and the march
    # keeps its previous behaviour exactly: `_step_solve` on the linear path, `newton_krylov` defaults
    # on the nonlinear one.
    lin_s = nonlin_s = None
    if nonlinear is not None or linear is not None or precond is not None:
        from .solver_api import compose_transient_step_solvers

        lin_s, nonlin_s = compose_transient_step_solvers(nonlinear, linear, precond, fem, block)
    _lin = lin_s if lin_s is not None else _step_solve

    _jstep = jax.jit(
        lambda u_, t_, a_: block.step(u_, t_, dt, args=a_, theta=theta, linear_solve=_lin, nonlinear_solve=nonlin_s)
    )

    # Connectivity is PRESERVED by construction here (move_mesh never retriangulates), so every frame can
    # share one cell array instead of copying it. A frame-per-copy costs n_steps x n_cells x (dim+1) x 8 B
    # of identical data -- ~240 MB for 100k cells over 100 steps, for nothing. Points genuinely differ per
    # frame and are still copied.
    shared_cells = np.asarray(d.mesh.cells_dict[key]).astype(np.int64)
    _pts0 = np.asarray(d.mesh.points)[:, :dim].astype(np.float64)

    # ── everything below here is hoisted: it depends on CONNECTIVITY and tag membership, never on where
    # the vertices currently are, so it is resolved once and rides the scan as a constant.
    #
    # Region membership is FROZEN at t0. That is required for static shapes, and it is also the fix for a
    # defect the per-step re-resolution carried: a `where=` region re-resolved on the MOVED points leaves
    # its own predicate as soon as it succeeds in moving, so its vertices silently drop into the harmonic
    # extension and the harder it is driven the less it moves. The driven set is a MATERIAL set -- the
    # Lagrangian convention every ALE code uses. Freezing alone used not to be enough (the velocity was
    # evaluated against the tag's re-sampled points, a different point set from the frozen vertices, so
    # the alignment then failed); that is resolved because the velocity now reads the positions it is
    # handed rather than the tag's context. The two had to land together, and do.
    specs = _geometry_motion_specs(cur, d)
    vel_fns = [_geometry_velocity_fn(sp, d) for sp in specs]

    _law_params = set().union(*(getattr(vf, "law_params", frozenset()) for vf in vel_fns)) if vel_fns else set()
    _init_params = {sp["name"] for sp in _init_specs}
    _accepted = _step_params | _law_params | _init_params
    _unknown = set(kwargs) - _accepted
    if _unknown:
        raise TypeError(
            f"jno.fem: fem.solve() got unexpected keyword argument(s) {sorted(_unknown)!r} for a moving-mesh "
            f"problem. Runtime parameters on this problem: {sorted(_accepted)!r}."
        )
    _user_args.update({k: jnp.asarray(v) for k, v in kwargs.items() if k in _step_params})
    _law_args.update({k: jnp.asarray(v) for k, v in kwargs.items() if k in _law_params})

    # The starting geometry. A `.trainable()` coordinate the caller supplied a value for is scattered into
    # the seed positions, so `d(anything)/d(X0)` flows through the whole march; unsupplied, it is simply
    # the mesh as meshed. This is the ONLY place a user coordinate tag enters -- deliberately not `args`,
    # where it would race the driver's per-step axis parameters.
    X0 = jnp.asarray(_pts0)
    for sp in _init_specs:
        if sp["name"] in kwargs:
            X0 = X0.at[jnp.asarray(sp["ids"]), sp["axis"]].set(jnp.asarray(kwargs[sp["name"]]).reshape(-1))

    disp_rows, disp_cols, named_np = [], [], np.zeros(n_verts, dtype=bool)
    written = np.zeros((n_verts, dim), dtype=bool)
    for sp in specs:
        # Two terms naming the same vertex AND the same axis state two velocities for one degree of
        # freedom. Regions may overlap (a corner belongs to both edges), so this is easy to write by
        # accident -- and scattering in list order would just let the last one win. Index-only, so it is
        # decided here rather than per step.
        clash = written[sp["ids"], sp["axis"]]
        if clash.any():
            raise ValueError(
                f"jno.fem: two geometry terms both prescribe axis {sp['axis']} of "
                f"{int(clash.sum())} vertex/vertices (region {sp['coord'].tag!r} overlaps an earlier "
                "term). One coordinate can have only one velocity — narrow the regions so they do not "
                "overlap on that axis."
            )
        written[sp["ids"], sp["axis"]] = True
        disp_rows.append(jnp.asarray(np.asarray(sp["ids"], dtype=np.int64)))
        disp_cols.append(int(sp["axis"]))
        # A vertex named on ANY axis is Dirichlet data for the extension, with its untagged columns held
        # at zero -- per-axis tagging is literal, so an untagged column does not drift.
        named_np[sp["ids"]] = True
    named_j = jnp.asarray(named_np)

    # Only an INTERIOR cell whose quadrature leaves the old mesh is a fault: a cell touching the boundary
    # genuinely leaves it when that boundary moves outward, and the transfer clamps those to the nearest
    # simplex as the pointwise route did. Boundary-ness is connectivity, so it is hoisted.
    _bfac = _mesh_boundary_facets(d)[1]
    _on_bnd = np.zeros(n_verts, dtype=bool)
    _on_bnd[unique_values(np.asarray(_bfac).reshape(-1))] = True
    interior_cell_j = jnp.asarray(~_on_bnd[shared_cells].any(axis=1))
    # ALE: a weak form that reads `coord.d(t)` states the transport relative to the moving mesh itself
    # (`u_t + (c - w).grad u`), so the nodal values RIDE with their vertices -- transferring them as well
    # would count the mesh advection twice. jno.fem rewrote those rates into this one vertex field; each
    # step delivers it the discrete motion of every vertex, harmonically extended ones included.
    _mv = getattr(cur, "_mesh_velocity", None)
    _mv_fid = None if _mv is None else _mv.frozen_id

    def _march_step(carry, t0c):
        # `topo` rides the CARRY rather than the closure, so the connectivity reaches the compiled scan as
        # a TRACER. A reconnection that keeps every shape (a Delaunay edge flip -- measured, the common
        # case by 6:1) then swaps values in the carry and the same compiled program serves it. Closing
        # over it instead is what used to force a rebuild, at one XLA compilation and ~31 s per flip.
        u_c, X_c, bad, topo = carry
        # 1) MOVE: each geometry term drives its own vertices along its own axis; everything the terms do
        #    not name relaxes harmonically around them (so a moving boundary drags the interior smoothly,
        #    and a moving interior region lets the mesh around it accommodate).
        disp = jnp.zeros((n_verts, dim), dtype=X_c.dtype)
        for rows, col, vf in zip(disp_rows, disp_cols, vel_fns):
            # `t0c`, not `t0c + dt`: the velocity is EXPLICIT, read at the start of the step. That is the
            # documented scheme and what `test_prescribed_motion_converges_first_order_to_the_analytic_domain`
            # pins -- it asserts the march reproduces forward Euler exactly.
            disp = disp.at[rows, col].set(jnp.asarray(vf(X_c, u_c, _law_args, t0c), dtype=X_c.dtype) * dt)
        X_n = X_c + _harmonic_extension_jax(X_c, topo["cells"], dim, disp, named_j)

        # A tangled step cannot `raise` from inside a trace, so it is carried out and raised after the
        # march -- the failure stays loud, the trace stays valid.
        tangled = jnp.any(jnp.sign(_signed_simplex_measures_jax(X_n, topo["cells"], dim)) != topo["sgn"])

        # 2) carry the state onto the moved mesh -- a CONSERVATIVE L2 projection, which transports the
        #    field under the motion; this IS the ALE convective term, treated semi-Lagrangian. The
        #    pointwise re-interpolation this replaces lost 27.6 % of a marginally-resolved peak over 2
        #    steps and 33.0 % over 16, i.e. it got worse as `dt` shrank. See `_l2_transfer_jax`.
        #    Under ALE (`_mv_fid`) the values ride instead: the identity, exact for P1 and for P{k} on
        #    straight simplices, whose DOFs sit where the moved vertices put them.
        if _mv_fid is None:
            u_t, q_esc = _l2_transfer_jax(
                X_c,
                X_n,
                shared_cells,
                dim,
                u_c,
                off,
                orders=layout["orders"],
                vecs=layout["vecs"],
                cells_f=layout["cells_f"],
            )
            # An escaping quadrature point of an INTERIOR cell means the projection integrated against a
            # clamped extension rather than the field: the same fault the vertex route reports, at the same
            # place. A cell touching the boundary genuinely leaves the old mesh when that boundary moves
            # outward, so it is not a fault there.
            esc_cell = jnp.any(q_esc, axis=1) & interior_cell_j
        else:
            u_t, esc_cell = u_c, jnp.zeros_like(interior_cell_j)

        # 3) step on the moved mesh. The operator and the mass are re-formed from the moved vertices HERE,
        #    inside the step, through `args` -- `_apply_coord_params` scatters them into the P1 geometry
        #    before the element Jacobian, so J, detJ, JxW, physical gradients and the facet normals follow.
        step_args = _coord_args(X_n)
        if topo.get("bundle") is not None:
            # Same channel as the moved vertices above: a value this evaluation is handed.
            step_args[_TOPOLOGY_ARG] = topo["bundle"]
        if _mv_fid is not None:
            # MERGE, never replace: the load-path channel carries more than the mesh velocity (a
            # `freeze_path` field, a `jno.derived(every="step")` rule), and an assignment here would drop
            # every other key on a march that happened to carry both.
            step_args["__loadpath__"] = {
                **(step_args.get("__loadpath__") or {}),
                _mv_fid: ((X_n - X_c) / dt).astype(u_c.dtype),
            }
        u_n = block.step(
            u_t,
            t0c.astype(u_c.dtype),
            dt,
            args=step_args,
            theta=theta,
            linear_solve=_lin,
            nonlinear_solve=nonlin_s,
        )
        bad = (bad[0] | tangled, bad[1] | jnp.any(esc_cell))
        return (u_n, X_n, bad, topo), (u_n, X_n)

    def _raise_if_bad(tangled, escaped):
        if bool(tangled):
            hint = (
                "take a smaller `every`, so the condition is checked before the elements invert"
                if _cond is not None
                else "let the mesh be rebuilt when it degrades: "
                "`fem.solve(adapt=jno.solve.remesh(criterion=lambda d: jno.le(d.cell_aspect(), 3.0)))`"
            )
            raise ValueError(
                "jno.fem: the mesh motion inverts or collapses an element (the mesh would tangle). Take a "
                "smaller time step, drive the motion through a region whose harmonic extension can "
                f"accommodate it, or {hint}."
            )
        if bool(escaped):
            raise ValueError(
                "jno.fem: a step moved an interior vertex further than its own element, so the state transfer "
                "could not locate it and would have silently clamped it to the nearest simplex. Take a smaller "
                "time step, or refine the mesh where the motion is fastest."
            )

    # ---- runtime connectivity ---------------------------------------------------------------------
    # Available only when the operator was assembled with `dynamic_topology` (it publishes its bundle
    # builder on the domain). Without it this is None everywhere and the driver behaves exactly as it did:
    # every reconnection rebuilds.
    from .fem_facets import build_facet_connectivity  # noqa: PLC0415
    from .fem_native import TOPOLOGY_ARG as _TOPOLOGY_ARG  # noqa: PLC0415 -- avoids an import cycle

    _topo_build = getattr(d, "_fem_native_topology_bundle", None)

    def _make_topo(cells_host, X_ref):
        """The carry's topology for ``cells_host``: what the mesh kernels index with, plus the operator's
        bundle. ``sgn`` is re-read on the NEW cells because a flip can reverse a cell's orientation, and
        the tangle test compares against it."""
        cj = jnp.asarray(cells_host)
        out = {"cells": cj, "sgn": jnp.sign(_signed_simplex_measures_jax(X_ref, cj, dim)), "bundle": None}
        if _topo_build is not None:
            cn = build_facet_connectivity(np.asarray(cells_host), key)
            out["bundle"] = _topo_build(
                cells_host,
                [cells_host] * len(layout["cells_f"]),
                cn.parent_cell,
                cn.face_nodes,
                cn.local_face,
            )
        return out

    # meshes index -> the connectivity in force from that frame on (see the swap below). One entry
    # unless a same-shape reconnection happens, which is exactly the old "one shared cell array" case.

    _cells_at = {0: shared_cells}

    def _cells_for(k):
        return _cells_at[max(i for i in _cells_at if i <= k)]

    carry = (state, X0, (jnp.array(False), jnp.array(False)), _make_topo(shared_cells, X0))
    _cp, T_frames, _nlocal = None, [], 0
    if _cond is None:
        if checkpoint is not None:
            raise NotImplementedError(
                "fem.solve(checkpoint=): this march has no adapt= condition, so it runs as ONE compiled "
                "scan over the whole time grid. There is no host-side boundary at which a partial "
                "trajectory could be written, and a crash inside the scan would lose it anyway. "
                "Checkpointing is wired for the adaptive march -- adapt=jno.solve.remesh(...) -- which "
                "steps in host-visible chunks."
            )
        carry, (u_hist, X_hist) = jax.lax.scan(_march_step, carry, jnp.asarray(ts[:-1]))
        _raise_if_bad(*carry[2])
        u_frames = [u_hist[i] for i in range(n_steps)]
        X_frames = [X_hist[i] for i in range(n_steps)]
        history = [{"t": float(ts[i + 1]), "n_dofs": int(off[-1]), "remeshed": False} for i in range(n_steps)]
    else:
        # Chunks of `every` steps -- one compiled scan per mesh (two shapes at most: `every` and the
        # remainder), since an eager scan on a fresh closure recompiles every call (0.6 s a chunk, measured)
        # -- then a HOST check of the condition on the moved mesh. Where it breaks: remesh at the fixed
        # budget, and march the rest of the grid on the new mesh (a new segment: the problem is rebuilt
        # there and the state carried across). Frames and history of both segments are joined.
        _scan = jax.jit(lambda c, tt: jax.lax.scan(_march_step, c, tt))
        u_frames, X_frames, history, i = [], [], [], 0
        # One store for the whole march: a rebuild re-enters this function, so the writer is created at
        # the top and handed down the resume chain rather than made afresh per segment.
        _cp = _resume.get("_writer") if isinstance(_resume, dict) else None
        if checkpoint is not None and _cp is None:
            from .march_checkpoint import MarchCheckpoint

            _cp = MarchCheckpoint(
                checkpoint,
                meta={
                    "dt": float(dt),
                    "t0": float(ts[0]),
                    "t1": float(ts[-1]),
                    "n_steps": int(n_steps),
                    "dim": int(dim),
                },
                reopen=_cp_resumed,
            )
            if not _cp_resumed:  # on a resume the stored tail IS frame 0; writing it again duplicates it
                _cp.append(float(ts[0]), state, X0, _cells_for(0), layout)
        while i < n_steps:
            m = min(_every, n_steps - i)
            carry, (uh, Xh) = _scan(carry, jnp.asarray(ts[i : i + m]))
            _raise_if_bad(*carry[2])
            u_frames += [uh[j] for j in range(m)]
            X_frames += [Xh[j] for j in range(m)]
            history += [{"t": float(ts[i + j + 1]), "n_dofs": int(off[-1]), "remeshed": False} for j in range(m)]
            T_frames += [float(ts[i + j + 1]) for j in range(m)]
            _nlocal += m
            i += m
            if _cp is not None and len(X_frames) >= int(checkpoint.every):
                _cp_take(_cp, T_frames, u_frames, X_frames, _cells_for, layout, _nlocal)
            if i >= n_steps:
                break
            X_now = np.asarray(carry[1])
            move_mesh(d, X_now - np.asarray(d.mesh.points)[:, :dim], copy=False, check=False)
            if _cond.alpha is not None:
                # RECONNECT: re-decide which nodes form elements, keeping every node where the motion
                # left it (so a P1 state carries by identity). Bodies whose gap has closed below about
                # 2*alpha*h are bridged here -- this is where a topology change happens.
                from .reconnect import alpha_reconnect

                # `previous=` is what stops the filter FLICKERING: a cell already in use is held until it
                # exceeds a wider threshold, so the free surface does not lose and regain wedges from one
                # step to the next (measured: the perimeter swung +22 % and back -18 % without it).
                _halpha = _resample_h(_budget[3], X_now, X_now)
                new_pts, new_cells, new_bf = alpha_reconnect(X_now, _halpha, float(_cond.alpha), previous=shared_cells)
                if np.asarray(_budget[3]).ndim and new_pts.shape[0] != X_now.shape[0]:
                    _budget = (_budget[0], _budget[1], _budget[2], _resample_h(_budget[3], X_now, new_pts))
                _nodes_changed = new_pts.shape != X_now.shape or not np.array_equal(new_pts, X_now)
                _same = (
                    not _nodes_changed
                    and new_cells.shape == shared_cells.shape
                    and np.array_equal(
                        np.sort(np.sort(new_cells, axis=1), axis=0), np.sort(np.sort(shared_cells, axis=1), axis=0)
                    )
                )
                if _same:
                    continue  # the same elements on the same nodes: nothing to rebuild
                if not _nodes_changed and _topo_build is not None and new_cells.shape == shared_cells.shape:
                    # Same NODES, different elements -- a Delaunay edge flip. The compiled program depends
                    # on shapes, not on these values, so hand the new connectivity to the carry and keep
                    # marching: no rebuild, no trace, no XLA compilation (~0.13 s against ~31 s). Gated on
                    # the node set holding, because `manage=True` also inserts and drops nodes, and that
                    # genuinely is a different problem.
                    try:
                        _new_topo = _make_topo(new_cells.astype(np.int64), X_now)
                        _pl = (_new_topo.get("bundle") or {}).get("plans") or []
                        if any(_p is None for _p in _pl):
                            # A Jacobian's nonzero COUNT moved. `num_segments` is static in the compiled
                            # scatter, so that really is a different program: rebuild rather than fall back
                            # to the uncompressed path, which would cost more than the rebuild saves.
                            _new_topo = None
                    except ValueError:
                        _new_topo = None  # the bundle refused (boundary moved): fall through and rebuild
                    if _new_topo is not None:
                        shared_cells = new_cells.astype(np.int64)
                        # Frames ALREADY emitted keep the connectivity they were computed on; the new one
                        # applies from the next frame, or the trajectory would be labelled with a
                        # triangulation its earlier frames were never solved on.
                        _cells_at[_nlocal + 1] = shared_cells
                        carry = (carry[0], carry[1], carry[2], _new_topo)
                        history[-1]["remeshed"] = True
                        history[-1]["rebuilt"] = False
                        continue
                history[-1]["remeshed"] = True
                _domain_from_arrays(d, new_pts, new_cells, new_bf, copy=False)
                # Nodes kept: the P1 state already IS the state on the new mesh. Nodes inserted or dropped
                # (PFEM node management, which is what keeps the elements usable): it has to be carried the
                # way a remesh carries it -- and that transfer is now the conservative L2 projection, which
                # matters far more here than it did when only a rare mmg remesh triggered it.
                _carry = "interpolate" if _nodes_changed else "identity"
            elif getattr(_cond, "relocate", False):
                # r-ADAPTIVITY, and the reason it belongs on a moving mesh: vertex positions ride the
                # CARRY, so a relocation is a new `X` handed to the SAME compiled program. No new nodes,
                # no new connectivity, no rebuild, no XLA compilation -- against 8-15 s for the
                # h-adaptive alternative. The state is carried by the conservative L2 projection, and
                # boundary vertices may only slide along the chord between their neighbours, which leaves
                # the enclosed area EXACTLY unchanged (polygon area is linear in each vertex).
                # A SLIVER IS A CONNECTIVITY DEFECT -- the wrong three nodes forming a triangle -- and
                # moving nodes cannot repair it; only retriangulation can. Measured: the Monge-Ampere
                # operator inverts every cell's edge matrix, so one cell at 3e-4 of the mean area makes
                # the displacement non-finite and relocation dies. So when the spec chains a
                # `.remesh(alpha=...)`, RECONNECT FIRST at a FIXED node set (`manage=False`): the
                # topology swap serves a new connectivity on the same nodes without a rebuild, which is
                # what makes "reconnect every step, relocate periodically" cost nothing.
                _relocate_rebuild = False
                _rs = getattr(_cond, "remesh_spec", None)
                if _rs is not None and getattr(_rs, "alpha", None) is not None and _topo_build is not None:
                    from .reconnect import alpha_reconnect

                    # `manage=False` keeps the node set, which is what makes the swap free -- but the
                    # alpha filter then REFUSES a node it would have to drop ("free particles, further
                    # than about 1.2 h from the rest"). That is the filter being strict, not the mesh
                    # being broken: a wider alpha keeps the same nodes and still triangulates them. So
                    # widen until it accepts, and if it never does, march on the old connectivity rather
                    # than fail -- the physics is untouched, only this round's maintenance is skipped.
                    _rp = _rc = None
                    for _af in (1.0, 1.4, 2.0, 3.0):
                        try:
                            _rp, _rc, _rb = alpha_reconnect(
                                X_now,
                                _budget[3],
                                float(_rs.alpha) * _af,
                                previous=shared_cells,
                                # manage=True lets the fallback INSERT nodes when relocation cannot hold
                                # the quality -- measured: redistributing 74 nodes saturates at min
                                # quality 0.135 however often it runs, while h-adaptivity reaches 0.332
                                # by adding 4. Insertion changes shapes and costs a rebuild, so it is
                                # the expensive half and belongs behind the cheap one.
                                manage=bool(int(os.environ.get("JNO_RELOCATE_MANAGE", "0"))),
                            )
                            break
                        except ValueError:
                            _rp = _rc = None
                    _key = lambda c: np.sort(np.sort(np.asarray(c), axis=1), axis=0)  # noqa: E731
                    if _rc is not None and _rp.shape != X_now.shape:
                        # Node management inserted or dropped: shapes moved, so this really is a
                        # different compiled program. Hand it to the SHARED rebuild path below -- the
                        # same one the alpha branch uses -- by setting the carry mode and NOT
                        # continuing. This is the expensive half, and it now only runs when relocation
                        # could not hold the mesh on its own.
                        history[-1]["remeshed"] = True
                        history[-1]["relocate_gave_up"] = True
                        _domain_from_arrays(d, _rp, np.asarray(_rc).astype(np.int64), _rb, copy=False)
                        _carry = "interpolate"
                        _relocate_rebuild = True
                    elif _rc is not None and not np.array_equal(_key(_rc), _key(shared_cells)):
                        try:
                            _tp = _make_topo(np.asarray(_rc).astype(np.int64), X_now)
                            if not any(_q is None for _q in ((_tp.get("bundle") or {}).get("plans") or [])):
                                shared_cells = np.asarray(_rc).astype(np.int64)
                                _cells_at[_nlocal + 1] = shared_cells
                                carry = (carry[0], carry[1], carry[2], _tp)
                                history[-1]["reconnected"] = True
                        except ValueError:
                            pass  # the bundle refused: keep the old connectivity and relocate anyway
                import time as _t

                _T0 = _t.perf_counter()
                # Relocation only runs if the fallback did NOT change the node set. When it did,
                # shapes moved and this is a different compiled program, so fall through to the
                # shared rebuild path below -- the expensive half, now reached only when moving
                # nodes could no longer hold the mesh.
                if not _relocate_rebuild:
                    _u_now = np.asarray(carry[0])
                    _T_pull = _t.perf_counter() - _T0
                    _T0 = _t.perf_counter()
                    _ops = _p1_operators(X_now, shared_cells, dim)
                    _sg, _meas, _wsum = (jnp.asarray(_o) for _o in _ops[:3])
                    _mon = _arclength_monitor_jax(
                        jnp.asarray(_u_now[:n_verts]),
                        _sg,
                        _meas,
                        _wsum,
                        jnp.asarray(shared_cells),
                        int(shared_cells.shape[1]),
                        dim,
                    )
                    _nrx = int(getattr(_cond, "ma_relax", 60) or 60)
                    _mdt = float(getattr(_cond, "ma_dt", 0.1) or 0.1)
                    _ma = _ma_round_jitted(shared_cells, n_verts, dim, _nrx, _mdt)
                    _T_ops = _t.perf_counter() - _T0
                    _T0 = _t.perf_counter()
                    _disp = np.asarray(_ma(_mon, _sg, _meas, _wsum, jnp.asarray(_ops[3]), jnp.asarray(shared_cells)))
                    _T_ma = _t.perf_counter() - _T0
                    _T0 = _t.perf_counter()
                    _disp = _constrain_boundary_slide(_disp, X_now, shared_cells, dim)
                    _T_slide = _t.perf_counter() - _T0
                    _Xr = X_now + _disp
                    # Relocation keeps the CELLS, so it must also keep their orientation: an inverted
                    # cell here is a tangle, not a flip. It has to be caught against the sign the carry
                    # already holds, because `_make_topo` re-reads `sgn` from whatever mesh it is given
                    # -- right after a reconnection, where a flip legitimately reverses a cell, and
                    # wrong after a relocation, where it would record the inversion as the new
                    # reference and silently disarm the march's tangle test for good. Measured cost of
                    # not doing this: a 600 W run lost 55 % of its domain area over ~1 ms and ~4000
                    # frames with nothing raised, temperatures still in a plausible band throughout.
                    _sgn_ref = np.asarray(carry[3]["sgn"]) if isinstance(carry[3], dict) else None
                    if _sgn_ref is not None and _sgn_ref.shape[0] == shared_cells.shape[0]:
                        _sgn_new = np.sign(
                            np.asarray(_signed_simplex_measures_jax(jnp.asarray(_Xr), jnp.asarray(shared_cells), dim))
                        )
                        if not np.array_equal(_sgn_new, _sgn_ref):
                            _n_inv = int((_sgn_new != _sgn_ref).sum())
                            if bool(int(os.environ.get("JNO_RELOCATE_STRICT", "0"))):
                                raise FloatingPointError(
                                    f"jno.solve.relocate: the displacement inverts {_n_inv}/{len(shared_cells)} "
                                    "cells. Relocation keeps the connectivity, so an orientation change is a "
                                    "tangled mesh, not a flip."
                                )
                            _lg = getattr(getattr(fem, "domain", None), "log", None)
                            if _lg is not None:
                                _lg.warning(f"jno.solve.relocate: skipped one round -- it would invert {_n_inv} cell(s).")
                            history[-1]["relocate_skipped"] = True
                            history[-1]["relocate_would_invert"] = _n_inv
                            continue
                    if not np.isfinite(_Xr).all() and not bool(int(os.environ.get("JNO_RELOCATE_STRICT", "0"))):
                        # One degenerate cell is enough to make the Monge-Ampere operator singular. Skipping
                        # this round leaves the mesh exactly as the march produced it -- valid, just not
                        # re-equidistributed -- which is a far better failure than losing the run. Set
                        # JNO_RELOCATE_STRICT=1 to raise instead (the message reports the offending cell).
                        _lg = getattr(getattr(fem, "domain", None), "log", None)
                        if _lg is not None:
                            _lg.warning("jno.solve.relocate: skipped one round -- Monge-Ampere operator not finite.")
                        history[-1]["relocate_skipped"] = True
                        continue
                    if not np.isfinite(_Xr).all():
                        _ar = _tri_area(X_now, shared_cells)
                        _a, _b, _c = X_now[shared_cells[:, 0]], X_now[shared_cells[:, 1]], X_now[shared_cells[:, 2]]
                        _ca = 0.5 * np.abs(
                            (_b[:, 0] - _a[:, 0]) * (_c[:, 1] - _a[:, 1]) - (_b[:, 1] - _a[:, 1]) * (_c[:, 0] - _a[:, 0])
                        )
                        raise FloatingPointError(
                            "jno.solve.relocate: the Monge-Ampere displacement is not finite. "
                            f"mesh: {len(X_now)} nodes, {len(shared_cells)} cells, total area {_ar:.3e}, "
                            f"smallest cell {_ca.min():.3e} ({_ca.min() / max(_ca.mean(), 1e-300):.2e} of mean); "
                            f"monitor finite={bool(np.isfinite(np.asarray(_mon)).all())} "
                            f"range [{float(np.asarray(_mon).min()):.3e}, {float(np.asarray(_mon).max()):.3e}]; "
                            f"field finite={bool(np.isfinite(_u_now[:n_verts]).all())}. "
                            "A near-degenerate cell makes the barycentric-gradient inverse blow up, which is "
                            "what `_p1_operators` builds the Monge-Ampere operator from."
                        )
                    _T0 = _t.perf_counter()
                    _u_r = _l2_project_across_meshes(
                        X_now, shared_cells, _u_now, layout, _Xr, shared_cells, layout, dim, total_dst=int(off[-1])
                    )
                    _T_l2 = _t.perf_counter() - _T0
                    if os.environ.get("JNO_RELOCATE_TIMING", ""):
                        print(
                            f"[relocate] pull={_T_pull * 1e3:7.1f}ms ops={_T_ops * 1e3:7.1f}ms "
                            f"ma={_T_ma * 1e3:7.1f}ms slide={_T_slide * 1e3:7.1f}ms l2={_T_l2 * 1e3:8.1f}ms",
                            flush=True,
                        )
                    move_mesh(d, _Xr - np.asarray(d.mesh.points)[:, :dim], copy=False, check=False)
                    X_now = _Xr
                    carry = (jnp.asarray(_u_r), jnp.asarray(_Xr), carry[2], _make_topo(shared_cells, _Xr))
                    history[-1]["remeshed"] = True
                    history[-1]["relocated"] = True
                    history[-1]["rebuilt"] = False
                    # ESCALATE r -> h, but only when the RELOCATED mesh still cannot represent the
                    # solution. Relocation gets first refusal because it is ~0.4 ms against the 8-15 s a
                    # node-set change costs; escalating measures whether that was enough rather than
                    # assuming it. The signal is the P1 interpolation error, NOT a shape-quality floor --
                    # on an anisotropically adapted mesh the latter is anti-correlated with the mesh being
                    # good, so it would refine a mesh that is already right (see the indicator's
                    # docstring for the three-resolution measurement).
                    _esc = getattr(_cond, "escalate", None)
                    if _esc is not None and dim == 2 and shared_cells.shape[1] == 3:
                        _ind = _interp_error_indicator(_Xr, shared_cells, np.asarray(_u_r), dim)
                        _p90 = float(np.percentile(_ind, 90.0))
                        history[-1]["interp_error_p90"] = _p90
                        _tgt = float(_budget[2]) * float(getattr(_cond, "escalate_growth", 1.2) or 1.2)
                        if _cond.max_dofs is not None:
                            _tgt = min(_tgt, float(_cond.max_dofs))
                        if _p90 > float(_esc) and _tgt > float(_budget[2]) + 0.5:
                            # Grow the vertex budget and hand the mesh to the ANISOTROPIC mmg path, so the
                            # nodes that get added are stretched along the feature. The budget growth is
                            # self-limiting: more vertices lower the indicator, so the gate stops tripping.
                            try:
                                _uv_esc = np.asarray(_u_r)[:n_verts].astype(float)
                                _remesh_holding_dofs(
                                    d,
                                    lambda nv, _u=_uv_esc: hessian_metric(
                                        d, _u, target_complexity=nv, hmin=float(_budget[0]), hmax=float(_budget[1])
                                    ),
                                    count=_dof_counter(cur),
                                    n_dofs=int(cur.dofs),
                                    budget=_tgt,
                                    hold=True,
                                )
                            except (RuntimeError, ValueError) as _exc:
                                # mmg can refuse a metric it cannot mesh. Escalation optimises the
                                # DISCRETISATION, never the physics, so declining it leaves a mesh that is
                                # merely under-resolved rather than losing the whole march -- the same
                                # trade the relocation round itself makes. Visible in the history, and
                                # JNO_RELOCATE_STRICT=1 raises instead.
                                if bool(int(os.environ.get("JNO_RELOCATE_STRICT", "0"))):
                                    raise
                                _lg = getattr(getattr(fem, "domain", None), "log", None)
                                if _lg is not None:
                                    _lg.warning(
                                        f"jno.solve.relocate(escalate=): mmg refused the escalation "
                                        f"({type(_exc).__name__}); continuing on the relocated mesh."
                                    )
                                history[-1]["escalate_failed"] = True
                            else:
                                _budget = (_budget[0], _budget[1], _tgt, _budget[3])
                                history[-1]["escalated"] = True
                                history[-1]["rebuilt"] = True
                                _carry = "interpolate"
                                _relocate_rebuild = True
                    if not _relocate_rebuild:
                        continue
            else:
                margin = np.asarray(_mesh_margin_now(cur, _cond.criterion)).reshape(-1)
                if not (margin > 0.0).any():
                    continue
                history[-1]["remeshed"] = True
                if getattr(_cond, "anisotropic", False):
                    # ANISOTROPIC: a Hessian metric sets the direction as well as the size, so a
                    # directional feature -- a thermal boundary layer, a recoil crater -- is resolved by
                    # elements stretched ALONG it rather than by shrinking them in every direction.
                    # Measured on the melt ball, the stretched cells a purely r-adaptive march produces
                    # already align with the isotherms (|long axis . grad T| = 0.125), which says the
                    # feature IS directional; what r-adaptivity cannot do is BOUND the aspect ratio, and
                    # a metric does exactly that through hmin/hmax.
                    _uv = np.asarray(carry[0])[:n_verts].astype(float)
                    _field_for = lambda nv, _u=_uv: hessian_metric(  # noqa: E731
                        d, _u, target_complexity=nv, hmin=float(_budget[0]), hmax=float(_budget[1])
                    )
                else:
                    marked = np.flatnonzero(margin > 0.0).astype(np.int64)
                    size = size_field_from_marks(d, marked, refine_factor=_cond.refine_factor)
                    _field_for = lambda nv, _s=size: _hold_vertex_budget(  # noqa: E731
                        d, _s, target=nv, hmin=_budget[0], hmax=_budget[1]
                    )
                _remesh_holding_dofs(
                    d, _field_for, count=_dof_counter(cur), n_dofs=int(cur.dofs), budget=float(_budget[2]), hold=True
                )
                _carry = "interpolate"
            for _name, _pred in list(getattr(d, "_tag_predicates", {}).items()):
                d.tag(_name, _pred)
            d.__dict__.pop("_gauge_pin_coords", None)  # same reason as every other rebuild in this file
            # Re-sample every region the laws read, as the end of a march does: the next segment aligns
            # each region's sample points with the NEW mesh vertices, and the pools still hold the old ones.
            for _tag in {
                tg for sp in specs for tg in _tags_read(sp["term"]) if not tg.startswith(("__time", "n_", "cell_"))
            }:
                _drop_region_pools(d, _tag)  # replace, do not alias: see the docstring there
                try:
                    d.variable(_tag, normals=True, split=True)
                except Exception:  # noqa: BLE001 -- an interior region has no normals; its coordinates suffice
                    d.variable(_tag, split=True)
            # The resume is a RECURSIVE call, so every level of the chain holds its own stack frame --
            # and with it that segment's compiled `_scan` executable and assembled operators. Measured on
            # a laser-melt march: RSS flat to 2 MB across 752 rebuild-free steps, then +0.5-2 GB per
            # rebuild (the growth scales with the accumulated trajectory, so deeper chains cost more),
            # and a 29-rebuild run was OOM-killed at 54.9 GB with all of its output lost.
            #
            # Nothing below this point reads them: the trajectory is rebuilt from `u_frames`/`X_frames`/
            # `ts`, which are plain lists of arrays, and `_cells_for` closes only over `_cells_at`. So
            # freeze the resume's (already concrete) inputs, then drop this segment's heavy objects and
            # collect before descending.
            _resume_arg = {
                "start": _start + i,
                "old": (X_now, shared_cells, np.asarray(carry[0]), layout),
                "budget": _budget,
                "carry": _carry,
            }
            if _cp is not None:
                # A rebuild is the natural checkpoint: it is where the layout changes, and where a
                # restart would have to begin. Write the frames AND the resume payload, then hand the
                # writer down so the next segment appends to the same store.
                _cp_take(
                    _cp,
                    T_frames,
                    u_frames,
                    X_frames,
                    _cells_for,
                    layout,
                    _nlocal,
                    resume=_resume_arg,
                    domain=(np.asarray(d.mesh.points)[:, :dim], np.asarray(d.mesh.cells_dict[key])),
                )
                _resume_arg["_writer"] = _cp
            _march_mem_probe("before-release", d)
            # `vel_fns` is the expensive one: each geometry-velocity closure captures that segment's
            # SAMPLED REGION POOLS, shaped (1, n_steps+1, n_points, dim) -- 3.6 MB apiece here, and
            # proportional to the whole time grid, so they grow with steps AND with rebuilds. Measured
            # by dumping the largest live buffers: (1,1401,163,2) x4 -> x6 -> x8 across three rebuilds.
            # That product is the `steps x rebuilds` scaling behind the 54.9 GB OOM.
            _scan = _march_step = cur = specs = carry = _topo_build = vel_fns = None
            # Dropping the Python references is NOT enough: measured, the per-rebuild growth stayed at
            # ~0.35 GB (vs 0.36 unpatched). The executables are retained by JAX's own jaxpr/lowering/
            # compiled caches, which a local rebinding cannot reach -- so clear them. This segment's
            # program is dead either way; the child recompiles regardless, so nothing is re-paid.
            jax.clear_caches()
            gc.collect()
            _march_mem_probe("after-release", d)
            rest = run_mesh_motion(
                fem,
                adapt=adapt,
                solve_fn=solve_fn,
                nonlinear=nonlinear,
                linear=linear,
                precond=precond,
                checkpoint=checkpoint,
                _resume=_resume_arg,
                **kwargs,
            )
            fem.adapt_history = history + list(fem.adapt_history)
            if _cp is not None:
                # Every segment wrote into the SAME store, so the child's trajectory already spans the
                # whole march; concatenating this segment on top would double it (and it was released).
                return rest
            return AdaptiveTrajectory(
                np.concatenate([np.asarray(ts[: i + 1], dtype=float), np.asarray(rest.times[1:], dtype=float)]),
                [state] + u_frames + list(rest.states[1:]),
                [(X0, _cells_for(0))] + [(x, _cells_for(k + 1)) for k, x in enumerate(X_frames)] + list(rest.meshes[1:]),
                layouts=[layout] * (i + 1) + list(rest.layouts[1:]),
            )
    _X_f = carry[1]

    times = [float(t) for t in ts]
    states = [state] + u_frames
    meshes = [(X0, _cells_for(0))] + [(x, _cells_for(k + 1)) for k, x in enumerate(X_frames)]

    # Leave the domain on the final moved mesh, as the eager driver did -- callers inspect `fem.points`
    # after a solve. Host state, so it can only take a concrete value: inside `jax.grad` the final
    # positions are a tracer and the domain simply stays where it was, which is right (a differentiated
    # solve should not mutate the caller's mesh as a side effect).
    try:
        _final_pts = np.asarray(_X_f)
    except Exception:  # noqa: BLE001 -- a tracer: differentiating through the march, nothing to write back
        _final_pts = None
    if _final_pts is not None:
        # Relative to where the domain IS: under adapt= it was written back after every chunk.
        move_mesh(d, _final_pts - np.asarray(d.mesh.points)[:, :dim], copy=False, check=False)
        # Re-tag and re-sample so the domain is left SELF-CONSISTENT: `move_mesh` moves
        # `domain.mesh.points` without touching the cached tag pools / contexts, and a second `solve()`
        # on the same domain resolves its sample<->vertex alignment against both. Stale pools made that
        # second solve fail the alignment check by exactly the distance the mesh had moved. The eager
        # driver paid this every step to keep the velocity current; the march no longer needs it (the
        # velocity reads the positions it is handed), so it is paid ONCE, at the end.
        _preds = getattr(d, "_tag_predicates", None) or {}
        for _name, _pred in _preds.items() if hasattr(_preds, "items") else []:
            d.tag(_name, _pred)
        for _tag in {sp["coord"].tag for sp in specs}:
            _drop_region_pools(d, _tag)
            try:
                d.variable(_tag, normals=True, split=True)  # keep the normals a Stefan-type law reads
            except Exception:  # noqa: BLE001 -- an interior region has no normals; its coordinates suffice
                d.variable(_tag, split=True)
    fem.__dict__.update(cur.__dict__)
    fem.adapt_history = history
    if _cp is not None:
        _cp_take(_cp, T_frames, u_frames, X_frames, _cells_for, layout, _nlocal, complete=True)
        _t, _st, _ms, _lay = _cp.frames()
        if getattr(checkpoint, "keep", "last") == "all":
            _st, _ms, _lay = list(_st), list(_ms), list(_lay)  # materialise: caller asked to stay in RAM
        return AdaptiveTrajectory(_t, _st, _ms, layouts=_lay)
    # One layout, repeated: the move preserves topology, so every frame has the same per-field orders,
    # value shapes and connectivity. Carrying it is what lets `AdaptiveTrajectory.resample` take its
    # basis-aware branch -- without it a P2 or vector trajectory falls to the legacy scalar-P1 path, which
    # would mis-slice the state blocks rather than fail.
    return AdaptiveTrajectory(np.asarray(times), states, meshes, layouts=[layout] * len(times))


def run_adaptive_inverse(
    domain: Any,
    build_inverse: Any,
    spec: AdaptSpec,
    *,
    n_opt: int,
    readout: Any = None,
) -> list[dict]:
    """Adaptive mesh refinement wrapped around a differentiable inverse solve.

    Alternates, on ``domain`` (refined **in place** each round)::

        optimize parameters  ->  recovered state  ->  ZZ-estimate  ->  Dörfler-mark  ->  refine

    so the final mesh is the minimal one that resolves the *recovered design* -- not merely
    the forward solution at some fixed guess.  Refinement is a non-differentiable outer
    Python loop; each inner ``crux.solve`` is a fully differentiable inverse solve on the
    (currently frozen) mesh, so gradients reach the parameters unchanged.

    Args:
        domain: The mesh to adapt.  Mutated in place (``domain.refine``) between rounds.
        build_inverse: ``build_inverse(domain) -> (crux, state_op)``.  Rebuilds the inverse problem on
            the current mesh: ``crux`` is a :func:`jno.core` whose ``.solve(n)`` optimizes the shared
            ``jno.np`` parameters, and ``state_op`` is the FEM solve op whose value at the optimized
            parameters is the recovered nodal state (this drives the ZZ estimator). The parameters must
            be **shared** ``jno.np`` objects created once by the caller and closed over here, so their
            optimized value carries (warm-starts) into the next round. Scalar / low-dimensional
            parameters only: a *field* parameter tied to mesh vertices changes shape on remesh and would
            need solution transfer (not supported here).
        spec: :class:`AdaptSpec` controlling marking (``theta``), the round budget (``max_iters``), the
            local refinement (``refine_factor``), and optional ``tol`` / ``max_dofs`` stops.
        n_opt: Optimizer steps (``crux.solve(n_opt)``) per round.
        readout: Optional ``readout(crux) -> Any`` called with the just-solved ``crux`` to snapshot the
            recovered parameter value(s) (e.g. ``crux.eval([kappa])``); stored under ``"params"`` in the
            returned history.  Optimized values live in the ``crux`` instance (they are *not* written
            back to the ``jno.np`` object), so read them here. To warm-start the next round, reseed
            inside ``build_inverse`` via ``param.initialize(...)`` from the value snapshotted here.
        The loop stops on whichever of ``spec``'s criteria fires first, including ``eps`` --
        convergence of the recovered parameter: once ``readout`` returns numeric value(s) whose
        relative change ``||Δθ|| / ||θ||`` stays below ``eps`` for two consecutive rounds, the
        design is mesh-converged and the loop ends. Setting ``eps`` requires ``readout`` to
        return the parameter value(s) (array-like), not just a label.

    Returns:
        list of dict: One record per round: ``{n_dofs, estimate, n_marked[, params]}``.
    """
    if spec.eps is not None and readout is None:
        raise ValueError("AdaptSpec.eps needs `readout` to return the parameter value(s) to measure convergence.")
    history: list[dict] = []
    prev_param = None
    n_converged = 0
    for it in range(spec.max_iters):
        crux, state_op = build_inverse(domain)
        crux.solve(n_opt)  # optimize parameters on the current (frozen) mesh

        # recovered nodal state at the optimized parameters -> drives the estimator
        u = np.asarray(crux.eval([state_op])).reshape(-1)
        n_vert = int(np.asarray(domain.mesh.points).shape[0])
        if u.shape[0] != n_vert:
            raise NotImplementedError(
                "The ZZ estimator currently assumes a scalar P1 state (one DOF per vertex); "
                f"got {u.shape[0]} values for {n_vert} vertices."
            )

        eta, est = zz_error_indicators(domain, u)
        marked = dorfler_mark(eta, spec.theta)
        rec: dict = {"n_dofs": n_vert, "estimate": est, "n_marked": int(marked.size)}
        if readout is not None:
            rec["params"] = readout(crux)
        history.append(rec)

        # eps: the recovered parameter stopped moving (plateau) for _EPS_PATIENCE rounds
        if spec.eps is not None and prev_param is not None:
            n_converged = n_converged + 1 if _rel_change(rec["params"], prev_param) < spec.eps else 0
        if readout is not None:
            prev_param = rec["params"]

        last = it == spec.max_iters - 1
        below_tol = spec.tol is not None and est < spec.tol
        over_budget = spec.max_dofs is not None and n_vert >= spec.max_dofs
        converged = spec.eps is not None and n_converged >= _EPS_PATIENCE
        if last or below_tol or over_budget or converged or marked.size == 0:
            break

        size = size_field_from_marks(domain, marked, refine_factor=spec.refine_factor)
        remesh_with_mmg(domain, size, copy=False)  # mutate the domain in place
    return history
