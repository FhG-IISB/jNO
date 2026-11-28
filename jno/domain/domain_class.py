from __future__ import annotations

import inspect
import weakref as _weakref
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Literal, Optional, Tuple, Union, cast, overload

import cloudpickle
import jax.numpy as jnp
import meshio
import numpy as np

from ..trace import (
    AttachedLiteral,
    RegionMask,
    TagMask,
    TensorTag,
    TestFunction,
    TrialFunction,
    Variable,
)
from ..utils.dtypes import default_np_float_dtype
from ..utils.logger import get_logger
from ..utils.sets import unique_values
from .boundary_region import BoundaryRegion
from .geometries import Geometries
from .mesh_utils import VOLUME_BLOCKS_BY_DIM, mesh_cell_region_membership
from .mesh_utils import base_cell_type as _base_cell_type
from .meshio_mixin import MeshIOMixin
from .simplex_pool import SimplexPool

if TYPE_CHECKING:
    from ..trace import ModelCall
    from ..trace.views import ComplexPair

    #: what ``domain.unknown(...)`` returns: a valued P1 nodal field (``ModelCall``, solvable by ``jno.fdm``
    #: too), an FEM-only trial symbol (other spaces and orders, or ``constant=True``), or a complex pair
    Unknown = Union[ModelCall, TrialFunction, ComplexPair]

#: The space-filling cell blocks of each dimension. A mesh is expected to carry exactly one.
#: Re-exported from :mod:`jno.domain.mesh_utils`, which is where the canonical list lives now that
#: the region-membership helper needs it too. One definition, so the two cannot drift.
_VOLUME_BLOCKS_BY_DIM = VOLUME_BLOCKS_BY_DIM


def _mesh_request_origin() -> str:
    """Name whoever just asked a mesh-free domain for its mesh, for the one-line build notice.

    A deferred build is invisible otherwise -- the caller writes ``jno.fem(...)`` and a mesher runs
    somewhere below it -- so the notice has to say which call crossed the line. Walks out of this
    package to the first frame that is not domain plumbing.
    """
    import inspect
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    try:
        frame = inspect.currentframe()
        while frame is not None:
            path = frame.f_code.co_filename
            if os.path.dirname(os.path.abspath(path)) != here:
                module = os.path.splitext(os.path.basename(path))[0].lstrip("_")
                return f"{module}.{frame.f_code.co_name}"
            frame = frame.f_back
    except Exception:  # noqa: BLE001 - a diagnostic must never be the thing that fails
        pass
    return "something"


def _refuse_empty_mesh(mesh, dim: int) -> None:
    """Refuse a mesh with no nodes — the mesher failed and returned nothing.

    gmsh can fail (``HXT 3D mesh failed``, ``a segment and a facet intersect``) and still hand back
    a well-formed but EMPTY mesh: zero points, and cell blocks present with zero rows. Nothing
    downstream notices, so ``.domain()`` returns an object that behaves like a domain until some
    much later reduction over an empty set fails somewhere unrelated. The gmsh error has scrolled
    past by then, and the traceback points nowhere near the geometry that caused it.

    One known trigger, measured: a thin CURVED solid inside a host whose cells are larger than the
    inclusion's DIAMETER. Refining the inclusion does not help; refining the host does. For a 0.75 mm
    tube in a box, host size 1.6 gives zero tetrahedra while 0.8 gives ~9.7k
    (``tests/test_shape_line.py::test_a_coarse_host_cannot_mesh_around_a_thin_inclusion``).
    """
    n = 0 if getattr(mesh, "points", None) is None else len(mesh.points)
    if n:
        return
    blocks = sorted((getattr(mesh, "cells_dict", None) or {}))
    raise RuntimeError(
        f"the mesher returned an EMPTY {dim}-D mesh: no nodes, and cell blocks {blocks or 'none'} "
        "with no rows. This means meshing failed -- look for a gmsh error above (commonly "
        "'HXT 3D mesh failed' or 'a segment and a facet intersect'). The usual cause is a thin or "
        "curved feature inside a region whose target size is too coarse to wrap around it: refine "
        "the SURROUNDING region (refining the small feature does not help), or give the small "
        "feature more clearance."
    )


def _refuse_mixed_cells(mesh, dim: int) -> None:
    """Refuse a mesh carrying more than one kind of volume cell.

    jNO assembles on a single element family: one cell array, one element table, one quadrature
    rule. A mesh mixing them is not merely unsupported -- it is *silently* unsupported, because the
    assembler takes the first block it recognises and ignores the rest. Measured on real files from
    gmsh's benchmark suite: a quarter-cylinder of 3381 tets and 1430 hexes assembles on 70 % of its
    own domain, and a plate of 61763 tets, 2744 hexes and 924 pyramids on 94 %, with no error.

    This lives in ``_apply_mesh`` rather than in the assembler's ``mesh_cell_type`` because every
    mesh that becomes a domain passes through here -- loading a file, the native constructors,
    remeshing, adaptation -- and one of ``mesh_cell_type``'s callers wraps it in a bare ``except``
    that would swallow the refusal.
    """
    cd = {}
    for name, arr in (getattr(mesh, "cells_dict", None) or {}).items():
        cd.setdefault(_base_cell_type(name), 0)
        cd[_base_cell_type(name)] += len(arr)
    present = [(n, cd[n]) for n in _VOLUME_BLOCKS_BY_DIM.get(int(dim), ()) if n in cd]
    if len(present) < 2:
        return
    total = sum(c for _n, c in present)
    kept, dropped = present[0], present[1:]
    raise NotImplementedError(
        f"this {dim}-D mesh mixes cell types: {', '.join(f'{c} {n}' for n, c in present)}. jNO "
        f"assembles on one element family, so it would use the {kept[1]} {kept[0]} cells and "
        f"silently ignore {sum(c for _n, c in dropped)} of {total} "
        f"({100 * sum(c for _n, c in dropped) / total:.0f} % of the domain). Re-mesh with a single "
        "cell type -- for gmsh, that usually means turning recombination off, or on everywhere."
    )


#: The facet block a volume cell's boundary is written into, matching what the native constructors
#: emit (``geometries.py`` / ``emit.py``): a triangle's facet is a 2-node line, a hexahedron's a
#: 4-node quad.
def _mesh_readout(method):
    """Mark a domain method whose node reads the CURRENT mesh (cell sizes, angles, aspect ratios).

    Such a node captures the mesh it was made on. A `domain.rebuild` replaces the mesh, so every node
    made by a marked method is made again on the new mesh and swapped in place: a rebuild condition, or
    a constraint written as `jno.le(d.cell_aspect(), 6)`, keeps reading the mesh the solve uses."""
    import functools

    @functools.wraps(method)
    def made(self, *args, **kwargs):
        node = method(self, *args, **kwargs)
        self.__dict__.setdefault("_mesh_readouts", []).append((_weakref.ref(node), method, args, kwargs))
        return node

    return made


def _remake_mesh_readouts(d):
    """After a remesh: every live node of a :func:`_mesh_readout` method, made again on the new mesh
    and updated in place (its identity, and so every expression holding it, is kept)."""
    live = []
    for ref, method, args, kwargs in d.__dict__.get("_mesh_readouts", ()):
        node = ref()
        if node is None:
            continue
        keep = {k: node.__dict__[k] for k in ("op_id",) if k in node.__dict__}
        node.__dict__.update(method(d, *args, **kwargs).__dict__)
        node.__dict__.update(keep)
        live.append((ref, method, args, kwargs))
    d.__dict__["_mesh_readouts"] = live


# domains with a `rebuild(when=...)`, which `jno.core.solve` watches (weakly: a dropped domain leaves)
_REBUILDING_DOMAINS = _weakref.WeakSet()

_FACET_BLOCK_FOR = {"line": "vertex", "triangle": "line", "quad": "line", "tetra": "triangle", "hexahedron": "quad"}


def _boundary_shells(facets: np.ndarray) -> np.ndarray:
    """Label each boundary facet by which connected shell it belongs to.

    Two facets are joined when they share an EDGE (two nodes), not merely a corner — otherwise two
    surfaces meeting at a single point would be fused. Returns ``(n_facets,)`` labels; a solid part
    gives one shell, a body with an internal void gives two (measured: a box with a spherical
    cavity gives 540 outer + 80 cavity facets), and disjoint bodies give one each.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(facets) == 0:
        return np.zeros(0, dtype=np.int64)
    nodes, inv = np.unique(facets, return_inverse=True)
    inv = inv.reshape(facets.shape)
    rows = np.repeat(np.arange(len(facets)), facets.shape[1])
    inc = coo_matrix((np.ones(rows.size), (rows, inv.ravel())), shape=(len(facets), len(nodes)))
    adj = (inc @ inc.T).tocoo()
    adj.data = (adj.data >= 2).astype(np.int8)  # >= 2 shared nodes == a shared edge
    _n, labels = connected_components(adj, directed=False)
    return np.asarray(labels, dtype=np.int64)


_CELL_DIM = {"vertex": 0, "line": 1, "triangle": 2, "quad": 2, "tetra": 3, "hexahedron": 3, "wedge": 3, "pyramid": 3}


def _named_point_groups(mesh):
    """``{name: (k, 3) coordinates}`` of every named group made of 0-D ``vertex`` cells (a gmsh physical
    point). Read BEFORE `_drop_orphan_nodes`, which removes every vertex block (most are geometry
    construction points); the named ones become node regions afterwards, see `_register_node_region`.
    A cell set's indices are block-local, or global gmsh ids when they exceed the block (the rule
    `_extract_points_from_mesh` uses)."""
    pts = np.asarray(getattr(mesh, "points", np.zeros((0, 3))))
    out = {}
    for name, per_block in (getattr(mesh, "cell_sets", None) or {}).items():
        if name.startswith("gmsh:") or isinstance(per_block, dict):
            continue
        ids = []
        for b, idx in enumerate(per_block):
            if idx is None or len(idx) == 0 or b >= len(mesh.cells) or mesh.cells[b].type not in ("vertex", "point"):
                continue
            data, idx = np.asarray(mesh.cells[b].data), np.asarray(idx, dtype=np.int64)
            local = idx - (int(idx.min()) if idx.max() >= len(data) else 0)
            ids.append(data[local[(local >= 0) & (local < len(data))]].reshape(-1))
        if ids:
            out[name] = pts[unique_values(np.concatenate(ids))]
    return out


def _derive_region_cell_sets(mesh, dim: int):
    """Give a loaded mesh the ``interior`` / ``boundary`` tags jNO's own constructors write.

    A file built elsewhere carries gmsh *physical groups* under whatever names its author chose, or
    nothing at all — so the two tags every weak form needs (``u(*d.variable("boundary"))``) simply do
    not exist, and a perfectly good mesh loads into a domain you cannot write an equation against.

    Rather than teach every consumer about a second kind of tag, this synthesises the same
    ``cell_sets`` a native constructor would have written, before the existing tag machinery runs —
    so a derived tag is structurally identical to a native one. Names already present in the file
    are never overwritten: a mesh whose author defined ``boundary`` keeps their meaning of it.

    The boundary is topological (facets belonging to exactly one cell), which is also the only
    option for the many files that store no surface block at all. When it falls into more than one
    connected shell, each is additionally exposed as ``boundary_0``, ``boundary_1``, … so an
    internal cavity or a second body can be addressed on its own; a single-shell part gains no
    numbered tags, since they would only be noise.

    A ``.msh`` 2.2 file's physical groups (``gmsh:physical`` cell data named by ``field_data``) are
    turned into cell sets first, so they are tags like those of a 4.1 file.

    Returns ``(mesh, named, added)`` — the mesh (possibly with a facet block appended), the physical
    group names read from the file and the tag names derived here, for logging.
    """
    from .mesh_utils import MeshUtils, p1_cells_dict

    # A CURVED mesh stores `tetra10` / `triangle6`, whose first `dim+1` columns are the vertices;
    # `p1_cells_dict` supplies that first-order view, so an order-2 file gets its regions too.
    cd = p1_cells_dict(mesh) if getattr(mesh, "cells_dict", None) else {}
    cell_type = next((n for n in _VOLUME_BLOCKS_BY_DIM.get(int(dim), ()) if n in cd), None)
    if cell_type is None:
        return mesh, [], []  # no volume cells: a surface/shell mesh, refused with its own message
    existing = dict(getattr(mesh, "cell_sets", None) or {})
    # A .msh 2.2 file carries its physical groups as `gmsh:physical` cell data and a name table
    # (`field_data`: name -> [id, dim]), not as `cell_sets` (meshio fills those for 4.1 only). Every
    # named group becomes a cell set here, so a face the author called `inlet` is a tag like any other.
    physical = (getattr(mesh, "cell_data", None) or {}).get("gmsh:physical")
    named = []
    if physical is not None:
        for name, (gid, gdim) in (getattr(mesh, "field_data", None) or {}).items():
            if name in existing:
                continue
            sets_ = [
                np.flatnonzero(np.asarray(ids) == gid).astype(np.int64)
                if _CELL_DIM.get(_base_cell_type(b.type)) == int(gdim)
                else np.array([], dtype=np.int64)
                for b, ids in zip(mesh.cells, physical)
            ]
            if any(len(x) for x in sets_):
                existing[name] = sets_
                named.append(name)
    want_interior = "interior" not in existing
    want_boundary = "boundary" not in existing
    if not (want_interior or want_boundary):
        if named:
            return (
                meshio.Mesh(points=mesh.points, cells=list(mesh.cells), cell_sets=existing, field_data=mesh.field_data),
                named,
                [],
            )
        return mesh, [], []

    # `cells_dict` AGGREGATES same-type blocks, but `mesh.cells` keeps them split -- meshio emits one
    # block per gmsh entity, and a real CAD file has many (a sensor model here has 97). The boundary
    # is computed from the aggregate; the cell_sets must index each block separately.
    cells = np.asarray(cd[cell_type], dtype=np.int64)
    facets, _parent = MeshUtils._boundary_facets_unsorted(cells, cell_type)
    facet_type = _FACET_BLOCK_FOR[cell_type]

    blocks = list(mesh.cells)
    # The derived boundary always gets its own block rather than borrowing one the file supplies:
    # a file's surface blocks are its own named regions, generally a subset of the true boundary
    # (many files store none at all), and conflating them would silently redefine what they mean.
    facet_block = None
    if want_boundary:
        blocks.append(meshio.CellBlock(facet_type, facets))
        facet_block = len(blocks) - 1

    def _empty_per_block():
        return [np.array([], dtype=np.int64) for _ in blocks]

    vol_blocks = [i for i, b in enumerate(blocks) if _base_cell_type(b.type) == cell_type]
    sets = {k: list(v) + [np.array([], dtype=np.int64)] * (len(blocks) - len(v)) for k, v in existing.items()}
    added = []
    if want_interior:
        s = _empty_per_block()
        for i in vol_blocks:  # every block of the volume type, not just the first
            s[i] = np.arange(len(blocks[i].data), dtype=np.int64)
        sets["interior"] = s
        added.append("interior")
    if want_boundary:
        s = _empty_per_block()
        s[facet_block] = np.arange(len(blocks[facet_block].data), dtype=np.int64)
        sets["boundary"] = s
        added.append("boundary")
        labels = _boundary_shells(np.asarray(blocks[facet_block].data))
        n_shell = int(labels.max()) + 1 if labels.size else 0
        if n_shell > 1:  # only worth naming when there IS more than one
            for k in range(n_shell):
                sk = _empty_per_block()
                sk[facet_block] = np.flatnonzero(labels == k).astype(np.int64)
                sets[f"boundary_{k}"] = sk
                added.append(f"boundary_{k}")

    return meshio.Mesh(points=mesh.points, cells=blocks, cell_sets=sets, field_data=mesh.field_data), named, added


def _is_lazy_source(obj: Any) -> bool:
    """Whether ``obj`` is an array-like jNO can slice **without reading it whole**.

    Duck-typed on purpose -- ``.shape`` plus ``__getitem__`` is the whole contract, so h5py, zarr,
    tensorstore and ``np.memmap`` all qualify and none of them is imported here. An eager
    ``np.ndarray`` / ``jnp.ndarray`` satisfies it too, so callers must test those first: they are
    cheaper handled eagerly and some downstream paths rely on their concreteness.
    """
    if isinstance(obj, np.memmap):  # an np.ndarray subclass, but a file the batches are read from
        return True
    if isinstance(obj, (np.ndarray, jnp.ndarray, tuple, list, str, bytes)):
        return False
    return hasattr(obj, "shape") and hasattr(type(obj), "__getitem__")


def _scalar_float(value: Any) -> float:
    """Convert a scalar-like Python/NumPy/JAX value to float for BC callbacks."""
    arr = np.asarray(value)
    if arr.shape != ():
        raise TypeError(f"Expected scalar value, got shape {arr.shape}.")
    return float(arr.item())


def _is_plain_value(v) -> bool:
    """A concrete number or array -- what an AttachedLiteral can re-read -- as opposed to an expression,
    a trainable parameter or a traced value, which are captured as written."""
    import jax

    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float, complex, np.number, np.ndarray)):
        return True
    return isinstance(v, jax.Array) and not isinstance(v, jax.core.Tracer)


class _LawProperty:
    """``d.<name>`` when a region attached a **material law** (a function of fields): not a coefficient yet.

    Call it with the fields the laws depend on -- ``d.k(T)`` -- to get the coefficient, with numbers passed
    through and each law evaluated at the arguments. Used bare in arithmetic it raises, naming the regions and
    the fix: a law silently treated as a number or as a function of position would be wrong physics."""

    __slots__ = ("_domain", "_name", "_regions", "_refusal")

    def __init__(self, domain, name, regions, refusal=None):
        self._domain, self._name, self._regions = domain, name, list(regions)
        self._refusal = refusal  # an incomplete property: the error to raise where it is used

    def __call__(self, *args):
        if not args:
            raise TypeError(f"domain.{self._name}(): give the field(s) the law depends on, e.g. d.{self._name}(T).")
        return self._domain._attached_coefficient(self._name, args)

    def _refuse(self, *_a, **_k):
        if self._refusal:
            raise AttributeError(self._refusal)
        raise TypeError(
            f"domain.{self._name} is a material law in region(s) {self._regions}: a function of a field, so it "
            f"has no value until it is evaluated. Write d.{self._name}(T) (with the field it depends on) where "
            f"it is used, e.g. d.{self._name}(T) * (T.x * v.x + T.y * v.y)."
        )

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _refuse
    __truediv__ = __rtruediv__ = __pow__ = __rpow__ = __matmul__ = __rmatmul__ = __neg__ = _refuse

    def __repr__(self):
        return f"<material law d.{self._name} in {self._regions}: call it, d.{self._name}(T)>"


def _masked_sum(values, mask_cls, default, *, what: str, key: str):
    """``sum_k mask_cls(k) * values[k]`` — the one desugaring behind ``_by_region`` and ``_by_tag``.

    ``default`` (when nonzero) is added over the *complement* of the listed keys, so a cell/facet in no
    listed region gets it. The two callers differ only in which mask leaf they emit and in what they
    validate their keys against; the arithmetic, the empty-mapping check and the view guard are shared.
    """
    from ..trace.views import _VIEW_TYPES  # local: filled at the END of the views module

    # A typed view survives the sum -- ``Placeholder.__mul__`` yields to views, so ``RegionMask * K``
    # comes back a MatrixView and ``d.K @ grad(u)`` keeps working. That only holds while the values
    # agree on ONE view class: mixing them silently returns whichever ``_rewrap`` ran last (measured:
    # a MatrixView region plus a VectorView region yields a MatrixView, no error), and the assembler
    # then contracts the wrong rank. Physics, not a crash -- so reject it here.
    seen: Dict[Any, list] = {}
    for k, v in values.items():
        if isinstance(v, _VIEW_TYPES):
            seen.setdefault(type(v), []).append(str(k))
    if len(seen) > 1:
        kinds = ", ".join(
            f"{cls.__name__} for {sorted(ks)}" for cls, ks in sorted(seen.items(), key=lambda p: p[0].__name__)
        )
        raise ValueError(
            f"domain.{what}: the values mix view types ({kinds}). Every {key} must present the same "
            f"rank -- a coefficient cannot be a matrix on one {key} and a vector on another. Wrap the "
            "odd one out so all values agree."
        )

    expr = None
    for k, value in values.items():
        term = mask_cls(str(k)) * value
        expr = term if expr is None else expr + term
    if expr is None:
        raise ValueError(f"domain.{what}: the {{{key}: value}} mapping is empty.")
    if default is not None and (isinstance(default, AttachedLiteral) or default != 0):
        covered = None
        for k in values:
            m = mask_cls(str(k))
            covered = m if covered is None else covered + m
        expr = expr + default * (1.0 - covered)
    return expr


def _is_facet_predicate(where) -> bool:
    """True if ``where`` is a richer boundary-facet predicate ``f(x, n, name)`` (by param names)."""
    import inspect

    try:
        params = list(inspect.signature(where).parameters)
    except (ValueError, TypeError):
        return False
    return len(params) == 3 and params[1] in ("n", "normal", "normals") and params[2] in ("name", "names")


def _describe_constructor(constructor) -> str:
    """A short description of what a domain was built from.

    The bare ``{constructor}`` interpolation dumped the whole shape dataclass -- ``_node``,
    ``_mesh_order``, ``_structured``, ``_attach`` and every polygon vertex, ~400 characters of
    internals to say "a two-region shape". Name the regions instead; that is the part a reader
    is checking.
    """
    try:
        if isinstance(constructor, (str, bytes)):
            return str(constructor)
        items = getattr(constructor, "_region_items", None)
        if callable(items):
            names = [str(n) for n, _sub in items() if n]
            if len(names) > 1:
                return f"shape with {len(names)} regions {names}"
            if names:
                return f"shape region {names[0]!r}"
        node = getattr(constructor, "_node", None)
        kind = node[0] if isinstance(node, tuple) and node else type(constructor).__name__
        dim = getattr(constructor, "dim", None)
        return f"shape ({kind}{f', dim {dim}' if dim else ''})"
    except Exception:  # noqa: BLE001 - a log line must never be the thing that fails a build
        return type(constructor).__name__


def _point_normals_from_facets(sub, sub_n, bpts, dim):
    """Per-point outward normal for a facet subset: average the incident facet normals at each point.

    Shared by both boundary-tag paths so they agree by construction. They did not: the **facet**
    predicate (:meth:`domain._tag_by_facet`) stored per-point normals while the ordinary **coordinate**
    predicate (:meth:`domain._register_tag_boundary_region`) did not, so a tag's normals existed only
    when the mesh happened to carry that name as a cell set. Anything reading ``normals_by_tag``
    then saw a *silently missing* entry — see :func:`jno.rcwa._z_ambient_faces`, where a zero normal
    disqualified every face and RCWA could not find its own superstrate/substrate.

    Points are matched by rounded coordinate (9 dp), the same key ``_tag_by_facet`` has always used —
    ``bpts`` comes from ``np.unique`` on those very vertices, so every point has at least one facet.
    """
    acc = {}
    for f, fn in zip(sub, sub_n):
        for v in f:
            key = tuple(np.round(v[:dim], 9))
            a = acc.get(key)
            acc[key] = fn if a is None else a + fn
    pn = np.array([acc[tuple(np.round(p[:dim], 9))] for p in bpts])
    return pn / (np.linalg.norm(pn, axis=1, keepdims=True) + 1e-30)


def _facet_normals(ents, dim, mesh=None):
    """Outward unit normal per boundary facet (``ents`` is ``(E, k, dim)`` facet-vertex coords).

    With ``mesh`` (a meshio mesh carrying volume cells) the orientation comes from the **topology**, via
    :func:`~jno.utils.solver.fem_facets.compute_face_normals`: a boundary facet belongs to exactly one
    cell, so "outward" is "away from that cell's opposite vertex". Exact for any shape.

    Without volume cells there is no topology to ask, and it falls back to orienting away from the
    boundary centroid. That fallback is only exact for a **star-shaped** domain: on an annulus it gives the
    inner hole a normal pointing into the material, which is the wrong sign for any law linear in ``n``.
    It was the unconditional rule here until the moving-boundary work measured it.
    """
    ents = np.asarray(ents, dtype=float)
    if dim == 2:
        t = ents[:, 1] - ents[:, 0]
        out = np.stack([t[:, 1], -t[:, 0]], axis=1)
    elif ents.shape[1] == 4:
        # A hexahedron's face is a quadrilateral and need not be planar, so no single edge pair gives
        # its normal. The cross of the two DIAGONALS does, and is the rule the facet tables already
        # use (`fem_facets.compute_face_normals`) -- keeping the two in step matters because the sign
        # below is fixed by comparing against them.
        out = np.cross(ents[:, 2] - ents[:, 0], ents[:, 3] - ents[:, 1])
    else:
        out = np.cross(ents[:, 1] - ents[:, 0], ents[:, 2] - ents[:, 0])
    out = out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-30)

    # The volume cell is not implied by the dimension: a 2-D mesh is triangles or quads, a 3-D one
    # tets or hexes. Ask the mesh which it holds rather than assuming the simplex.
    cells, cell_type = None, None
    for key, name in {2: (("triangle", "triangle"), ("quad", "quad"))}.get(
        int(dim), (("tetra", "tetrahedron"), ("hexahedron", "hexahedron"))
    ):
        cells = None if mesh is None else getattr(mesh, "cells_dict", {}).get(key)
        if cells is not None and len(cells):
            cell_type = name
            break
    if cells is not None and len(cells):
        from ..utils.solver.fem_facets import build_facet_connectivity, compute_face_normals

        conn = build_facet_connectivity(np.asarray(cells), cell_type)
        good = compute_face_normals(np.asarray(mesh.points), conn, np.asarray(cells), cell_type)
        # match each facet to its topological twin by centroid -- ``ents`` carries coordinates, not ids
        from scipy.spatial import cKDTree

        gmid = np.asarray(mesh.points)[np.asarray(conn.face_nodes), :dim].mean(axis=1)
        d, j = cKDTree(gmid).query(ents.mean(axis=1)[:, :dim])
        tol = 1e-8 * max(float(np.ptp(gmid)), 1.0) if gmid.size else 0.0
        if float(np.max(d, initial=0.0)) <= tol:
            return np.where((np.einsum("ij,ij->i", out, good[j]) < 0.0)[:, None], -out, out)

    ctr = ents.reshape(-1, dim).mean(axis=0)  # fallback: away from the boundary centroid
    return np.where((np.einsum("ij,ij->i", out, ents.mean(axis=1) - ctr) < 0.0)[:, None], -out, out)


def _facet_current_names(boundary_regions, mid):
    """Each facet centroid's current region name (the specific named region containing it, else
    ``"boundary"``)."""
    names = np.array(["boundary"] * len(mid), dtype=object)
    for tag, region in boundary_regions.items():
        if tag == "boundary":
            continue
        for i, p in enumerate(mid):
            if names[i] == "boundary" and region.contains(p):
                names[i] = tag
    return names


def _regions_of(plan):
    """The ``(name, Shape)`` pairs of a multi-region plan; empty for any other plan."""
    node = getattr(plan, "_node", None)
    return tuple(node[1]) if (isinstance(node, tuple) and node and node[0] == "regions") else ()


def _declared_size(plan):
    """The plan's declared mesh resolution, or ``None`` if it has none.

    A multi-region plan carries no size of its own — the sizes sit on its REGIONS — so asking the
    combined plan reports ``None`` even when every region declared one. Reading only the outer value
    would tell a domain it has no declared resolution when it plainly does.
    """
    own = getattr(plan, "_size", None)
    if own is not None:
        return own
    sizes = [sh._size for _n, sh in _regions_of(plan) if getattr(sh, "_size", None) is not None]
    if not sizes:
        return None
    # A size may be per-axis (a tuple), so regions cannot be compared directly; the finest scalar
    # component is what "is there a declared resolution, and how fine" means here.
    return min(sizes, key=lambda v: min(np.atleast_1d(np.asarray(v, dtype=float))))


def _is_interface_tag(name, plan):
    """True for ``"A|B"`` where A and B are both regions of ``plan`` — the mesher's shared facet."""
    if not isinstance(name, str) or "|" not in name:
        return False
    known = {n for n, _ in _regions_of(plan)}
    return bool(known) and all(part in known for part in name.split("|"))


def _region_predicate(sub, earlier):
    """A region's membership as a coordinate predicate, in the ``(x, y, ...)`` form tags are called with.

    ``Shape.regions`` lets regions OVERLAP and resolves them by declaration order -- a point belongs
    to the FIRST region containing it, which is how the mesh itself is labelled (``emit._to_meshio``)
    and how ``fem_utils._cell_region_mask`` reads them back. So membership is "inside me, and inside
    none declared before me": geometric containment alone is not belonging, and using it would stop
    the region masks being a partition. ``by_region`` sums ``mask * value``, so a background region
    declared last -- one that encloses everything -- would have its coefficient added on top of every
    other region's, silently and physically rather than as an error.
    """

    def where(*coords):
        pts = np.stack(np.broadcast_arrays(*[np.asarray(c) for c in coords]), axis=-1).reshape(-1, len(coords))
        if pts.shape[1] < 3:  # a 2-D plan lives at z = 0
            pts = np.concatenate([pts, np.zeros((len(pts), 3 - pts.shape[1]))], axis=1)
        m = np.asarray(sub.contains(pts)).reshape(-1).astype(bool)
        for prior in earlier:
            m &= ~np.asarray(prior.contains(pts)).reshape(-1).astype(bool)
        return m

    # so a consumer can tell a region's own membership from a `d.tag` that REPLACED it under the same name
    where._jno_region = True
    return where


class _LazyReference(dict):
    """A dict whose entries for some keys are drawn on first read: a mesh-free domain's reference clouds.

    The keys are known up front (``_pending``), so ``in``, ``len``, iteration and ``keys`` answer without
    drawing anything; reading a pending key's VALUE draws that one tag (`domain._fill_reference`), and
    reading all values (``items``, ``values``, ``copy``, pickling) draws every pending tag first. A
    value set before its draw is kept -- the draw only fills what is still missing.
    """

    def __init__(self, base, fill):
        super().__init__(base)
        self._pending = set()
        self._fill = fill

    def _need(self, key):
        if key in self._pending:
            self._fill(key)

    def _need_all(self):
        for key in list(self._pending):
            self._fill(key)

    def __getitem__(self, key):
        self._need(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self._need(key)
        return super().get(key, default)

    def __contains__(self, key):
        return key in self._pending or super().__contains__(key)

    def keys(self):
        return list(super().keys()) + [k for k in self._pending if not super().__contains__(k)]

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def items(self):
        self._need_all()
        return super().items()

    def values(self):
        self._need_all()
        return super().values()

    def copy(self):
        self._need_all()
        return dict(super().items())

    def pop(self, key, *default):
        self._need(key)
        self._pending.discard(key)
        return super().pop(key, *default)

    def setdefault(self, key, default=None):
        self._need(key)
        return super().setdefault(key, default)

    def __setitem__(self, key, value):
        self._pending.discard(key)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._pending.discard(key)
        if super().__contains__(key):
            super().__delitem__(key)

    def __reduce__(self):  # pickles (and deep-copies) as the plain dict it stands for
        self._need_all()
        return (dict, (dict(super().items()),))

    def __repr__(self):
        return f"{type(self).__name__}(keys={self.keys()!r}, pending={sorted(self._pending)!r})"


class _UnknownNamespace:
    """``domain.unknown`` -- callable as ``d.unknown(...)``, and the shape namespace ``.scalar`` / ``.vector``
    / ``.matrix``. Each builds the same kind of unknown; the namespace only spells the shape."""

    __slots__ = ("_domain",)

    def __init__(self, domain):
        self._domain = domain

    def __call__(
        self,
        value_shape=(),
        name="u",
        *,
        order=1,
        space="Lagrange",
        complex=False,
        symmetric=False,
        constant=False,
        region=None,
    ) -> "Unknown":
        return self._domain._make_unknown(
            value_shape=value_shape,
            name=name,
            order=order,
            space=space,
            complex=complex,
            symmetric=symmetric,
            constant=constant,
            region=region,
        )

    def scalar(self, name="u", *, order=1, space="Lagrange", complex=False, constant=False, region=None) -> "Unknown":
        """A scalar unknown, ``value_shape=()``. ``constant=True``: ONE value over the whole domain."""
        return self(value_shape=(), name=name, order=order, space=space, complex=complex, constant=constant, region=region)

    def vector(self, n, name="u", *, order=1, space="Lagrange", complex=False, constant=False, region=None) -> "Unknown":
        """A vector unknown with ``n`` components, ``value_shape=(n,)``. ``constant=True``: one vector."""
        return self(
            value_shape=(int(n),), name=name, order=order, space=space, complex=complex, constant=constant, region=region
        )

    def matrix(self, n, m, *, symmetric=False, name="u", order=1, complex=False, constant=False, region=None) -> "Unknown":
        """An ``n x m`` matrix unknown. ``symmetric=True`` (square only) stores the ``n(n+1)/2`` upper-triangle
        values per node while the symbol behaves as the full matrix in every expression. ``constant=True``:
        one matrix over the whole domain."""
        return self(
            value_shape=(int(n), int(m)),
            name=name,
            order=order,
            complex=complex,
            symmetric=symmetric,
            constant=constant,
            region=region,
        )


class domain(MeshIOMixin):
    """
    Mesh-based domain class for defining computational domains and sampling collocation points.

    Supports:
    - Rectangle, circle, and custom geometries via PyGmsh
    - Loading meshes from files
    - Sampling interior and boundary points
    - Time-dependent problems

    Attributes:
        _mesh_pool: Full mesh vertices per tag (private, used for sampling)
        context: Unified dict of spatial (B,N,D) and parametric (B,F) arrays for training
    """

    time: Optional[Tuple[float, float, int]]
    compute_mesh_connectivity: bool
    _mesh_pool: Dict[str, Any]
    context: Dict[str, Any]
    fem_context: Dict[str, Any]
    mesh_connectivity: Optional[Dict[str, Any]]

    @classmethod
    def _from_geometry(
        cls,
        geometry_constructor: Callable,
        *,
        algorithm: int = 6,
        time: Optional[Tuple[float, float, int]] = None,
        compute_mesh_connectivity: bool = True,
    ) -> "domain":
        return cls(
            constructor=geometry_constructor,
            algorithm=algorithm,
            time=time,
            compute_mesh_connectivity=compute_mesh_connectivity,
        )

    @classmethod
    def line(
        cls,
        x_range=(0, 1),
        mesh_size=0.1,
        *,
        algorithm: int = 6,
        time: Optional[Tuple[float, float, int]] = None,
        compute_mesh_connectivity: bool = True,
    ) -> "domain":
        """Instantiate a 1D line domain."""
        return cls._from_geometry(
            Geometries.line(x_range=x_range, mesh_size=mesh_size),
            algorithm=algorithm,
            time=time,
            compute_mesh_connectivity=compute_mesh_connectivity,
        )

    @classmethod
    def poly(
        cls,
        vertices,
        *,
        name: str = "polygon",
        time: Optional[Tuple[float, float, int]] = None,
        compute_mesh_connectivity: bool = False,
    ) -> "domain":
        """Instantiate a Shapely-backed polygon CSG domain.

        ``domain.poly(...)`` returns the lazy CSG domain class (no mesh until
        sampled). For a meshed polygon, build one with ``jno.shape.polygon(...)``
        and realize it via ``.domain()``.
        """
        from .polygon_domain import PolygonDomain

        return PolygonDomain(
            vertices,
            name=name,
            time=time,
            compute_mesh_connectivity=compute_mesh_connectivity,
        )

    @classmethod
    def from_array(
        cls,
        tags: dict,
        compute_mesh_connectivity: bool = False,
    ) -> "domain":
        """Create a point-cloud domain from in-memory coordinate arrays.

        Avoids writing a ``.npz`` file by hand — useful for sparse sensor
        observations or any custom set of collocation points.

        Args:
            tags: Mapping of tag name to ``(N, D)`` numpy array of coordinates, ``D <= 3``
                (more columns raise: rows of high-dimensional samples go in as a tensor,
                ``dom.variable('rows', a[None, None])``).
            compute_mesh_connectivity: Whether to build mesh connectivity data.

        Returns:
            Domain whose variable sets correspond to the keys of ``tags``.

        Example::

            import numpy as np
            sensors = np.random.rand(20, 2)          # 20 points in 2-D
            dom = jno.domain.from_array({"obs": sensors})
            x, y, _ = dom.variable("obs")
        """
        import os
        import tempfile

        import numpy as np

        tmp = tempfile.NamedTemporaryFile(suffix=".npz", delete=False)
        tmp.close()
        np.savez(tmp.name, **tags)
        try:
            return cls(
                constructor=tmp.name,
                compute_mesh_connectivity=compute_mesh_connectivity,
            )
        finally:
            os.unlink(tmp.name)

    def __new__(cls, constructor=None, **kwargs):
        """Dispatch to PolygonDomain when constructor is a shapely geometry, vertex list, or dict."""
        if cls is domain and constructor is not None:
            if not isinstance(constructor, (str, domain)) and not callable(constructor):
                from .polygon_domain import PolygonDomain

                _POLY_KWARGS = frozenset(
                    {
                        "name",
                        "geometry",
                        "regions",
                        "source_edges",
                        "time",
                        "compute_mesh_connectivity",
                        "mesh_size",
                        "sampler",
                        "samplers",
                        "resampling_strategy",
                        "resampling_strategies",
                    }
                )
                poly_kwargs = {k: v for k, v in kwargs.items() if k in _POLY_KWARGS}
                return PolygonDomain(constructor, **poly_kwargs)
        return super().__new__(cls)

    def __init__(
        self,
        constructor: Union[Callable, str, "domain", None] = None,
        algorithm: Optional[int] = None,
        time: Optional[Tuple[float, float, int]] = None,
        tau: Optional[Tuple[float, float, int]] = None,
        compute_mesh_connectivity: Optional[bool] = None,
        keep_orphan_nodes: bool = False,
        axisymmetric: bool = False,
        **_ignored_kwargs,
    ):
        # The (x, y) plane is a meridian (r, z) half-plane of a body of revolution. jNO still applies no ring
        # measure for you; operators that integrate over the revolved geometry (d.irradiation) read this.
        self.__dict__["axisymmetric"] = bool(axisymmetric)
        if "mesh_size" in _ignored_kwargs:
            raise ValueError(
                "jno.domain(<shape or callable>, mesh_size=...) does not read `mesh_size`. It is only "
                "honoured on the POLYGON path -- `domain.__new__` routes there for a constructor that "
                "is not callable, and a `jno.shape` defines `__call__`, so a shape goes to the generic "
                "domain instead and the size lands in **_ignored_kwargs. Measured on a unit box: "
                "mesh_size=0.5, 0.3, 0.18 and 0.1 ALL returned the same 340-node mesh, with nothing "
                "reported -- a refinement study that never refined. Put the size on the shape, which is "
                "where it belongs: `jno.shape.box(0, 0, 0, 1, 1, 1).sized(h).domain()`, or "
                "`jno.shape.rect(0, 0, 1, 1, size=h).domain()`. Passing raw polygon points instead of a "
                "shape keeps `mesh_size=` working, because that is the path it was written for."
            )
        if "structured" in _ignored_kwargs:
            raise ValueError(
                "jno.domain(..., structured=True) was replaced by shape.structured() and is no longer "
                "read. It was being swallowed by **_ignored_kwargs, so the domain came back WITHOUT a "
                "grid descriptor and the failure surfaced far away (scheme='spectral' refusing a "
                "domain the caller believed was structured). Spell it "
                "jno.shape.rect(0, 0, 1, 1, size=h).structured().domain() instead."
            )
        """
        Initialize the domain.

        Args:
            constructor: Function accepting a pygmsh.geo.Geometry object, an existing domain,
                or a path to a meshfile
            algorithm: Gmsh meshing algorithm
            time: Tuple of (start, end, n) for physical time-dependent problems (a ``u.t`` derivative).
            tau: Tuple of (start, end, n) for a **pseudo-time load path** — identical grid machinery to
                ``time`` but flagged so ``fem.solve`` marches it as a history path (driven by ``.i(k)``)
                rather than integrating a physical time derivative. Use for quasi-static load-stepping
                (e.g. an elasto-plastic load→unload cycle). Pass ``time`` **or** ``tau``, not both.
            mesh_connectivity: Wether or not to compute the some hyperparameters about the mesh (needed for finite_difference methods)

        A geometry built with :meth:`jno.shape.structured` is meshed as a regular lattice rather than
        by gmsh, and records its grid descriptor on :attr:`grid` / ``mesh_connectivity["grid"]``.
        """
        # `tau=` is a pseudo-time (load-path) alias of `time=`: reuse the whole grid/coordinate/tiling
        # machinery, only flag it so the solve marches it as a history path instead of integrating u.t.
        _pseudo_time = tau is not None
        if _pseudo_time:
            if time is not None:
                raise ValueError("domain: pass time= (physical time) OR tau= (pseudo-time load path), not both.")
            time = tau
        if isinstance(constructor, domain):
            existing_domain = constructor

            if algorithm is None:
                algorithm = int(getattr(existing_domain, "_algorithm", 6))

            if time is None:
                time = cast(
                    Optional[Tuple[float, float, int]],
                    getattr(existing_domain, "time", None),
                )

            if compute_mesh_connectivity is None:
                compute_mesh_connectivity = bool(getattr(existing_domain, "compute_mesh_connectivity", True))

            cloned = cloudpickle.loads(cloudpickle.dumps(existing_domain))
            self.__dict__.update(cloned.__dict__)

            self.log = get_logger()
            self._algorithm = algorithm
            self.compute_mesh_connectivity = bool(compute_mesh_connectivity)
            self._constructor_source = getattr(existing_domain, "_constructor_source", None)
            self.time = time
            self._is_time_dependent = time is not None
            self._is_pseudo_time = _pseudo_time or bool(getattr(existing_domain, "_is_pseudo_time", False))

            if getattr(existing_domain, "_is_time_dependent", False):
                base_mesh_pool: Dict[str, Any] = {}
                mesh_pool = cast(Dict[str, Any], getattr(self, "_mesh_pool", {}))

                for tag, points in mesh_pool.items():
                    if tag == "initial":
                        continue
                    if hasattr(points, "ndim") and points.ndim >= 3:
                        base_mesh_pool[tag] = np.asarray(points[0]).copy()
                    else:
                        base_mesh_pool[tag] = np.asarray(points).copy()

                self._mesh_pool = base_mesh_pool

            self.context = {k: v for k, v in self.context.items() if k != "__time__"}

            if self._is_time_dependent:
                if time is None:
                    raise RuntimeError("Internal error: time-dependent cloned domain has time=None.")
                self._add_time_dimension(time[0], time[1], time[2])
            else:
                self.context["__time__"] = np.ones((1, 1))

            spatial_dims = self.dimension
            default_spatial = ["x", "y", "z"][:spatial_dims]
            self.indep = default_spatial + ["t"]
            self.spatial = [i for i in self.indep if i != "t"]
            return

        if algorithm is None:
            algorithm = 6
        if compute_mesh_connectivity is None:
            compute_mesh_connectivity = True

        self._init_empty_state(
            constructor_source=constructor,
            algorithm=algorithm,
            time=time,
            pseudo_time=_pseudo_time,
            compute_mesh_connectivity=compute_mesh_connectivity,
        )
        # Drop mesh nodes that belong to no cell (gmsh geometry-construction points — arc/circle
        # centres, spline control points — surface as isolated vertices, giving zero rows in the
        # assembled operator). Off by default via keep_orphan_nodes=True. Applied in _apply_mesh.
        self._keep_orphan_nodes = keep_orphan_nodes

        # A `shape.structured()` plan is meshed as a regular lattice instead of by gmsh: swap in the
        # lattice constructor and remember the grid descriptor to stamp on mesh_connectivity below.
        # `_plan` keeps the ORIGINAL shape, because the region-name/attachment collection further down
        # reads it off the constructor -- and the swapped-in closure carries neither, so a
        # `.name("steel").attach(k=2.0).structured()` plan used to lose its material without a word.
        self._structured_grid = None
        _plan = constructor if hasattr(constructor, "_node") else None
        if _plan is not None and _plan._structured is not None:
            constructor, self._structured_grid = self._structured_grid_setup(_plan)

        # Generate or load mesh / npz point cloud tags
        if isinstance(constructor, str):
            suffix = Path(constructor).suffix.lower()
            if suffix == ".npz":
                self._load_npz_tags(constructor)
                self.log.info(f"Loaded NPZ coordinate tags from {constructor}")
            else:
                self._load_mesh(constructor)
                self.log.info(f"Loaded mesh from {_describe_constructor(constructor)}")  # type: ignore[attr-defined]
        elif callable(constructor):
            # A `jno.shape` whose membership and extent are closed-form does NOT get meshed here.
            # It can be tagged and sampled from the geometry, which is everything a PINN needs, and
            # the mesh is built only if something later actually reads `.mesh` (see that property).
            # A structured plan is excluded: it has already been swapped for its lattice closure,
            # which is not a Shape and carries no analytic membership.
            # A MULTI-REGION plan defers when every region is analytic:
            # each region tag is then a closed-form membership test (`A` = points inside A's shape),
            # which is exactly the predicate machinery `tag(name, where)` already uses. Its INTERFACE
            # tags (`A|B`) are a different matter -- a shared conforming facet is the mesher's, and no
            # amount of point sampling reconstructs it -- so reading one builds the mesh (see
            # `variable`). Interiors served analytically, interfaces served by the mesher, nothing
            # served halfway.
            from ..geometry.shape import _can_sample_meshfree

            # A SINGLY named plan defers too: one name is one sub-body, there is no interface for the
            # mesher to resolve, and its `_shape_regions` entry is recorded either way — so meshing at
            # construction bought nothing. Its tag vocabulary is unchanged, deferred or not.
            _defer = (
                _plan is not None
                and _plan._structured is None
                and (
                    _plan._node[0] != "regions"
                    or all(getattr(sh, "is_analytic", lambda: False)() for _n, sh in _plan._node[1])
                )
                and hasattr(_plan, "is_analytic")
            )
            _why_eager = None
            if _defer:
                _defer, _why_eager = _can_sample_meshfree(_plan)
            if _defer:
                self._lazy_plan = _plan
                self.dimension = int(_plan.dim)
                self.ds = _declared_size(_plan)
                self._register_geometry_tags(_plan)
                if self._is_time_dependent and time is not None:
                    self._time_points = np.linspace(time[0], time[1], time[2])
                    self._geometry_tags["initial"] = self._geometry_tags["interior"]
                if _plan.is_analytic():
                    _how = "analytically"
                else:
                    # Honest about the one concession: this plan has no closed form, so gmsh ran
                    # once on the SURFACE. No volume mesh, but not "no mesher" either.
                    _how = f"from a {len(_plan.tessellate().facets)}-facet boundary tessellation"
                self.log.info(
                    f"Mesh-free domain from {_plan._node[0]} plan (dim {self.dimension}); "
                    f"tags {sorted(self._geometry_tags)} sample {_how}."
                )
            else:
                if _why_eager is not None:
                    self.log.info(f"This plan cannot be sampled mesh-free ({_why_eager}); meshing it.")
                self._generate_mesh(constructor, algorithm)
                self.log.info(f"Loaded mesh from {_describe_constructor(constructor)}")  # type: ignore[attr-defined]
            # A shape.regions() plan carries named sub-region shapes; remember them so jno.fem
            # per-region integration can restrict a term to a region's cells (centroid membership
            # via the region shape's ``contains`` — see ``_cell_region_mask``).
            #
            # ``_region_items`` rather than the raw ``("regions", ...)`` node, because a SINGLE named
            # shape is a region too -- it is spelled as a bare leaf, and gating on the node kind meant
            # ``rect.name("a").attach(k=2.0).domain().k`` reported "no attribute 'k'": the attachment
            # was collected from nowhere and dropped without a word. ``_region_items`` already returns
            # ``((name, shape),)`` for that case, so both spellings share one path.
            #
            # Read from `_plan` (the shape as written) rather than `constructor`, which a structured
            # plan has already replaced with its lattice closure.
            _shape = _plan if _plan is not None else constructor
            # A plan with `jno.np.parameter`s in its coordinates was built at their initial values;
            # register the stretch that puts the design back, for every solver that reads the mesh.
            self._shape_plan = _shape
            # (A mesh-free domain registers it when its mesh is first built: `_build_deferred_mesh`.)
            if "_lazy_plan" not in self.__dict__ and getattr(_shape, "_node", None) is not None:
                self._register_shape_stretch(_shape)
            _region_name = getattr(_shape, "_region_name", None)
            if getattr(_shape, "_node", (None,))[0] == "regions" or _region_name is not None:
                items = tuple(_shape._region_items())
                self._shape_regions = {name: sub for name, sub in items}
                self._collect_region_attachments(items)
            elif getattr(_shape, "_attach", None):
                # The other half of the same hole: properties attached to a shape that was never
                # named have no region to belong to, and would be silently discarded here.
                raise ValueError(
                    f"shape.attach({', '.join(sorted(map(str, _shape._attach)))}): this shape has no "
                    "region name, so the attached propert"
                    f"{'ies have' if len(_shape._attach) > 1 else 'y has'} nothing to attach to. "
                    "Name the region first -- `shape.name('steel').attach(...)`."
                )
        else:
            raise ValueError("Must provide either geometry_func, mesh file, or NPZ tag file")

        # `__dict__` rather than `.mesh`: reading the property would build the very mesh we deferred.
        if self.__dict__.get("_lazy_plan") is None:
            self._apply_mesh(self.__dict__.get("_mesh"))

        # Stamp the structured-grid descriptor so jno.fdm takes the direct-stencil fast path. Kept on
        # both mesh_connectivity (where the FD kernels read it) and as _grid_shape (existing convention).
        if self._structured_grid is not None and getattr(self, "mesh_connectivity", None):
            self.mesh_connectivity["grid"] = dict(self._structured_grid)
            self._grid_shape = self._structured_grid["shape"]

        # Add time dimension if needed
        if self._is_time_dependent:
            self._add_time_dimension(time[0], time[1], time[2])
        else:
            # Stationary problems: store a constant time = 1 so that
            # variable() always returns (x, y, t) consistently.
            self.context["__time__"] = np.ones((1, 1))

        # Set up independent variable names
        # dimension is now purely spatial (time is a separate axis)
        spatial_dims = self.dimension
        default_spatial = ["x", "y", "z"][:spatial_dims]
        default_indep = default_spatial + ["t"]

        self.indep = default_indep
        self.spatial = [i for i in self.indep if i != "t"]

        user_spatial_dims = len(self.spatial)
        if user_spatial_dims < spatial_dims:
            self.dimension = user_spatial_dims
            for tag, pts in self._mesh_pool.items():
                if pts.shape[-1] > self.dimension:
                    self._mesh_pool[tag] = pts[..., : self.dimension]

        # Last, so every attribute this domain will ever set is already in place to be compared against.
        self._check_attachment_clashes()

    def _init_empty_state(
        self,
        *,
        constructor_source: Any = None,
        algorithm: int = 6,
        time: Optional[Tuple[float, float, int]] = None,
        pseudo_time: bool = False,
        compute_mesh_connectivity: bool = True,
    ) -> None:
        """Initialize common domain bookkeeping without loading a mesh.

        Subclasses that provide their own geometry/sampling backend can call
        this to get the same context, tag, batching, and logging attributes as
        regular mesh-backed domains.
        """
        super().__init__()
        self.log = get_logger()
        self._algorithm = algorithm
        self._constructor_source = constructor_source

        # Storage
        self.compute_mesh_connectivity = compute_mesh_connectivity
        self._mesh_pool = {}  # full mesh vertices per tag (M, D)
        self.context: Dict[str, Any] = {}  # unified: spatial (B,N,D) + params (B,F)
        self._param_tags: set = set()  # tags that are parametric (TensorTag)
        self.normals_by_tag: Dict[str, np.ndarray] = {}
        self._boundary_registry: Dict[str, Dict[str, Any]] = {}
        self._interface_registry: Dict[str, Dict[str, Any]] = {}
        self._tag_edges: Dict[str, np.ndarray] = {}
        self._tag_triangles: Dict[str, np.ndarray] = {}
        # A tag's facets, by node count: 2 -> _tag_edges, 3 -> _tag_triangles, 4 -> _tag_quads
        # (the boundary face of a hexahedron). Read them through `tag_facets`, which picks the
        # store the mesh actually filled instead of guessing it from the dimension.
        # 4-node cells: a quadrilateral. In 2-D that is a VOLUME cell (the mesh itself);
        # in 3-D it is a hexahedron's boundary face.
        self._tag_quads: Dict[str, np.ndarray] = {}
        # Node-count -> store, in the order a facet lookup should try them.
        self._tag_facet_stores = ("_tag_edges", "_tag_triangles", "_tag_quads")
        self._boundary_regions: Dict[str, BoundaryRegion] = {}
        # User-defined predicate regions from domain.tag(name, where): name -> spatial predicate.
        # Consulted by _make_tag_location_fn (FEM boundary location-fn, auto-restricted to the
        # boundary) and by tag() to build the sampling pool.
        self._tag_predicates: Dict[str, Any] = {}
        # Precomputed simplex pools (segments / triangles + optional normals)
        # for in-JIT collocation sampling — built by ``_build_simplex_pools`` on FIRST ACCESS to
        # ``_simplex_pools``, not at mesh-apply time (see the property below).
        self._simplex_pool_store: Dict[str, SimplexPool] = {}
        self._simplex_pools_built = True  # nothing to build until a mesh is applied
        # self._boundary_predicates: Dict[str, Callable] = {}

        # Neural operator storage
        self.parameters: Dict[str, Any] = {}
        self.arrays: Dict[str, np.ndarray] = {}
        self.tag_indices: Dict[str, np.ndarray] = {}
        self.avaiable_mesh_tags: List[str] = []  # names of the tags from the mesh generator
        self._boundary_loop_tags: set = set()  # tags extracted from line cells (boundary loops)
        self.mesh_connectivity = None  # precomputed mesh connectivity data
        # Resampling support
        self._mesh_points: Dict[str, np.ndarray] = {}  # Full mesh points for resampling
        self._mesh_pool_groups: Dict[str, List[Tuple[int, Any]]] = {}  # Per-tag sampling groups as (batch_count, points)
        self._normal_pool_groups: Dict[
            str, List[Tuple[int, np.ndarray]]
        ] = {}  # Per-tag normal groups as (batch_count, normals)
        self._resampling_strategies: Dict[str, Any] = {}  # Tag -> ResamplingStrategy
        self._sub_domains: List[Dict[str, Any]] = []  # metadata from merged sub-domains
        self._batch_domain_map: Optional[np.ndarray] = None  # maps batch index → sub-domain index

        # Configuration
        self.dimension: int = 2
        self.total_samples: int = 1
        self.time = time
        self._is_time_dependent = time is not None
        self._is_pseudo_time = pseudo_time
        self._verbose = True
        self.same_domain = False

        # Tracking
        self.index_tags: List[str] = []
        self.normal_tags: List[str] = []
        self.reference_solutions: List[Callable] = []
        self.sample_dict: List = []

        # Meshio mesh. `_lazy_plan` holds the shape a deferred build would mesh; while it is set,
        # `.mesh` is a promise rather than an absence (see the `mesh` property).
        self._lazy_plan = None
        self._algorithm = algorithm
        self.mesh = None

    def _load_npz_tags(self, npz_file: str):
        """Load per-tag coordinate arrays from a .npz file.

        Expected NPZ structure:
        - Each key is a tag name (e.g. "Air", "WallS", ...)
        - Each value is a numeric array of shape (N, D), with D >= 1
        """
        npz_path = Path(npz_file)
        if not npz_path.exists():
            raise FileNotFoundError(f"NPZ file not found: {npz_file}")

        loaded = np.load(npz_path, allow_pickle=False)
        tags = list(loaded.files)
        if not tags:
            raise ValueError(f"No arrays found in NPZ file: {npz_file}")

        self.mesh = None
        self._mesh_pool = {}
        self.avaiable_mesh_tags = []

        inferred_dim: Optional[int] = None
        for tag in tags:
            arr = np.asarray(loaded[tag], dtype=np.float64)

            if arr.ndim != 2:
                raise ValueError(f"NPZ tag '{tag}' must have shape (N, D), got {arr.shape}")
            if arr.shape[0] == 0:
                # Keep empty tags to preserve user intent.
                if inferred_dim is None:
                    inferred_dim = 2
                arr = np.zeros((0, inferred_dim), dtype=np.float64)
            elif arr.shape[1] < 1:
                raise ValueError(f"NPZ tag '{tag}' must have at least one coordinate column, got {arr.shape}")
            elif arr.shape[1] > 3:
                raise ValueError(
                    f"NPZ tag '{tag}' has {arr.shape[1]} columns, but a point-cloud domain holds at most 3 coordinate "
                    "columns (x, y, z); the others would be dropped silently. For rows of high-dimensional samples "
                    "(a discretised field per row) attach the array as a tensor and slice it: "
                    "`dom.variable('rows', a[None, None])` instead of `jno.domain.from_array({'rows': a})`."
                )

            if inferred_dim is None and arr.shape[0] > 0:
                inferred_dim = int(arr.shape[1])

            self._mesh_pool[tag] = arr
            self.context[tag] = arr[None, None, ...]
            self.avaiable_mesh_tags.append(tag)

        if inferred_dim is None:
            inferred_dim = 2
        self.dimension = inferred_dim

    def __lt__(self, other: Tuple[str, Any]) -> "domain":
        """Attach parameters or arrays using < operator."""
        if not isinstance(other, tuple) or len(other) != 2:
            raise ValueError("Use: domain < (name, value)")

        name, value = other

        if not isinstance(name, str):
            raise ValueError("Name must be a string")

        if isinstance(value, (int, float)):
            self.parameters[name] = float(value)
            self.log.info(f"Attached parameter '{name}' = {value}")
        elif isinstance(value, np.ndarray):
            self.arrays[name] = value.astype(default_np_float_dtype())
            self.log.info(f"Attached array '{name}' with shape {value.shape}")
        elif isinstance(value, (list, tuple)):
            arr = np.array(value, dtype=default_np_float_dtype())
            self.arrays[name] = arr
            self.log.info(f"Attached array '{name}' with shape {arr.shape}")
        else:
            raise ValueError(f"Value must be scalar or array, got {type(value)}")

        return self

    def __rmul__(self, n: int) -> "domain":
        """Batch the domain n times: 2 * domain samples 2x independently.

        When sample() is called, it will sample n times and concatenate results.

        Example::

            domain = 10 * domain.from_mesh(domain.rect, {...}, 0.05)
            domain.sample({"interior": (100, None)})  # Results in 1000 interior points
        """
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"Batch count must be positive integer, got {n}")
        current_batch = int(getattr(self, "_batch_count", getattr(self, "total_samples", 1)))
        if self._mesh_pool_groups:
            for tag, groups in self._mesh_pool_groups.items():
                self._mesh_pool_groups[tag] = [(count * n, points) for count, points in groups]
            for tag, groups in self._normal_pool_groups.items():
                self._normal_pool_groups[tag] = [(count * n, normals) for count, normals in groups]
        self._batch_count = max(1, current_batch) * n
        self.total_samples = self._batch_count
        self.same_domain = not any(len(groups) > 1 for groups in self._mesh_pool_groups.values())
        return self

    def __mul__(self, n: int) -> "domain":
        """Batch the domain n times: domain * 2 samples 2x independently."""
        return self.__rmul__(n)

    def _check_lazy_tensor_layout(self, tag, handle):
        """The lazy counterpart of :meth:`_normalize_tensor_time_axis` — *validate*, never rewrite.

        The eager path inserts the missing ``(B, T, ...)`` time axis for you. A lazy handle cannot be
        rewritten without reading it, which is the one thing it exists to avoid, so the same layout
        rule is enforced as an error instead: store the array with its time axis, or pass it eagerly.
        Refusing here is what keeps the silent-data-loss guarantee the eager path gives — the
        alternative is that ``H`` is read as the timestep count and most of the field is dropped.
        """
        shape = tuple(int(s) for s in handle.shape)
        b = self._effective_batch_count()
        if len(shape) < 3 or shape[0] not in (b, 1):
            return  # not routed as a spatial tensor; nothing to check (see _normalize_tensor_time_axis)

        n_t = 1
        if getattr(self, "_is_time_dependent", False):
            t_ctx = self.context.get("__time__")
            n_t = int(t_ctx.shape[0]) if t_ctx is not None and hasattr(t_ctx, "shape") else 1
        if len(shape) == 3:
            if self._rank3_axis1_is_steps(shape, n_t):
                raise ValueError(
                    f"domain.variable({tag!r}, <lazy {type(handle).__name__}>): the source has shape {shape}, one "
                    f"value per sample and timestep. The compiler reads that layout as (B, T, 1, k); an eager array "
                    f"is reshaped for you, a lazy source is not (that would read it). Store it as "
                    f"{(shape[0], shape[1], 1, shape[2])}, or pass an eager array."
                )
            if not self._rank3_axis1_is_nodes(tag, shape, n_t):
                return
        elif shape[1] in (n_t, 1):
            return

        raise ValueError(
            f"domain.variable({tag!r}, <lazy {type(handle).__name__}>): the source has shape {shape}, whose "
            f"axis 1 is {shape[1]}, but context tensors are (B, T, ...) and this domain has {n_t} timestep(s), "
            f"so axis 1 must be {n_t} or 1. An eager array is reshaped for you; a lazy source is not, because "
            f"that would read it. Store it with the time axis (shape {(shape[0], n_t) + shape[1:]}), or pass "
            f"an eager array."
        )

    def _normalize_tensor_time_axis(self, tag, tensor):
        """Give a grid-valued tensor tag the time axis the layout requires, or refuse.

        Context tensors are ``(B, T, ...)``. The compiler peels ``B`` with a vmap and then
        ``scan_over_time`` infers the time extent as ``max(v.shape[0])`` over every remaining value
        with ``ndim >= 3`` -- so a tensor attached as ``(B, H, W, C)``, the shape a user actually
        has, gets ``H`` read as the number of timesteps. One "timestep" then reaches the expression
        and the rest of the field is **silently discarded**: measured, a ``(4, 8, 5, 1)`` attach
        arrives at the evaluator as ``(5, 1)``.

        Nothing about that is discoverable -- the docstring above documents the *leading* dimension
        conventions and says nothing about axis 1 -- so it is normalized here, where the batch
        count, the time extent and the array are all still in hand.

        Only tensors the compiler routes as **spatial** (``shape[0] in (B, 1)``) are touched; a
        "shared" tag is never vmapped and so never reaches the time inference. Rank 3 is read too,
        by :meth:`_rank3_axis1_is_nodes` -- it escapes the ``ndim >= 3`` inference but not the
        single-window path, which takes axis 1 as time all the same. Rank < 3 is left alone: a
        ``(B, F)`` parameter reaches the expression whole.
        """
        b = self._effective_batch_count()
        if tensor.ndim < 3 or tensor.shape[0] not in (b, 1):
            return tensor

        n_t = 1
        if getattr(self, "_is_time_dependent", False):
            t_ctx = self.context.get("__time__")
            n_t = int(t_ctx.shape[0]) if t_ctx is not None and hasattr(t_ctx, "shape") else 1

        if tensor.ndim == 3:
            if self._rank3_axis1_is_nodes(tag, tuple(tensor.shape), n_t):
                return tensor[:, None, ...]  # (B, 1, n, k): one value per node, shared by every step
            if self._rank3_axis1_is_steps(tuple(tensor.shape), n_t):
                # (B, T, k), one value per sample and step. Left as it was, the compiler read it wrong: under
                # the default window (min_consecutive=1) every drawn step received step 0's value, and with
                # the full window every step received the whole series. (B, T, 1, k) is read right in both.
                return tensor[:, :, None, :]
            return tensor

        if tensor.shape[1] in (n_t, 1):
            return tensor  # already carries a time axis (or a broadcast one)

        if getattr(self, "_is_time_dependent", False):
            raise ValueError(
                f"domain.variable({tag!r}, ...): the array has shape {tuple(tensor.shape)}, whose axis 1 is "
                f"{tensor.shape[1]}, but this domain has {n_t} timesteps. Context tensors are (B, T, ...), so "
                f"axis 1 must be {n_t} (one entry per step) or 1 (shared across steps). Insert the time axis "
                f"explicitly -- arr[:, None, ...] to share one field across all steps."
            )

        # Steady domain: T is 1 by definition, so there is exactly one thing axis 1 can be.
        return tensor[:, None, ...]

    def _rank3_axis1_is_nodes(self, tag, shape, n_t) -> bool:
        """Read axis 1 of a rank-3 tensor ``(B, a, k)``: its node axis (True) or its time axis (False).

        With one time window (every steady domain) the compiler hands the expression ``arr[0]`` of
        each sample's ``(a, k)`` -- axis 1 taken as time -- so a per-node ``(B, n, k)`` arrived as
        ``(B, k)``, the first node of each sample, and a DeepONet trained on it scored 1.00 relative
        error with nothing raised.

        ``a == 1`` is a time axis already: ``(B, 1, k)``, a per-sample parameter. Otherwise ``a`` is
        the node axis only if it is the node count of one of this domain's point sets and cannot also
        be the timestep count, or ``B`` (a nodes-first ``(n, B, k)`` looks the same). ``a == T`` with
        no such point set is the per-step layout, left as it is. Anything else is refused.
        """
        a = int(shape[1])
        if a == 1:
            return False
        transient = bool(getattr(self, "_is_time_dependent", False))
        b = self._effective_batch_count()
        counts = self._node_counts()
        is_nodes, is_steps = a in counts, transient and a == n_t
        if is_steps and not is_nodes:
            return False
        if is_nodes and not is_steps and not (b > 1 and a == b):
            return True

        if is_nodes and is_steps:
            why = f"{a} is both the timestep count and the node count of a point set of this domain"
        elif is_nodes:
            why = f"{a} is both the node count of a point set and the batch count B, so (n, B, k) looks the same"
        else:
            why = f"{a} is not 1, " + (f"not the timestep count {n_t}, " if transient else "")
            why += f"and not the node count of any point set of this domain {sorted(counts)}"
        per_step = f", or {(shape[0], n_t, 1, shape[2])} for one value per timestep" if transient else ""
        raise ValueError(
            f"domain.variable({tag!r}, ...): cannot tell what axis 1 of shape {tuple(shape)} holds -- {why}. "
            f"Context tensors are (B, T, ...), and rank 3 leaves no room for both a time and a node axis. "
            f"Write them out as (B, T, n, k): {(shape[0], 1) + tuple(shape[1:])} (arr[:, None, ...]) for one "
            f"value per node, or any other per-sample array{per_step}."
        )

    def _rank3_axis1_is_steps(self, shape, n_t) -> bool:
        """Axis 1 of a rank-3 ``(B, a, k)`` is the time axis of a per-step value: a time-dependent domain with
        ``a == T > 1`` (``a`` also a node count is refused by :meth:`_rank3_axis1_is_nodes` first)."""
        return bool(getattr(self, "_is_time_dependent", False)) and n_t > 1 and int(shape[1]) == n_t

    def _node_counts(self) -> set:
        """Node counts of this domain's point sets -- the ``n`` a per-node ``(B, n, k)`` tensor can carry.

        Read from the sampling pools (``(N, D)``, or ``(T, N, D)`` on a time grid) and from the point
        sets already sampled into the context (``(B, T, N, D)``). Tensor tags are data, not point sets.
        """
        pools = list((self.__dict__.get("_mesh_pool") or {}).values())
        for groups in (self.__dict__.get("_mesh_pool_groups") or {}).values():
            pools.extend(points for _, points in groups)
        pools.extend(
            arr
            for t, arr in self.context.items()
            if t not in self._param_tags and not t.startswith("__") and len(getattr(arr, "shape", ())) == 4
        )
        return {int(p.shape[-2]) for p in pools if len(getattr(p, "shape", ())) >= 2}

    def _effective_batch_count(self) -> int:
        """Infer the current batch size from metadata and existing batched context."""
        declared = int(getattr(self, "_batch_count", getattr(self, "total_samples", 1)))
        inferred = 1

        # Infer from already-batched context entries (skip shared time axis).
        for tag, data in self.context.items():
            if tag == "__time__" or not hasattr(data, "shape"):
                continue
            shape = data.shape
            if len(shape) >= 1:
                inferred = max(inferred, int(shape[0]))

        return max(1, declared, inferred)

    def _sampling_groups_for_tag(self, tag: str, for_normals: bool = False) -> List[Tuple[int, Any, Optional[np.ndarray]]]:
        """Return per-batch sampling sources for a tag as ``(count, points, normals)``.

        ``for_normals`` says the caller will index the points and the normals with the SAME indices,
        so the two must describe the same set. Left false, the point pool is returned whole.
        """
        point_groups = self._mesh_pool_groups.get(tag)
        normal_groups = self._normal_pool_groups.get(tag)

        if point_groups:
            groups: List[Tuple[int, Any, Optional[np.ndarray]]] = []
            for idx, (count, points) in enumerate(point_groups):
                normals = None
                if normal_groups and idx < len(normal_groups):
                    normals = normal_groups[idx][1]
                groups.append((count, points, normals))
            return groups

        points = self._mesh_pool[tag]
        normals = self.normals_by_tag.get(tag)
        if for_normals and normals is not None:
            # A tag's point pool is interior + boundary (see `_populate_mesh_pool_for_tag`) while its
            # normals are one per BOUNDARY point -- different sets, and the sampler draws indices from
            # the first to index the second. On a two-body mesh that was a pool of 89 against 16
            # normals, and `sample` raised IndexError.
            #
            # BOTH readings are legitimate: the same tag may be a volume region for one term and a
            # surface for its normals. So the pool is NOT narrowed in general -- only for a caller that
            # has said it will index the two together, which is the one place they must agree.
            #
            # A PSEUDO-TIME / transient pool is `(T, N, D)` and the normals stay `(N_boundary, D)`: the
            # sampler indexes the spatial axis of one with indices drawn from the other, so the two must
            # agree on that axis alone. Skipping the 3-D case (which this did) let the same IndexError
            # straight back in on any `domain(tau=...)` form -- found on a forming march, where a
            # region-scoped surface tag met a load path.
            reg = (getattr(self, "_boundary_regions", {}) or {}).get(tag)
            rp = None if reg is None else getattr(reg, "points", None)
            if rp is not None:
                _p = np.asarray(points)
                _rp = np.asarray(rp)
                _axis = 1 if _p.ndim >= 3 else 0  # the SPATIAL axis, whichever layout the pool is in
                if len(np.asarray(normals)) != _p.shape[_axis]:
                    points = np.broadcast_to(_rp, (_p.shape[0],) + _rp.shape) if _p.ndim >= 3 else _rp
        count = int(getattr(self, "_batch_count", getattr(self, "total_samples", 1))) if self.same_domain else 1
        return [(max(1, count), points, normals)]

    def draw_candidates(self, tag: str):
        """Return (points, normals_or_None) candidate pool for resampling.

        Collects all sampling groups so merged domains expose the full union
        of their node sets.  Time-dependent pools (T, N, D) are reduced to
        their spatial slice (N, D) since spatial coordinates are shared across
        timesteps.

        On a mesh-free domain the candidates are **generated fresh** from the geometry instead, so
        an adaptive strategy explores the whole region rather than reshuffling one frozen cloud.
        That matters most for the no-count default, which is a resampling strategy: drawing it from
        the reference pool would have made "redrawn every step" mean "redrawn from the same 4096
        points every step".
        """
        import re as _re

        import numpy as _np

        # `sample` dedups repeat draws into `interior_0`, `interior_1`, ...; strip that back to the
        # tag the geometry actually knows.
        base = tag if self._is_geometry_tag(tag) else _re.sub(r"_\d+$", "", tag)
        if self._is_geometry_tag(base):
            kind, name = self._geometry_tags[base]
            current = self.context.get(tag)
            n_now = int(_np.asarray(current).shape[2]) if current is not None else 100
            return self._draw_geometry_points(
                kind,
                name,
                self._tag_predicates.get(base),
                max(10 * n_now, 1000),
                self._geometry_sample_rng(),
                kind == "boundary",
            )

        if tag not in self._mesh_pool:
            return None, None
        groups = self._sampling_groups_for_tag(tag, for_normals=True)
        all_pts, all_nrm = [], []
        has_normals = False
        for _, grp_pts, grp_nrm in groups:
            p = _np.asarray(grp_pts)
            if p.ndim == 3:  # (T, N, D) — time-dep: extract spatial slice
                p = p[0]
            all_pts.append(p)
            if grp_nrm is not None:
                n = _np.asarray(grp_nrm)
                if n.ndim == 3:
                    n = n[0]
                all_nrm.append(n)
                has_normals = True
            else:
                all_nrm.append(None)
        pts = _np.concatenate(all_pts, axis=0) if len(all_pts) > 1 else all_pts[0].copy()
        if has_normals and all(n is not None for n in all_nrm):
            nrm = _np.concatenate(all_nrm, axis=0)
        else:
            nrm = None
        return pts, nrm

    def __add__(self, other: "domain") -> "domain":
        """Merge another domain into this one (stacks along batch dimension).

        For time-dependent problems, ``_mesh_pool`` entries have shape
        ``(T, N, D_spatial)`` and do **not** get stacked (they represent the
        same spatial mesh).  ``context`` entries are concatenated along the
        batch axis (axis 0).  ``"__time__"`` is shared and not stacked.
        """
        self_groups = {
            tag: [(count, points) for count, points, _ in self._sampling_groups_for_tag(tag)]
            for tag in self._mesh_pool.keys()
        }
        other_groups = {
            tag: [(count, points) for count, points, _ in other._sampling_groups_for_tag(tag)]
            for tag in other._mesh_pool.keys()
        }
        self_normal_groups = {
            tag: [
                (count, normals)
                for count, _, normals in self._sampling_groups_for_tag(tag, for_normals=True)
                if normals is not None
            ]
            for tag in self._mesh_pool.keys()
        }
        other_normal_groups = {
            tag: [
                (count, normals)
                for count, _, normals in other._sampling_groups_for_tag(tag, for_normals=True)
                if normals is not None
            ]
            for tag in other._mesh_pool.keys()
        }

        for tag, points in other._mesh_pool.items():
            if tag not in self._mesh_pool:
                self._mesh_pool[tag] = points
            # else: keep self's mesh pool (same mesh)

        for tag in set(self_groups) | set(other_groups):
            merged_groups = list(self_groups.get(tag, [])) + list(other_groups.get(tag, []))
            if merged_groups:
                self._mesh_pool_groups[tag] = merged_groups

        for tag in set(self_normal_groups) | set(other_normal_groups):
            merged_groups = list(self_normal_groups.get(tag, [])) + list(other_normal_groups.get(tag, []))
            if merged_groups:
                self._normal_pool_groups[tag] = merged_groups

        for tag, data in other.context.items():
            if tag == "__time__":
                # Time array is shared, not batched
                self.context[tag] = data
                continue
            if tag in self.context:
                self.context[tag] = np.concatenate([self.context[tag], data], axis=0)
            else:
                self.context[tag] = data

        if not hasattr(self, "_parameter_list"):
            self._parameter_list = {k: [v] for k, v in self.parameters.items()}
        for name, value in other.parameters.items():
            if name in self._parameter_list:
                self._parameter_list[name].append(value)
            else:
                self._parameter_list[name] = [value]

        for name, values in self._parameter_list.items():
            self.parameters[name] = np.array(values, dtype=default_np_float_dtype())

        # Keep batch metadata consistent after domain stacking.
        self_batch = int(getattr(self, "_batch_count", getattr(self, "total_samples", 1)))
        other_batch = int(getattr(other, "_batch_count", getattr(other, "total_samples", 1)))
        self._batch_count = max(1, self_batch) + max(1, other_batch)
        self.total_samples = self._batch_count
        self.same_domain = False

        # Track sub-domain metadata for FD / mesh-connectivity routing.
        self._sub_domains.append(
            {
                "mesh_connectivity": other.mesh_connectivity,
                "batch_count": max(1, other_batch),
            }
        )

        # Build batch → domain index map: 0 = primary, 1 = first sub, …
        primary_count = max(1, self_batch)
        parts = [np.full(primary_count, 0, dtype=int)]
        for i, sd in enumerate(self._sub_domains):
            parts.append(np.full(sd["batch_count"], i + 1, dtype=int))
        self._batch_domain_map = np.concatenate(parts)

        return self

    # FEM/ variational interface

    @property
    def mesh(self):
        """The meshio mesh, or ``None`` if this domain has none and never will.

        A domain built from an analytic :class:`jno.shape` plan starts **mesh-free**: it can be
        tagged and sampled from the geometry itself, which is all a PINN needs, and gmsh is never
        run. Reading this property is what *asks* for a mesh, so the first read builds it and says
        so in one ``INFO`` line naming what asked. Code inside ``jno.domain`` that only wants to
        know whether a mesh already exists reads ``self._mesh`` instead, so tagging and sampling
        never trigger a build by accident.
        """
        if self.__dict__.get("_mesh") is None and self.__dict__.get("_lazy_plan") is not None:
            self._build_deferred_mesh()
        return self.__dict__.get("_mesh")

    @mesh.setter
    def mesh(self, value):
        self.__dict__["_mesh"] = value

    def _needs_mesh_now(self) -> bool:
        """True when a mesh-derived attribute is being read and the mesh is still deferred.

        The guard matters because the build itself writes these attributes: without it, populating
        `normals_by_tag` inside `_apply_mesh` would re-enter the build that is already running.
        """
        return self.__dict__.get("_lazy_plan") is not None and not self.__dict__.get("_building_mesh", False)

    @property
    def points(self):
        """The mesh's node coordinates. Asking for them is asking for a mesh, so a mesh-free
        domain builds one here rather than reporting that it has no attribute."""
        if "_points" not in self.__dict__ and self._needs_mesh_now():
            self._build_deferred_mesh()
        if "_points" not in self.__dict__:
            raise AttributeError("'domain' object has no attribute 'points'")
        return self.__dict__["_points"]

    @points.setter
    def points(self, value):
        self.__dict__["_points"] = value

    @property
    def normals_by_tag(self):
        """Per-tag outward normals at the mesh nodes.

        Mesh-derived throughout jNO, so reading it is a mesh request: returning the empty dict a
        mesh-free domain happens to hold would make every consumer see "this tag has no normals"
        and carry on. Mesh-free *sampling* does not come through here -- `variable(normals=True)`
        computes its normals analytically, per draw, in `_draw_geometry_points`.
        """
        if self._needs_mesh_now():
            self._build_deferred_mesh()
        return self.__dict__.setdefault("_normals_by_tag", {})

    @normals_by_tag.setter
    def normals_by_tag(self, value):
        self.__dict__["_normals_by_tag"] = value

    @property
    def tag_indices(self):
        """Mesh-node indices per tag — mesh-derived, so reading it asks for the mesh."""
        if self._needs_mesh_now():
            self._build_deferred_mesh()
        return self.__dict__.setdefault("_tag_indices", {})

    @tag_indices.setter
    def tag_indices(self, value):
        self.__dict__["_tag_indices"] = value

    @property
    def mesh_connectivity(self):
        """Cells, nodal measures and boundary indices — the mesh, in the form the numerics read.

        `jno.fdm`, the integration operators and every ``.integrate()`` path go through this rather
        than through `.mesh`, so it has to be a mesh request in its own right. Handing back the
        ``None`` a mesh-free domain holds turned into ``'NoneType' object is not subscriptable`` deep
        inside a finite-difference helper, which says nothing about the actual cause.
        """
        if self.__dict__.get("_mesh_connectivity") is None and self._needs_mesh_now():
            self._build_deferred_mesh()
        return self.__dict__.get("_mesh_connectivity")

    @mesh_connectivity.setter
    def mesh_connectivity(self, value):
        self.__dict__["_mesh_connectivity"] = value

    def _build_deferred_mesh(self):
        """Run the meshing :attr:`mesh` deferred, once, and report what triggered it."""
        plan = self.__dict__.pop("_lazy_plan", None)  # popped first: _apply_mesh reads .mesh back
        if plan is None:
            return
        self.__dict__["_building_mesh"] = True
        try:
            self.log.info(f"{_mesh_request_origin()} needs a mesh; this domain was mesh-free — building it now.")
            self._generate_mesh(plan, getattr(self, "_algorithm", 6))
            self._apply_mesh(self.__dict__.get("_mesh"))
        finally:
            self.__dict__["_building_mesh"] = False
        self._register_shape_stretch(plan)
        # A region's predicate stood in for its cells only while there were none; the mesh now has
        # them as a cell set, as an eagerly meshed domain does. Replaying it as a tag would also give
        # the region a boundary node set, and `jno.fem` would read `u(region) - g` as a surface term.
        for name in self.__dict__.pop("_region_tag_predicates", ()):
            self._tag_predicates.pop(name, None)
        # Tags declared while mesh-free carry only their predicate; the mesh-derived half (node
        # pool, boundary region, normals) has had nothing to be derived from until now. Replay them,
        # or a `u(tag) - g` essential condition on such a tag would be read as a whole-domain
        # residual -- silently, since the boundary region simply would not be there.
        for name, where in list(self._tag_predicates.items()):
            self._materialize_tag_pool(name, where)
            self._register_tag_boundary_region(name, where, getattr(self, "_tag_regions", {}).get(name))
        if self._is_time_dependent and self.time is not None:
            self._add_time_dimension(self.time[0], self.time[1], self.time[2])

    @property
    def built_mesh(self) -> "meshio.Mesh":
        """The constructed mesh, guaranteed non-``None``.

        Use this instead of ``.mesh`` when reading mesh data (``.points``,
        ``.cells_dict``): ``.mesh`` is ``meshio.Mesh | None`` until a mesh is
        built/loaded, so a type checker flags member access on it. This accessor
        asserts the mesh exists and returns it, clearing that noise. Raises
        ``RuntimeError`` if called before ``build_mesh()`` (or a mesh load).
        """
        if self.mesh is None:
            raise RuntimeError("Mesh has not been built — call build_mesh() (or load a mesh) first.")
        return self.mesh

    @property
    def _domain_mesh_connectivities(self) -> List:
        """Return mesh connectivities for the primary and all sub-domains."""
        mcs = [self.mesh_connectivity]
        for sd in self._sub_domains:
            mcs.append(sd["mesh_connectivity"])
        return mcs

    @property
    def grid(self):
        """The regular-lattice descriptor of a :meth:`jno.shape.structured` domain, else ``None``.

        ``{"shape": (Nx, Ny[, Nz]), "spacing": (hx, hy[, hz]), "origin": (x0, y0[, z0])}`` with
        ``shape`` in **nodes** (one more per axis than the cell count passed to ``structured(n=...)``).
        Nodes are stored in C order — ``idx = ((i·Ny + j)·Nz + k)`` — so a nodal field reshapes
        straight to ``grid["shape"]``::

            d = jno.shape.rect(0, 0, 1, 1).structured(n=63).domain()
            u.reshape(d.grid["shape"])          # (64, 64)

        This is also the key ``jno.fdm`` reads to take its assembly-free stencil path.
        """
        return dict(self._structured_grid) if getattr(self, "_structured_grid", None) else None

    def _estimate_boundary_tol(self, pts: np.ndarray) -> float:
        pts = np.asarray(pts)
        if pts.size == 0:
            return 1e-8
        bbox_min = np.min(pts, axis=0)
        bbox_max = np.max(pts, axis=0)
        diag = float(np.linalg.norm(bbox_max - bbox_min))
        return max(1e-8, 1e-10 * max(diag, 1.0))

    def boundary_tags(self):
        """Return the available boundary tag names on the mesh.

        Returns:
            list[str]: Registered boundary tags that can be used for Dirichlet or Neumann conditions.
        """
        return sorted(self._boundary_registry.keys())

    def interface_tags(self, *regions: str):
        """Internal material-interface tags from a :meth:`shape.regions` domain.

        With no arguments, every interface tag (``"a|b"``) — facet regions between two materials, on
        which you can impose a coupling or flux condition. They are deliberately *not* part of
        :meth:`boundary_tags`, which is the outer boundary only.

        Given **two region names**, the two *sides* of that interface, in the order asked::

            lo, hi = d.interface_tags("substrate", "coating")   # ("...substrate", "...coating")
            a, b = d.variable(lo, split=True), d.variable(hi, split=True)
            fem = jno.fem([..., T(a[0], a[1]) - T(b[0], b[1])])   # glue the two bodies

        A ``conforming=False`` domain meshes each region separately, so the shared surface exists
        **twice** — once per body, spatially coincident, with different node layouts. No ``domain.tag``
        predicate can separate them (they occupy the same points), which is why the emitter names them
        ``"a|b.a"`` / ``"a|b.b"`` and why they are reached through their region names rather than
        geometrically. Returning them in the order asked means the caller chooses which side a tie
        eliminates, rather than inferring it from alphabetical order.

        **Order matters, and there is a right answer.** In ``u(A) - u(B)`` the first region is the
        **secondary**: its interface DOFs are eliminated in favour of an interpolation from the main. So
        the secondary must be the more finely meshed side, or the fine mesh's resolution at the interface
        is discarded. Measured on a coating/substrate tie with 81 nodes against 10::

            secondary = the 81-node side  ->  interface value exact       (0.00% error)
            secondary = the 10-node side  ->  interface value off by 10.62%

        Nothing detects this today, and the wrong choice produces a plausible number rather than an
        error -- so pass the finer region first.
        """
        # An interface is the mesher's shared conforming facet, so asking for one is asking for the
        # mesh — the same contract `.mesh` and `.points` keep. A deferred multi-region domain serves
        # its region INTERIORS analytically, but it cannot name their interfaces until they exist.
        if self._needs_mesh_now():
            self._build_deferred_mesh()
        registry = getattr(self, "_interface_registry", {}) or {}
        if not regions:
            return sorted(registry)
        if len(regions) != 2:
            raise TypeError(f"domain.interface_tags: pass no regions, or exactly two; got {len(regions)}.")

        pair = "|".join(sorted(str(r) for r in regions))
        sides = {t.rpartition(".")[2]: t for t in registry if t.rpartition(".")[0] == pair}
        if not sides:
            if pair in registry:
                raise ValueError(
                    f"domain.interface_tags({regions[0]!r}, {regions[1]!r}): this is a CONFORMING "
                    f"interface, so the two regions share one surface ({pair!r}) and there are no "
                    "separate sides to tie. Build the domain with shape.regions(..., conforming=False) "
                    "to mesh each body independently."
                )
            known = sorted({t.rpartition(".")[0] or t for t in registry})
            raise ValueError(
                f"domain.interface_tags: no interface between {regions[0]!r} and {regions[1]!r}. "
                f"Known interfaces: {known}. Two regions only share one when they touch."
            )
        missing = [r for r in regions if str(r) not in sides]
        if missing:
            raise ValueError(
                f"domain.interface_tags: {pair!r} has sides {sorted(sides)}, which does not include "
                f"{missing}. Pass the two region names that form the interface."
            )
        return tuple(sides[str(r)] for r in regions)

    def dirichlet(self, tags, values=None):
        """Create a symbolic Dirichlet boundary-condition descriptor.

        Args:
            tags (str | list[str]): Boundary tag or tags where the condition is applied.
            values (callable | list[callable] | dict[int, callable] | None, optional): Prescribed boundary
                values. ``None`` gives a homogeneous condition.

        Returns:
            object: Boundary-condition descriptor for use with ``init_fem_native(..., bcs=...)``.
        """
        try:
            from ..utils.solver.fem_route import dirichlet as _dirichlet_bc
        except ImportError as e:
            raise ImportError(
                "FEM support is not available. Install the FEM/dev extras to use domain.dirichlet(...) and init_fem_native(...)."
            ) from e
        return _dirichlet_bc(tags, values)

    def neumann(self, tags):
        """Create a symbolic Neumann boundary-condition descriptor.

        Args:
            tags (str | list[str]): Boundary tag or tags where the condition is active.

        Returns:
            object: Boundary-condition descriptor for use with ``init_fem_native(..., bcs=...)``.
        """
        try:
            from ..utils.solver.fem_route import neumann as _neumann_bc
        except ImportError as e:
            raise ImportError(
                "FEM support is not available. Install the FEM/dev extras to use domain.neumann(...) and init_fem_native(...)."
            ) from e
        return _neumann_bc(tags)

    def periodic(self, *pairs):
        """Create a periodic boundary-condition descriptor.

        Example::

            domain.init_fem_native(
                bcs=[domain.periodic(("left", "right"), ("bottom", "top"))],
            )
        """
        try:
            from ..utils.solver.fem_route import periodic as _periodic_bc
        except ImportError as e:
            raise ImportError(
                "FEM support is not available. Install the FEM/dev extras to use domain.periodic(...) and init_fem_native(...)."
            ) from e
        return _periodic_bc(*pairs)

    def _build_dirichlet_bc_info(self, dirichlet_tags, dirichlet_value_fns=None, vec: int = 1):
        """Build JAX-FEM Dirichlet boundary data from tagged user input.

        Args:
            dirichlet_tags (list[str]): Boundary tags with Dirichlet constraints.
            dirichlet_value_fns (dict | None, optional): Mapping from tag to value function definition.
            vec (int, default=1): Number of field components.

        Returns:
            list: JAX-FEM ``dirichlet_bc_info`` in the form ``[location_fns, vec_ids, value_fns]``.
        """
        if dirichlet_value_fns is None:
            dirichlet_value_fns = {}

        loc_fns = []
        vec_ids = []
        val_fns = []

        def zero_fn(p):
            return 0.0

        for tag in dirichlet_tags:
            loc_fn = self._make_tag_location_fn(tag)
            if loc_fn is None:
                self.log.warning(f"Dirichlet tag '{tag}' not found in mesh tags. Skipping.")
                continue

            spec = dirichlet_value_fns.get(tag, None)

            # Case 1: no user-specified BC -> zero on all components
            if spec is None:
                for c in range(vec):
                    loc_fns.append(loc_fn)
                    vec_ids.append(c)
                    val_fns.append(zero_fn)
                continue

            # Case 2: scalar callable -> apply only to component 0
            # (keeps old scalar behaviour unchanged)
            if callable(spec):
                loc_fns.append(loc_fn)
                vec_ids.append(0)
                val_fns.append(spec)
                continue

            # Case 3: list/tuple of callables, one per component
            if isinstance(spec, (list, tuple)):
                if len(spec) != vec:
                    raise ValueError(f"Dirichlet BC for tag '{tag}' has {len(spec)} component functions, but vec={vec}.")
                for c, fn in enumerate(spec):
                    if not callable(fn):
                        raise TypeError(f"Dirichlet BC entry for tag '{tag}', component {c} is not callable.")
                    loc_fns.append(loc_fn)
                    vec_ids.append(c)
                    val_fns.append(fn)
                continue

            # Case 4: dict {component_id: callable}
            if isinstance(spec, dict):
                for c in sorted(spec.keys()):
                    fn = spec[c]
                    if not callable(fn):
                        raise TypeError(f"Dirichlet BC entry for tag '{tag}', component {c} is not callable.")
                    loc_fns.append(loc_fn)
                    vec_ids.append(int(c))
                    val_fns.append(fn)
                continue

            raise TypeError(f"Unsupported Dirichlet BC specification for tag '{tag}': {type(spec).__name__}")

        if len(loc_fns) == 0:
            return [[lambda p: False], [0], [lambda p: 0.0]]

        return [loc_fns, vec_ids, val_fns]

    def variational_symbols(
        self, value_shape=(), names=("u", "phi"), order=1, complex=False, space="Lagrange", symmetric=False, region=None
    ):
        """Return generic variational symbols.

        ``order`` is the element polynomial degree for this field (1 = P1, 2 = P2).
        It is per-field (mixed methods like Taylor-Hood use different orders for
        different fields); the domain mesh stays linear and the FEM assembly mesh is
        promoted as needed.

        Args:
            value_shape (tuple, default=()): Shape of the field value at one spatial point: ()    -> scalar
                (2,)  -> 2D vector (3,)  -> 3D vector
            names (tuple[str, str]): Names of the trial and test symbols.
            symmetric (bool, default=False): For a square matrix field ``value_shape=(n, n)``: store only
                the upper triangle, ``n(n+1)/2`` values per node (``xx, xy, yy`` in 2-D). The symbol still
                behaves as the full ``n x n`` matrix in every expression, and its test function is the
                symmetric one.
            region (str | None, default=None): The named region (a ``shape`` part, a mesh-file volume) the
                field lives on. Every DOF on a node outside it is held at 0 -- an identity row with no
                off-diagonal entry, so the factorisation is the region's own -- while the nodes on the
                region's boundary stay free and take the problem's conditions there. For a field governed
                on one part of a multi-material domain: the velocity and pressure of a fluid inside a
                solid body whose temperature lives everywhere. ``p.pin()`` on such a field gauges at a vertex
                of the region. Not for ``space`` other than ``"Lagrange"``.

        Returns:
            (trial, test): Symbolic variational placeholders carrying shape metadata.

        Example::

            Scalar Poisson:
                u, phi = domain.fem_symbols()

            2D vector elasticity:
                u, v = domain.fem_symbols(value_shape=(2,))

            3D vector elasticity:
                u, v = domain.fem_symbols(value_shape=(3,))
        """
        # Asking for variational symbols IS asking for a finite-element space, and that space is
        # defined on a mesh. Build it here, at the point the intent is unambiguous, rather than
        # letting a mesh-free `variable(tag)` hand back a one-point Monte-Carlo draw that `jno.fem`
        # then cannot resolve to a boundary region.
        if self.__dict__.get("_lazy_plan") is not None:
            _ = self.mesh
        trial_name, test_name = names
        if symmetric and space != "Lagrange":
            raise NotImplementedError(f"symmetric=True is wired for nodal Lagrange fields only, not space={space!r}.")
        if symmetric and complex:
            raise NotImplementedError("symmetric=True is not wired for a complex field; declare it real, or full.")
        if region is not None and space != "Lagrange":
            raise NotImplementedError(
                f"region={region!r} is wired for nodal Lagrange fields only, not space={space!r}: the DOFs held at 0 "
                "outside the region are picked per node."
            )
        if complex:
            # A complex field is carried as TWO real fields (re, im) — the FEM-friendly
            # representation. The user writes the weak form with ordinary complex algebra
            # (`*` is the complex product, `1j`, `.conj`, `.real`/`.imag`); `jno.fem`
            # lowers `weak.real` onto the coupled (multifield) real system it already
            # assembles. Re-trial pairs with re-test, im-trial with im-test.
            from ..trace.views import ComplexPair

            re_tr = TrialFunction(name=f"{trial_name}_re", value_shape=value_shape, order=order, space=space)
            im_tr = TrialFunction(name=f"{trial_name}_im", value_shape=value_shape, order=order, space=space)
            re_te = TestFunction(name=f"{test_name}_re", value_shape=value_shape, order=order, space=space)
            im_te = TestFunction(name=f"{test_name}_im", value_shape=value_shape, order=order, space=space)
            re_te.field_key = re_tr.field_key
            im_te.field_key = im_tr.field_key
            re_tr._test, im_tr._test = re_te, im_te  # so `u.test()` returns this very pair
            for _s in (re_tr, im_tr, re_te, im_te):
                _s._domain = self
                _s.field_region = region
                # Mark these as members of a complex (re, im) pair. The real-equivalent weak form
                # couples re/im test functions within a single additive term, which the native
                # assembler's one-test-field-per-term classifier rejects; jno.fem routes any form
                # touching a complex field to the real-equivalent block path.
                _s._complex_field_member = True
            return (ComplexPair(re_tr, im_tr), ComplexPair(re_te, im_te))
        trial = TrialFunction(name=trial_name, value_shape=value_shape, order=order, space=space, symmetric=symmetric)
        test = TestFunction(name=test_name, value_shape=value_shape, order=order, space=space, symmetric=symmetric)
        test.field_key = trial.field_key  # one field per fem_symbols() call (pairs u<->phi)
        trial._test = test  # so `u.test()` returns this very test function
        # Carry the owning domain so a consumer can recover the mesh / FE space from a
        # symbol alone -- e.g. jno.np.parameter(phi) sizing a field parameter to the
        # space (mirrors how Variable carries its _domain).
        trial._domain = self
        test._domain = self
        trial.field_region = test.field_region = region  # the field's DOFs outside it are held at 0 (fem_native)
        self.__dict__.setdefault("_field_names", set()).add(str(trial_name))  # for telling laws of fields apart
        return (trial, test)

    def fem_symbols(
        self, value_shape=(), names=("u", "phi"), order=1, complex=False, space="Lagrange", symmetric=False, region=None
    ):
        """Backward-compatible alias for variational_symbols().

        ``space`` selects the element family: ``"Lagrange"`` (default, nodal) or a non-nodal
        family — ``"N1E"`` (H(curl) Nédélec, first kind), ``"N2E"`` (H(curl), second kind: full
        P_k), ``"RT"`` (H(div) Raviart-Thomas), ``"P0"`` / ``"DG"`` (discontinuous P_0 / P_k),
        all on triangles and tetrahedra; ``"Hermite"`` (C0 value+gradient), ``"Argyris"`` (C1
        conforming biharmonic) or ``"Morley"`` (non-conforming biharmonic, cheap: 6 DOF) on
        triangles. Non-nodal families assemble through the native push-forward engine.

        ``order`` is the polynomial degree. For N1E / N2E / RT it is the basix degree: ``order=1``
        is the lowest order (N1E_1 = "Whitney edges", 6 DOFs on a tet), ``order=k`` converges at
        rate ``k`` in the energy norm, with edge, face and interior DOFs oriented per cell by basix's
        own DOF transformations. ``DG`` takes ``order >= 0``; the C0/C1 plate families have a fixed
        order and refuse another. A Lagrange field mixed with a non-nodal one (the A-V pair) may
        carry any order too.

        Example::

            Scalar:
                u, phi = domain.fem_symbols()

            Vector:
                u, v = domain.fem_symbols(value_shape=(2,))

            Mixed order (Taylor-Hood: P2 velocity, P1 pressure):
                u, v = domain.fem_symbols(value_shape=(2,), names=("u", "v"), order=2)
                p, q = domain.fem_symbols(names=("p", "q"))  # order=1

            Complex field (e.g. time-harmonic Maxwell / Helmholtz) — one symbol that is a
            genuine complex trial/test (carried as two coupled real fields under the hood):
                E, v = domain.fem_symbols(value_shape=(2,), complex=True)
                weak = curl(E) * curl(v) - k2 * E.dot(v) - J.dot(v)   # `*` = complex product
                fem  = jno.fem([weak.real, *bcs])                     # lowers to the real coupled solve
        """
        return self.variational_symbols(
            value_shape=value_shape,
            names=names,
            order=order,
            complex=complex,
            space=space,
            symmetric=symmetric,
            region=region,
        )

    def test_function(self, value_shape=(), name="phi", order=1):
        """Return only the weak-form test function.

        Intended for NN-first weak VPINN authoring:
            phi = domain.test_function()
            u   = net(...)
            weak = ...
        """
        return TestFunction(name=name, value_shape=value_shape, order=order)

    def trial_function(self, value_shape=(), name="u", order=1):
        """Advanced helper for explicit FEM-only authoring."""
        return TrialFunction(name=name, value_shape=value_shape, order=order)

    def peec_symbols(self, names=("i", "v")):
        """The two terminal symbols a partial-element circuit is written on: ``(i, v)``.

        ``v`` is a terminal POTENTIAL and ``i`` a terminal CURRENT, and a port is one relation on one
        of them::

            i, v = d.peec_symbols()
            p, n = d.variable("DC+", split=True)[:3], d.variable("DC-", split=True)[:3]
            emag = jno.peec([v(*p) - v(*n) - 1.0, i(*n) - 0.0], freq=1e6)

        They are ordinary trial functions -- the asymmetry is in what each MEANS to
        :func:`jno.peec`, not in the objects -- so the constraint reads like the circuit relation it
        is, and the region binding carries which terminal it applies to.
        """
        if len(names) != 2:
            raise ValueError(f"domain.peec_symbols: expected two names, (current, potential); got {names!r}.")
        return self.trial_function(name=names[0]), self.trial_function(name=names[1])

    @property
    def unknown(self) -> "_UnknownNamespace":
        """The field you solve for — the same object for ``jno.fem``, ``jno.fdm`` and a PINN residual.

        ``d.unknown(value_shape=(), name="u", order=1, space="Lagrange", complex=False, symmetric=False)``,
        or by shape::

            u = d.unknown.scalar()                          # = d.unknown()
            U = d.unknown.vector(2, order=2)                # = d.unknown(value_shape=(2,), order=2)
            S = d.unknown.matrix(2, 2, symmetric=True)      # 3 stored values per node, a 2x2 in expressions

        In ``jno.fem`` the unknown is the trial function and ``u.test()`` its test function (same space,
        shape, order and symmetry), so the pair cannot be mismatched::

            u = d.unknown(); v = u.test()
            jno.fem([inner(grad(u), grad(v)) - f * v, u(xb, yb) - 0.0]).solve()

        ``region="fluid"`` makes it live on that named region only: its DOFs outside are held at 0 (identity
        rows, no fill-in), the region's boundary nodes stay free (see :meth:`variational_symbols`). A
        region unknown is FEM-only.

        ``constant=True`` makes it ONE value (vector, matrix) over the whole domain, solved for with the
        fields: ``U = d.unknown.scalar(constant=True)``; ``u(xr, yr) - U`` ties a field to it on a region
        exactly, ``U - g`` pins it, and a weak term carrying ``U.test()`` is an integral row (``jno.fem`` only).

        For ``jno.fdm`` it is a *valued* P1 nodal field whose DOFs are the unknown, so it supports
        strong-form derivatives (``ui.xx``); that needs ``order=1``, a nodal (``"Lagrange"``) space, a real
        field and full storage. Any other combination is an FEM-only unknown, and ``jno.fdm`` refuses it.
        """
        return _UnknownNamespace(self)

    def _make_unknown(
        self,
        value_shape=(),
        name="u",
        order=1,
        space="Lagrange",
        complex=False,
        symmetric=False,
        constant=False,
        region=None,
    ) -> "Unknown":
        """Build an unknown -- see :attr:`unknown`."""
        from .._spectral.domain import is_spectral_space, make_spectral_unknown

        if is_spectral_space(space):
            # a spectral trial space: its nodes come from the basis, so no mesh is built
            return make_spectral_unknown(
                self,
                value_shape,
                name,
                order,
                space,
                complex=complex,
                symmetric=symmetric,
                constant=constant,
                region=region,
            )
        if self.__dict__.get("_lazy_plan") is not None:
            _ = self.mesh
        if constant and region is not None:
            raise ValueError(
                f"domain.unknown(..., constant=True, region={region!r}): a constant is one value over the whole "
                "domain and has no nodes to restrict; drop region=."
            )
        if constant:
            # ONE value (vector, matrix) over the whole domain, solved for with the fields. It has no element,
            # so `order`/`space` do not apply; it is an FEM unknown (jno.fdm has no global unknowns).
            if complex or str(space) != "Lagrange" or int(order) != 1:
                raise NotImplementedError(
                    "domain.unknown(..., constant=True) is one real value over the domain; it takes no order=, "
                    "space= or complex=."
                )
            trial = TrialFunction(name=name, value_shape=value_shape, symmetric=symmetric, constant=True)
            trial._domain = self
            trial._fem_only_unknown = True
            trial.test()  # pair it now, so `U.test()` is one stable symbol
            return trial
        trial, _test = self.variational_symbols(
            value_shape=value_shape,
            names=(name, f"v_{name}"),
            order=order,
            complex=complex,
            space=space,
            symmetric=symmetric,
            region=region,
        )
        nodal_p1 = int(order) == 1 and region is None and str(space) == "Lagrange" and not complex and not symmetric
        if not nodal_p1:
            # FEM-only: there is no valued P1 nodal field behind it. Mark it so jno.fdm can say why it
            # cannot solve for it, instead of reporting that it found no unknown at all.
            for part in (trial.real, trial.imag) if complex else (trial,):
                part._fem_only_unknown = True
            return trial
        from ..architectures.models import parameter

        u = parameter(trial)  # a valued P1 nodal field sized to this mesh (jno.fdm solves for its values)
        # In jno.fem the same object IS the trial function: the assembler lowers it onto this symbol.
        u.model._unknown_symbol = trial
        return u

    def _register_variational_sample(
        self,
        sample_tag: str,
        support: str,
        region_id: str,
        context_tag: str | None = None,
    ):
        """Register one sampled quadrature/surface tag as a variational region.

        Args:
            sample_tag (str): User-facing / variable-facing tag used in domain.variable(...) e.g.
                "fem_gauss", "gauss_right", "gauss_wall_3"
            support (str): "volume" or "boundary"
            region_id (str): Geometry-level region id, e.g. "volume", "right", "wall_3", ...
            context_tag (str | None): Internal context key if different from sample_tag.
        """
        if not hasattr(self, "_variational_sampling_registry"):
            self._variational_sampling_registry = {}

        self._variational_sampling_registry[sample_tag] = {
            "support": support,
            "region_id": region_id,
            "context_tag": context_tag if context_tag is not None else sample_tag,
        }

    def point_region(self, name: str, xy) -> "domain":
        """Register a single-node boundary region at the mesh vertex nearest ``xy``.

        Unlike :meth:`region` (which selects whole boundary *segments*), this pins
        one mesh vertex so a Dirichlet term such as ``p(domain.variable(name)) - 0``
        constrains exactly that node. The canonical use is fixing the pressure
        null space of a pure-Dirichlet Stokes problem so the saddle system is
        non-singular and solvable directly (no ``lstsq``/zero-mean workaround).

        Args:
            name (str): Tag for the pinned node; usable in :meth:`variable` and as a Dirichlet region in
                :func:`jno.fem`.
            xy (array-like): Target coordinates; the nearest mesh vertex is pinned (vertices are shared by
                P1 and P2 fields, so the pin lands on a node of either).
        """
        if self.mesh is None:
            raise ValueError("Mesh must be loaded before registering a point region.")
        pts = np.asarray(self.mesh.points)[:, : self.dimension]
        target = np.asarray(xy, dtype=float).reshape(-1)[: self.dimension]
        nid = int(((pts - target) ** 2).sum(axis=1).argmin())
        return self._register_node_region(name, pts[nid : nid + 1].copy())

    def _register_node_region(self, name: str, coord) -> "domain":
        """Register the mesh nodes at ``coord`` (``(k, D)``, exact node coordinates) as the boundary
        region ``name``: what `point_region` does for one node, and what a named gmsh physical point
        of a loaded file becomes."""
        from .boundary_region import BoundaryRegion

        pts = np.asarray(self.mesh.points)[:, : self.dimension]
        coord = np.asarray(coord, dtype=float)[:, : self.dimension]
        bbox = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
        tol = 1e-6 * bbox if bbox > 0 else 1e-7
        # Time-dependent domains store pools as (n_time, n_pts, D); broadcast the pin node
        # across the time slices so domain.variable(name) samples it like any other region.
        interior_pool = self._mesh_pool.get("interior")
        if interior_pool is not None and np.asarray(interior_pool).ndim == 3:
            n_time = int(np.asarray(interior_pool).shape[0])
            self._mesh_pool[name] = np.broadcast_to(coord, (n_time,) + coord.shape).copy()  # (n_time, 1, D)
        else:
            self._mesh_pool[name] = coord
        self._boundary_regions[name] = BoundaryRegion(
            tag=name, dim=self.dimension, points=coord, edges=None, triangles=None, tol=tol
        )
        self._register_variational_sample(sample_tag=name, support="boundary", region_id=name, context_tag=name)
        return self

    def init_fem_native(self, *, element_type: str = "TRI3", quad_degree: int = 2, bcs=None, vec: int = 1) -> "domain":
        """FEM-context init for the VPINN / grouped-weak-form path.

        Populates ``self.fem_context`` (the quadrature/shape-function/boundary tensors the
        grouped-weak-form evaluator reads), seeds the volume + per-Neumann-tag quadrature pools, and
        registers the variational samples, building the tensors from the native Lagrange element +
        facet machinery (P1/P2 nodal bases, affine geometry).
        """
        import numpy as onp

        from ..utils.solver.fem_native import build_native_fem_context
        from ..utils.solver.fem_route import expand_bcs

        if self.mesh is None:
            raise ValueError("Mesh must be loaded before initializing FEM context.")
        self._variational_initialized = True
        self._variational_sampling_registry = {}

        dirichlet_tags, dirichlet_value_fns, neumann_tags, _periodic = expand_bcs(bcs or [], vec=vec)

        # Dirichlet node ids: P1 geometry nodes matching each Dirichlet tag's location predicate.
        pts = onp.asarray(self.mesh.points)[:, : self.dimension]
        dirichlet_node_ids: List[int] = []
        for tag in dirichlet_tags:
            loc_fn = self._make_tag_location_fn(tag)
            if loc_fn is None:
                continue
            for i, p in enumerate(pts):
                try:
                    inside = bool(loc_fn(p))
                except Exception:
                    inside = False
                if inside:
                    dirichlet_node_ids.append(i)

        fem_context, vol_quad, surf_quad_by_tag, surf_normals_by_tag = build_native_fem_context(
            self,
            element_type=element_type,
            quad_degree=quad_degree,
            vec=vec,
            neumann_tags=list(neumann_tags),
            dirichlet_node_ids=dirichlet_node_ids,
        )

        self._fem_backend = "native"
        self._fem_element_type = element_type
        self._fem_quad_degree = quad_degree
        self._fem_default_vec = vec
        self._fem_solver_enabled = True
        self.fem_context = fem_context

        # Volume quadrature sampling (mirrors init_fem; time-broadcast when the domain carries a window).
        if getattr(self, "_is_time_dependent", False):
            n_time = int(getattr(self, "_n_time", len(getattr(self, "_time_points", [0.0]))))
            self._mesh_pool["fem_gauss"] = onp.broadcast_to(vol_quad[None, :, :], (n_time, *vol_quad.shape)).copy()
        else:
            self._mesh_pool["fem_gauss"] = vol_quad
        self._register_variational_sample(
            sample_tag="fem_gauss", support="volume", region_id="volume", context_tag="fem_gauss"
        )

        # Per-Neumann-tag boundary quadrature sampling + outward normals.
        for tag, qpts in surf_quad_by_tag.items():
            self._mesh_pool[f"gauss_{tag}"] = jnp.asarray(qpts)
            nrm = surf_normals_by_tag.get(tag)
            if nrm is not None and hasattr(self, "normals_by_tag"):
                self.normals_by_tag[f"gauss_{tag}"] = onp.asarray(nrm)
            self._register_variational_sample(
                sample_tag=f"gauss_{tag}", support="boundary", region_id=tag, context_tag=f"gauss_{tag}"
            )

        self._fem_dirichlet_tags = list(dirichlet_tags)
        self._fem_neumann_tags = list(neumann_tags)
        self._fem_dirichlet_value_fns = dirichlet_value_fns if dirichlet_value_fns is not None else {}

        self.context.update(
            {
                k: v
                for k, v in self.fem_context.items()
                if not (getattr(v, "ndim", 0) >= 1 and getattr(v, "shape", (1,))[0] == 0)
            }
        )
        return self

    def _make_tag_location_fn(self, tag):
        """Build a point-membership function for a boundary tag.

        Args:
            tag (str): Boundary tag name.

        Returns:
            callable | None: Function returning whether a point belongs to the tagged region, or ``None`` if
                the tag is unknown.
        """
        # A domain.tag(name, where) region resolves to: the predicate AND on the domain boundary, for a
        # location function (a surface term, sampling). A Dirichlet pin on the tag is not resolved here: the
        # native assembler reaches EVERY node the predicate selects, interior ones too (`_boundary_node_ids`).
        # NB: such a predicate is evaluated under JAX here, so it must be jax-traceable (jno.np / arithmetic,
        # not bare numpy).
        where = getattr(self, "_tag_predicates", {}).get(tag, None)
        if where is not None:
            dim = self.dimension
            full = self._boundary_regions.get("boundary", None)

            def _loc(p):  # location functions take a single point argument
                import jax.numpy as jnp

                p = jnp.asarray(p)
                pred = where(*(p[..., i] for i in range(dim)))
                return pred if full is None else (pred & full.contains(p))

            _loc.n_entities = 1 if full is None else full.n_entities  # sizes `map_points` batches
            return _loc

        region = self._boundary_regions.get(tag, None)
        if region is None:
            return None

        def _in_region(p):
            return region.contains(p)

        _in_region.n_entities = region.n_entities
        return _in_region

    def mask(self, name: str) -> np.ndarray:
        """``(n_nodes,)`` bool: the mesh nodes of the named region -- every node of its cells.

        ``name`` is a region of the mesh: a named part of a ``jno.shape`` plan
        (``(a.name("core") + b.name("clad")).domain().mask("core")``) or a named volume of a
        loaded mesh. Read from the mesh's own cell labels, so it is exact for this mesh: a node on an
        interface belongs to both regions, and a curved mesh contributes its mid-side nodes too.
        Use it to select a field's values on one part, ``T[d.mask("core")]``.

        Membership is structural (host-side numpy), not a differentiable quantity. For a boundary
        tag, use :meth:`tag_node_mask` instead.

        Raises:
            KeyError: ``name`` is not a region of this mesh; the message lists the regions it has.
        """
        from .mesh_utils import _CURVED_BLOCKS, volume_cell_type

        dim = int(self.dimension)
        membership = mesh_cell_region_membership(self.mesh, dim)
        if name not in membership:
            raise KeyError(f"domain.mask: no region {name!r}; this mesh has regions {sorted(membership)}.")
        p1 = volume_cell_type(self.mesh, dim)
        cd = self.mesh.cells_dict
        # The curved block, when present, holds the same cells in the same order plus the mid-side nodes.
        block = next((c for c, (base, _n) in _CURVED_BLOCKS.items() if base == p1 and c in cd), p1)
        mask = np.zeros(len(self.mesh.points), dtype=bool)
        mask[np.asarray(cd[block])[membership[name]].ravel()] = True
        return mask

    def tag_node_mask(self, tag, points, *, closure: bool = False):
        """Boolean mask of which ``points`` belong to ``tag`` -- the float64-safe resolution.

        The companion to :meth:`_make_tag_location_fn`, and the one an assembler should use when it
        already holds concrete coordinates. A ``domain.tag(name, where)`` predicate is evaluated **in
        numpy float64** here rather than under JAX, because ``jnp.asarray`` truncates coordinates to
        float32 unless x64 is enabled -- and a tag tolerance finer than float32 eps then matches no
        point at all. ``d.tag("right", lambda x: x > 1 - 1e-9)`` on a domain reaching x = 1 is the
        canonical case: in float32 ``1 - 1e-9`` rounds to exactly 1.0, the strict ``>`` is false for
        every node, and an essential condition bound to that tag is dropped in silence.

        Only the *user* predicate moves off the JAX path. The boundary restriction it is intersected
        with stays where it was -- a tolerance-based proximity test against the region's own points,
        which float32 cannot break.

        ``closure=True`` adds every vertex of the boundary facets the tag selected -- what a FACET-based
        use needs (the non-nodal path pins a facet's edge/face DOFs when all its vertices are in the
        tag). The default is the predicate at the vertices, which is what a NODE-based use means: a
        nodal Dirichlet value or tie can exclude a corner with a vertex predicate, and the closure would
        put it back.

        Returns ``None`` when the tag is unknown, matching ``_make_tag_location_fn``.
        """

        loc = self._make_tag_location_fn(tag)
        if loc is None:
            return None
        pts = np.asarray(points)
        n = int(pts.shape[0])

        def _vmapped(fn, num_args=1, n_entities=None):
            # Batched: a geometric region predicate tests one point against every boundary facet, so an
            # unchunked vmap materialises (n x n_facets) -- 804 MB on a realistic 3-D mesh, which exhausts
            # the device before assembly starts. The batch is sized by the facet count (`map_points`).
            from .boundary_region import map_points

            ne = n_entities if n_entities is not None else getattr(fn, "n_entities", 1)
            return map_points(fn, pts[:n], ne, with_index=num_args != 1)

        where = (getattr(self, "_tag_predicates", {}) or {}).get(tag)
        if where is not None:
            pts64 = np.asarray(points, dtype=np.float64)
            dim = int(self.dimension)
            mask = np.asarray(where(*(pts64[:, i] for i in range(dim)))).reshape(-1).astype(bool)
            full = self._boundary_regions.get("boundary", None)
            if tag in (getattr(self, "_tag_regions", {}) or {}) and tag in self._boundary_regions:
                # a body-owned tag can name facets INSIDE the mesh (a region's own surface): restrict to
                # the tag's facets, not to the domain boundary
                full = self._boundary_regions[tag]
            if full is not None and mask.any():
                # the boundary test is the costly part (point vs every boundary facet): run it only on
                # the points the predicate already accepts
                hit = np.flatnonzero(mask)
                pts, n = pts[hit], int(hit.size)
                mask[hit] = _vmapped(full.contains, n_entities=full.n_entities).astype(bool)
            # ...and, for a FACET-based use (`closure=True`), every vertex of the facets the tag SELECTED.
            # The tag picks its facets by the predicate at facet centroids, but a node test re-asks it at
            # the vertices, and the two can disagree: on a curved wall the centroids sit inside the surface
            # by the chord sagitta, and a predicate written to keep a neighbouring plane out ("not on
            # z = 0") drops the vertices where the wall MEETS that plane. Every edge touching that junction
            # then went unpinned in silence -- measured on a mirror-cell eddy problem in a cylindrical can:
            # L 8 % high. A NODE-based use keeps the vertex predicate, which is how a nodal value or tie
            # excludes a corner on purpose.
            reg = self._boundary_regions.get(tag) if closure else None
            fac = None if reg is None else getattr(reg, "facets", None)
            if fac is not None and len(fac):
                from scipy.spatial import cKDTree

                fv = np.unique(np.asarray(fac, dtype=np.float64).reshape(-1, np.asarray(fac).shape[-1])[:, :dim], axis=0)
                span = float(np.ptp(pts64[:, :dim])) if len(pts64) else 1.0
                d_, _i = cKDTree(fv).query(pts64[:, :dim], distance_upper_bound=1e-12 * max(span, 1e-30) + 1e-300)
                mask |= np.isfinite(d_)
            return mask

        num_args = loc.__code__.co_argcount if hasattr(loc, "__code__") else 1
        return _vmapped(loc, num_args).astype(bool)

    def dynamic_topology(self, enable: bool = True) -> "domain":
        """Assemble against a **runtime** connectivity, so a reconnection that keeps every array shape
        hands over a new triangulation instead of rebuilding. Returns ``self``, so it chains::

            d = (rod_a | rod_b).sized(h).domain(time=(0, T, n)).dynamic_topology()

        A Delaunay flip changes cell VALUES but no shape, yet the default path rebuilds and recompiles
        -- measured at one XLA compilation, ~31 s, per flip. Resolving connectivity from the argument
        channel the moved vertices already use makes a flip free: on a two-drop coalescence,
        **1587 s -> 69.8 s (22.7x)**, with the trajectory identical to 1.1e-16.

        Only same-shape changes become free. A reconnection that changes the CELL COUNT -- two bodies
        merging, or node management inserting -- still rebuilds, because shapes fix the program.

        Affine simplices only: a curved or tensor-product cell gathers its geometry per quadrature
        point, which this path does not thread. Requesting it on such a mesh raises rather than
        silently taking the slow route.
        """
        self._fem_want_dynamic_topology = bool(enable)
        return self

    def tag(self, name, where, region=None):
        """Define a named region from a **spatial** predicate ``where(x, y[, z]) -> bool``.

        ``region=`` restricts the predicate to **one body's** nodes. It exists because a spatial
        predicate cannot always separate what you mean: a ``shape.regions(..., conforming=False)``
        domain meshes each body independently, so the shared surface exists *twice* -- two coincident
        sets of nodes at identical coordinates. No function of ``(x, y, z)`` can tell them apart.
        Naming which body owns the facet supplies the missing discriminator::

            d.tag("film_face", lambda x, y: abs(y - 1.0) < 1e-9, region="coating")
            d.tag("base_face", lambda x, y: abs(y - 1.0) < 1e-9, region="substrate")
            fem = jno.fem([..., T(a[0], a[1]) - T(b[0], b[1])])   # glue the two bodies

        It is equally the answer to "the part of the outer boundary belonging to *this* body", which a
        coordinate predicate also cannot express once two bodies touch.

        With ``region=`` the predicate may also pick part of the body's surface INSIDE a conforming mesh
        (a piece of an interface): surface terms integrate over those facets and ``u(name) - g`` pins
        their nodes::

            d.tag("seg", lambda x, y: (abs(y - 1) < 1e-9) & (x < 0.5), region="a")
            T(*d.variable("seg", split=True)[:2]) - 1.0     # T = 1 on that piece of a's top

        One general method for naming any subset of the domain -- interior *or* boundary. The
        region is abstract (predicate-based), so it is carried even without a mesh: the PINN
        sampler draws the points satisfying ``where`` each step. After ``build_mesh`` it also maps
        to mesh nodes/facets, and a surface term bound to ``name`` integrates over exactly the
        boundary facets where ``where`` holds, and a Dirichlet pin ``u(name) - g`` fixes EVERY mesh node where
        ``where`` holds -- boundary and interior alike, so a boundary-only pin is written with a predicate that
        holds on the boundary only (a thin shell, not a thick band). Untagged boundary stays natural (do-nothing), which is how you get a
        natural outflow on a complex geometry.

        Only the **spatial** coordinates are passed to ``where`` (never time): a region is the same
        at every time level of a time-dependent domain. A shapely geometry may be passed instead of
        a callable. Returns ``self`` (chainable). To name a region *and* grab its coordinates in one
        line, pass the predicate straight to :meth:`variable` instead::

            xl, yl, zl, _ = dom.variable("left", where=lambda x, y, z: x < 1e-6)

        Example::

            dom.tag("inlet",    lambda x, y: x < 1e-6)            # boundary subset -> Dirichlet there
            dom.tag("cylinder", lambda x, y: (x-0.8)**2 + (y-0.5)**2 < 0.21**2)
            # an untagged outlet edge is left as a natural (do-nothing) outflow
        """
        if isinstance(where, (bool, np.bool_)):
            raise TypeError(
                f"tag({name!r}, {where!r}): got a plain bool. A comparison like `d.kappa == 0` is identity in "
                "jNO (expressions must stay hashable), so it never compares the values. Select regions by a "
                "property with a predicate over it: d.tag(name, lambda kappa: kappa == 0)."
            )
        if self._is_property_predicate(where):
            return self._tag_by_property(name, where)
        self._tag_predicates = getattr(self, "_tag_predicates", {})
        # A geometry name already means a FACE of the shape. Re-tagging one is an ordinary idiom --
        # `d.tag("left", lambda x, y: x < 1e-9)` restates where `left` already is, harmlessly. But the
        # predicate only filters POINT SAMPLING; boundary-facet mapping keeps the geometry's own face.
        # So a predicate naming a DIFFERENT face silently splits the region, and a surface term
        # integrates somewhere other than where the caller sampled. Measured on a box whose `top` is
        # z=max, tagged as y=max: pinning y=max failed to silence a surface source (25.418 K rise)
        # while pinning z=max silenced it (0.000) -- the integral was on z=max the whole time.
        #
        # Warned, not raised: `tests/test_fem_history_march.py` tags a unit cube's `top` as y=max and
        # is CORRECT because of this resolution (it clamps z=0 and wants the opposite face), and 157
        # call sites across the repo re-tag geometry names. Refusing would break working code; staying
        # quiet is how a laser ends up firing at the wrong face of a weld.
        if name in (self.__dict__.get("_geometry_tags") or {}) and callable(where):
            _agree = self._predicate_agrees_with_geometry_face(name, where)
            if _agree is not None and _agree < 0.5:
                import warnings as _warnings

                _warnings.warn(
                    f"tag({name!r}, ...): {name!r} already names a region of this geometry, and this "
                    f"predicate accepts only {_agree:.0%} of that region's own points -- it describes "
                    f"a different part of the boundary. Point sampling will follow your predicate, but "
                    f"a SURFACE TERM bound to {name!r} integrates over the geometry's {name!r} instead, "
                    f"with no further warning. Use a name the geometry does not already use (e.g. "
                    f"{name + '_'!r}) unless you meant the geometry's own region. Geometry regions "
                    f"here: {sorted(self.__dict__.get('_geometry_tags') or {})}.",
                    stacklevel=2,
                )
        if callable(where) and _is_facet_predicate(where):
            # Richer boundary-facet predicate f(x, n, name): coords + outward normal + current name.
            return self._tag_by_facet(name, where)
        if not callable(where):  # accept a shapely geometry
            geom = where

            def where(x, y, _g=geom):  # noqa: ANN001
                from shapely import contains_xy as _cxy

                return np.asarray(_cxy(_g, np.asarray(x), np.asarray(y)))

        self._tag_predicates[name] = where
        if region is not None:
            # Stored, not applied here: `_register_tag_boundary_region` works on facet COORDINATES and
            # dedups them, so the two coincident sides of a non-conforming interface are already
            # indistinguishable by the time it runs. The restriction is resolved where node IDs still
            # exist -- see `fem_native._boundary_node_ids`.
            known = set(getattr(self, "tag_indices", {}) or {})
            if str(region) not in known:
                raise ValueError(
                    f"tag({name!r}, region={region!r}): unknown region. Known: {sorted(known)}. "
                    "`region=` names the BODY that owns the facets (a shape.regions name), which is "
                    "what tells two coincident interface surfaces apart."
                )
            self._tag_regions = getattr(self, "_tag_regions", {})
            self._tag_regions[name] = str(region)
        self._materialize_tag_pool(name, where)
        self._register_tag_boundary_region(name, where, region)
        # Lazy mesh-free sampling: register the parent geometry so PolygonDomain.sample can draw the
        # region with sample=(n, None); _sample_interior filters by the predicate (resampled each step).
        poly_tags = getattr(self, "_polygon_tags", None)
        geom = getattr(self, "_active_geometry", None)
        if poly_tags is not None and geom is not None and name not in poly_tags:
            poly_tags[name] = ("interior", geom)
        # The same idea for an analytic shape plan, in any dimension: the predicate is the region,
        # and it is applied to a fresh draw each step. Whether it carves the interior or a slice of
        # the boundary is measured (see `_classify_predicate_region`) rather than assumed, because a
        # boundary predicate applied to an interior draw matches nothing and would look like an
        # empty region.
        if self.__dict__.get("_lazy_plan") is not None and name not in self._geometry_tags:
            _kind = self._classify_predicate_region(where)
            self._geometry_tags[name] = (_kind, None)
            if _kind == "boundary":
                # A boundary tag has to be a boundary *region* too, not just a samplable name:
                # `jno.fem` reads `_boundary_regions` to tell an essential condition on a face from
                # a residual over the whole domain. Built from the analytic boundary, so declaring
                # one still costs no mesh; the facet arrays stay empty until there is a mesh to
                # take them from.
                _pts, _ = self._draw_geometry_points(
                    "boundary", None, where, self._REFERENCE_BOUNDARY, np.random.default_rng(0), False
                )
                self._mesh_pool[name] = _pts
                self._boundary_regions[name] = BoundaryRegion(tag=name, dim=int(self.dimension), points=_pts, tol=1e-8)
                self._boundary_registry[name] = {
                    "tag": name,
                    "entity_kind": "point",
                    "point_indices": np.arange(len(_pts), dtype=int),
                    "points": _pts,
                }
        if name not in self.avaiable_mesh_tags:
            self.avaiable_mesh_tags.append(name)
        return self

    def _tag_by_facet(self, name, where):
        """Name a boundary subset by a richer predicate ``f(x, n, name)``: facet centroids,
        outward facet normals, and each facet's current region name (in/exclude in one predicate).

        Additive path (only for facet predicates): selects boundary facets and registers a
        ``BoundaryRegion`` + sampling pool + per-tag normals, so ``variable(name, normals=True)``
        and a ``jno.fem`` BC bound to ``name`` work. Needs a meshed boundary.
        """
        if self.__dict__.get("_lazy_plan") is not None:
            # A facet predicate reads facet centroids and their outward normals -- it is a statement
            # about the discretisation, not about the geometry, so this is one of the few tags that
            # genuinely needs the mesh. Ask for it (announced) rather than refusing on a domain that
            # could have had one.
            _ = self.mesh
        full = self._boundary_regions.get("boundary")
        dim = self.dimension
        ents = None if full is None else full.facets
        if ents is None or len(ents) == 0:
            raise ValueError(f"tag({name!r}): a facet predicate f(x, n, name) needs a meshed boundary.")
        ents = np.asarray(ents)  # (E, k, dim) facet-vertex coordinates
        mid = ents.mean(axis=1)  # (E, dim) facet centroids
        nrm = _facet_normals(ents, dim, getattr(self, "mesh", None))  # (E, dim) outward facet normals
        names = _facet_current_names(self._boundary_regions, mid)  # (E,) each facet's current name
        keep = np.asarray(where(mid, nrm, names)).reshape(-1).astype(bool)
        if not keep.any():
            raise ValueError(f"tag({name!r}): the facet predicate f(x, n, name) selected no boundary facets.")
        sub, sub_n = ents[keep], nrm[keep]
        bpts = np.unique(sub.reshape(-1, sub.shape[-1])[:, :dim], axis=0)
        self._boundary_regions[name] = BoundaryRegion.from_facets(name, dim, bpts, sub, tol=full.tol)
        # Time-dependent domains store pools as (n_time, n_pts, D) and `sample` indexes the SPATIAL axis
        # as `group_points[:, idx, :]`. Storing the bare (n_pts, D) here made `variable(name)` raise
        # "too many indices" on any time-dependent domain, so a facet predicate could name a boundary but
        # never read its coordinates or normals. Same broadcast the pin-node path above uses.
        _interior_pool = self._mesh_pool.get("interior")
        if _interior_pool is not None and np.asarray(_interior_pool).ndim == 3:
            _n_time = int(np.asarray(_interior_pool).shape[0])
            self._mesh_pool[name] = np.broadcast_to(bpts, (_n_time,) + bpts.shape).copy()
        else:
            self._mesh_pool[name] = bpts
        # per-point outward normals for variable(name, normals=True): average the facet normals at each point
        self.normals_by_tag[name] = _point_normals_from_facets(sub, sub_n, bpts, dim)
        self.tag_indices[name] = np.arange(len(bpts))
        if name not in self.avaiable_mesh_tags:
            self.avaiable_mesh_tags.append(name)
        return self

    def _by_region(self, values, *, default=None):
        """A coefficient whose value depends on which region a mesh cell is in.

        ``values`` is a ``{region: value}`` mapping; the returned coefficient evaluates, on each cell,
        to the value of the region that cell's **centroid** lies in. Write a multi-region weak form as a
        **single** equation over the whole ``interior`` instead of one term per region::

            k = d._by_region({"steel": 16.0, "air": 0.026})     # per-region conductivity
            Q = d._by_region(heat_source, default=0.0)          # 0 in any unlisted region
            heat = k * (T.x*s.x + T.y*s.y) - Q * s             # one equation, all regions

        It is *general* -- a value can be any coefficient (a python scalar, a ``jno.fn`` field, or a
        trainable ``jno.np.parameter``), so the same primitive expresses conductivity, a source, a
        density, a reaction rate, an elastic modulus, ... and trainable per-region values compose for
        free (``d._by_region({**k, "air": nu*0.026})``).

        Each region must be a geometry part (``from_regions``) or a ``domain.tag`` predicate. ``default``
        is the value for cells in no listed region; ``default=None`` (the strict default) requires the
        regions to cover every value of interest -- a cell in an unlisted region simply contributes ``0``,
        and an unknown region name raises. Desugars to ``sum_r RegionMask(r) * values[r]`` -- the proven
        per-region integration path (``tests/test_fem_per_region.py``); ``jno.fem`` logs the expansion.
        """
        # ``_shape_regions`` are the named sub-regions of a ``shape.regions`` / ``a.name(..) + b.name(..)``
        # plan. They belong here for the same reason geometry parts do -- ``RegionMask`` resolves them
        # through the same centroid-membership path (``_cell_region_mask``). Without them a
        # shape-built multi-material domain could not use ``_by_region`` at all.
        # A mesh file declares its materials as gmsh physical volumes, which land in
        # ``mesh.cell_sets``. They are a fourth source of regions, resolved LAST everywhere so a
        # same-named tag predicate keeps winning.
        mesh_regions = mesh_cell_region_membership(getattr(self, "mesh", None), int(self.dimension))
        valid = (
            set(getattr(self, "_source_regions", {}) or {})
            | set(getattr(self, "_tag_predicates", {}) or {})
            | set(getattr(self, "_shape_regions", {}) or {})
            | set(mesh_regions)
        )
        unknown = [r for r in values if r not in valid]
        if unknown:
            raise ValueError(
                f"domain.attach: unknown region(s) {sorted(unknown)}; each must be a geometry part, "
                f"a shape.regions sub-region, a domain.tag predicate, or a named volume region of the mesh "
                f"file. Known regions: {sorted(valid)}."
            )
        # ``_by_region`` is ``sum_r RegionMask(r) * values[r]``, so two keys covering the same cell ADD
        # there -- and ``default`` is applied over ``1 - sum(masks)``, which goes negative on the
        # overlap and subtracts twice over. A gmsh mesh commonly names both the individual parts and a
        # group spanning them, so this is the ordinary case rather than a pathological one, and
        # declaration order cannot resolve it: the user writing the enclosing group first would get
        # the opposite of the intent. Refuse, and name the pair.
        #
        # Only checked for MESH regions: shapely / shape.regions masks are disjoint by construction
        # (the priority subtraction in `_cell_region_mask`), and evaluating those masks here would
        # turn a symbolic O(1) call into a geometry query on every `d.<attr>` in a weak form.
        _mr = [r for r in values if r in mesh_regions]
        for _i, _a in enumerate(_mr):
            for _b in _mr[_i + 1 :]:
                _n = int((mesh_regions[_a] & mesh_regions[_b]).sum())
                if _n:
                    raise ValueError(
                        f"domain.attach: the mesh regions {_a!r} and {_b!r} overlap on {_n} cell(s), "
                        "so their coefficients would be ADDED there rather than selected between "
                        "(and a `default` subtracted twice). A group that spans other groups cannot be "
                        "mixed with them in one call -- pass the parts, or pass the span, not both."
                    )

        def _mask(region, _dom=self):  # the mask remembers its domain, so it can be read at any point
            m = RegionMask(region)
            m._domain = _dom
            return m

        expr = _masked_sum(values, _mask, default, what="attach", key="region")
        # NB: get_logger's first positional is a log *directory* -- get_logger(__name__) literally
        # creates a folder named `jno.domain.domain_class/` in the caller's cwd.
        get_logger().debug(f"attach: per-region coefficient over {len(values)} region(s): {sorted(map(str, values))}")
        return expr

    def _by_tag(self, values, *, default=None):
        """A **surface** coefficient whose value depends on which boundary tag a facet carries — the
        mirror of :meth:`_by_region`, for the boundary rather than the volume.

        ``values`` is a ``{tag: value}`` mapping. The returned coefficient evaluates, on each boundary
        facet, to the value of the tag owning it, so a mixed-boundary condition is **one** term over the
        whole boundary instead of one term per tag::

            d.tag("wall", lambda x, y: x < 1e-9)
            d.tag("lid",  lambda x, y: y > 1 - 1e-9)
            h = d._by_tag({"wall": 25.0, "lid": 5.0})       # per-tag film coefficient
            xb, yb, _ = d.variable("boundary", split=True)
            ub, vb = u.bind(x=xb, y=yb), v.bind(x=xb, y=yb)
            robin = h * (ub - T_inf) * vb                   # one equation, both tags

        A facet belongs to a tag by the assembler's own facet selection — the same rule that decides
        which facets a Dirichlet condition on that tag pins — so the two can never disagree. As in
        ``_by_region``, a value can be any coefficient (scalar, symbolic expression, trainable
        ``jno.np.parameter``, typed view), and ``default`` fills the facets in no listed tag.

        Desugars to ``sum_t TagMask(t) * values[t]``. **Surface terms only**: used in a volume term, on
        a non-nodal space, or in 1-D it raises rather than integrating over the wrong thing. A tag that
        owns no boundary facet on this mesh raises at assembly rather than contributing silent zero.
        """
        valid = set(getattr(self, "_tag_predicates", {}) or {}) | set(getattr(self, "_boundary_regions", {}) or {})
        unknown = [t for t in values if t not in valid]
        if unknown:
            raise ValueError(
                f"domain.attach: unknown tag(s) {sorted(unknown)}; each must be a boundary tag "
                f"(``domain.tag(name, where)``). Known tags: {sorted(valid)}."
            )
        expr = _masked_sum(values, TagMask, default, what="attach", key="tag")
        get_logger().debug(f"attach: per-tag surface coefficient over {len(values)} tag(s): {sorted(map(str, values))}")
        return expr

    #: Key under which a bare ``attach(**props)`` stores its value. Not a legal region or tag name,
    #: so it can never collide with one the user wrote.
    _DEFAULT_TARGET = "\x00default"

    def _collect_region_attachments(self, items):
        """Index ``shape.attach(...)`` properties as ``{property: {region: value}}`` for ``__getattr__``."""
        attached: dict = {}
        kinds: dict = {}
        for name, sub in items:
            for prop, value in (getattr(sub, "_attach", None) or {}).items():
                attached.setdefault(str(prop), {})[str(name)] = value
                kinds[str(name)] = "volume"  # a shape region is a body: always per-cell
        self._region_attachments = attached
        self._attachment_kind = kinds

    def _integral_node(self, expr, solver=None):
        """``expr.integrate(d)``: the integral over this domain's volume of an expression of KNOWN fields --
        frozen data, frozen solutions (``u.bind(...).freeze(fem.solve())``, any number of forms), parameters,
        coordinates, region masks -- as a differentiable scalar node for ``jno.core``::

            Phi = [phi.bind(x=x, y=y).freeze(f.solve()) for f in fems]
            C01 = (eps * inner(grad(Phi[0]), grad(Phi[1]))).integrate(d)      # C_01 = ∫ ε ∇φ_0 · ∇φ_1

        Each field is evaluated with its own element (any space); the rule is the simplex quadrature of
        degree 2k for fields of degree k. Whole volume only, simplex meshes; it follows trainable coordinates, and
        ``d.cell_size`` / ``d.cell_metric`` resolve per cell (a mesh-quality measure is an integral).
        An expression with an unknown (trial / test function) is a form, not this: integrate it over its
        form with ``expr.integrate(fem)``."""
        from ..trace import FunctionCall
        from ..utils.solver.fem_known import domain_functional

        if solver is not None:
            raise TypeError(
                "expr.integrate(domain, solver=...): an integral over a domain runs no solve; pick the solver "
                "where the solution is made, `u.freeze(fem.solve(linear=...))`."
            )
        from .._fem import _region_and_support, _retag_coords_for_quadrature

        bare = getattr(expr, "expr", expr)
        try:
            support, region = _region_and_support(expr, self, integrand=True)
        except Exception:  # noqa: BLE001  -- an integrand of frozen fields alone names no coordinate region
            support, region = "volume", "volume"
        if support != "volume" or region != "volume":
            raise NotImplementedError(
                f"expr.integrate(domain): over the whole volume only; this integrand lives on {region!r}."
            )
        _retag_coords_for_quadrature(expr, "volume", "volume")
        fn, inputs = domain_functional(self, bare)
        keys = [k for k, _n in inputs]
        node = FunctionCall(lambda *vals: fn(dict(zip(keys, vals))), [n for _k, n in inputs], name="domain_integral")
        node._per_evaluation = True  # a scalar of its inputs: evaluated once per evaluation
        # integrals with the same integrand reading other fields of the same elements are evaluated as ONE
        # batched kernel per evaluation (jno.utils.solver.shared_integral); this is what they are matched by
        node._integral_spec = {"domain": self, "expr": bare, "fn": fn}
        return node

    def attach(self, target: str | None = None, **props):
        """Declare material properties on an existing **region or boundary tag**, after the domain is built.

        The runtime counterpart of :meth:`shape.attach`, and the only way to attach to a
        ``domain.tag`` — or to a mesh-file domain, which has no ``shape`` to declare them on::

            d.tag("wall", lambda x, y: x < 1e-9)
            d.tag("lid",  lambda x, y: y > 1 - 1e-9)
            d.attach("wall", h=25.0).attach("lid", h=5.0)
            robin = d.h * (ub - T_inf) * vb          # ONE term over the whole boundary

        Whether a target is a **volume** or a **surface** quantity is decided here, once, from what the
        target actually owns on this mesh -- a tag owning boundary facets is a surface, a tag owning
        only cells is a volume, and a tag owning both is ambiguous and raises rather than guessing.
        ``d.<prop>`` then emits the matching coefficient (:meth:`_by_region` or :meth:`_by_tag`).

        **Omit the target for a default.** ``attach(Q=0.0)`` declares the value for every volume
        region that does not name one explicitly -- the source that is zero outside one body, the
        conductivity of "everything else"::

            d.attach("hot", Q=1e6).attach(Q=0.0)          # 1e6 in `hot`, 0 everywhere else

        An explicit target **always** wins over a bare one, whichever order they are written in.
        Without that rule the two orderings would give different physics under last-wins merging,
        silently. Repeated calls to the *same* explicit target still merge last-wins.

        A default applies to **volume regions only**. Boundary tags are not a partition of the
        boundary -- untagged boundary is deliberately natural (do-nothing) in jNO -- so there is
        nothing for a surface default to mean, and one is refused rather than invented.

        Returns ``self`` so declarations chain.
        """
        attached = self.__dict__.setdefault("_region_attachments", {})
        kinds = self.__dict__.setdefault("_attachment_kind", {})
        if target is None:
            key = self._DEFAULT_TARGET
        else:
            key = str(target)
            kinds[key] = self._attachment_target_kind(key)
        versions = self.__dict__.setdefault("_attach_versions", {})
        for prop, value in props.items():
            attached.setdefault(str(prop), {})[key] = value
            versions[str(prop)] = versions.get(str(prop), 0) + 1  # a built jno.fem watches this
        self._check_attachment_clashes()
        return self

    def _attachment_target_kind(self, target: str) -> str:
        """``"volume"`` or ``"surface"`` for an attach target — resolved from what it owns on this mesh.

        A ``domain.tag`` is deliberately general (the docstring of :meth:`tag` says so): it names any
        subset, interior *or* boundary. So the kind cannot be read off the name, and guessing it wrong
        picks the wrong mask -- a surface coefficient integrated over cells, or the reverse, which is
        wrong physics and not an error anywhere. Decide it once, here, and refuse the ambiguous case.
        """
        # A NAMED VOLUME REGION OF THE MESH FILE owns cells by definition, so it is decided here
        # rather than sent through the facets-vs-cells test below: such a region routinely reaches the
        # outer boundary (the air box of any real device does), which would register it as a boundary
        # region too and make it look ambiguous when it is not.
        # A shape region is decided WITHOUT the mesh: reading `self.mesh` builds it, and a domain that
        # no FEM ever meshes -- a PEEC network of solids and wires -- then fails in gmsh just for being
        # given a material.
        if target in (getattr(self, "_shape_regions", {}) or {}) or target in (getattr(self, "_source_regions", {}) or {}):
            return "volume"
        _mesh_regions = mesh_cell_region_membership(getattr(self, "mesh", None), int(self.dimension))
        if target in _mesh_regions:
            return "volume"
        if target not in (getattr(self, "_tag_predicates", {}) or {}) and target not in (
            getattr(self, "_boundary_regions", {}) or {}
        ):
            known_r = sorted(
                set(getattr(self, "_shape_regions", {}) or {})
                | set(getattr(self, "_source_regions", {}) or {})
                | set(_mesh_regions)
            )
            known_t = sorted(getattr(self, "_tag_predicates", {}) or {})
            raise ValueError(f"domain.attach: unknown target {target!r}. Known regions: {known_r}; known tags: {known_t}.")
        has_facets = target in (getattr(self, "_boundary_regions", {}) or {})
        has_cells = False
        try:
            from ..utils.solver.fem_utils import _cell_region_mask

            has_cells = bool(np.asarray(_cell_region_mask(self, target)).any())
        except Exception:  # noqa: BLE001 - no mesh yet, or a predicate this path cannot evaluate
            has_cells = False
        if has_facets and has_cells:
            raise ValueError(
                f"domain.attach: tag {target!r} owns both interior cells and boundary facets, so whether "
                f"its properties are volume or surface quantities is ambiguous. Split it into two tags, "
                f"or build the coefficient explicitly with d._by_region({{...}}) / d._by_tag({{...}})."
            )
        if not has_facets and not has_cells:
            raise ValueError(
                f"domain.attach: tag {target!r} owns neither a cell nor a boundary facet on this mesh, so "
                f"nothing attached to it could ever be integrated. Check the tag's predicate."
            )
        return "surface" if has_facets else "volume"

    def _check_attachment_clashes(self):
        """Reject an attached name that collides with a real ``domain`` attribute, at build time.

        It has to be build time, and it has to be the *end* of ``__init__``: ``__getattr__`` only runs
        when normal lookup *fails*, so an attached ``mesh`` or ``tag`` would be silently shadowed by
        the attribute of the same name -- the user would get a bound method where they asked for a
        coefficient, with nothing raised anywhere. Checking both the class (methods, properties) and
        the instance dict is what makes it catch ``mesh``, which is only ever set on the instance.
        """
        attached = self.__dict__.get("_region_attachments") or {}
        clashes = sorted(p for p in attached if hasattr(type(self), p) or p in self.__dict__)
        if clashes:
            raise ValueError(
                f"attach: {clashes} collide with existing jno.domain attributes and would be "
                f"unreachable as `d.{clashes[0]}`. Rename the attached propert"
                f"{'ies' if len(clashes) > 1 else 'y'}."
            )

    def __getattr__(self, name):
        """Resolve ``d.<prop>`` for a property attached via :meth:`shape.attach`.

        Only reached when normal attribute lookup fails, so it can never shadow a real method; the
        build-time check in ``_check_attachment_clashes`` covers the reverse direction.
        """
        # `self.__dict__` directly, never `getattr`/`self._x` -- during __init__ (and under copy /
        # pickle, which build an instance without running it) any attribute miss lands here, and
        # touching another missing attribute would recurse forever.
        attached = self.__dict__.get("_region_attachments") or {}
        if name in attached:
            try:
                return self._attached_coefficient(name)
            except AttributeError as e:
                if "never attached" not in str(e):
                    raise
                # Some regions lack the property: defer the error to its use (reading d.<name> must not raise).
                return _LawProperty(self, name, [], refusal=str(e))
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def _attached_coefficient(self, name, args=None):
        """The coefficient ``d.<name>`` (``args is None``), or ``d.<name>(*args)``: the same coefficient with every
        material law evaluated at ``args`` (see :meth:`_is_law`). A property that holds a law cannot be used
        bare -- it returns a :class:`_LawProperty`, which refuses arithmetic and says to call it."""
        attached = self.__dict__.get("_region_attachments") or {}
        values = dict(attached[name])
        # A bare `attach(**props)` is the DEFAULT, not a target. Pull it out before anything reads
        # the target set, so it can never be mistaken for a region or decide the volume/surface kind.
        has_default = self._DEFAULT_TARGET in values
        default = values.pop(self._DEFAULT_TARGET, None)
        kinds = self.__dict__.get("_attachment_kind") or {}
        declared = {kinds.get(t, "volume") for t in values}
        if len(declared) > 1:
            raise AttributeError(
                f"domain.{name}: declared on both a volume region and a boundary tag "
                f"({sorted(values)}), so it has no single meaning -- a coefficient is integrated "
                f"over cells or over facets, not both. Give the two halves different property "
                f"names, or split the tag."
            )
        if args is None:
            laws = sorted(str(t) for t, v in attached[name].items() if self._is_law(v))
            if laws:
                return _LawProperty(self, name, laws)
        resolved = {t: self._evaluate_attached(v, args, name, t) for t, v in values.items()}
        # Plain numbers are emitted as AttachedLiteral leaves, read from the domain whenever the term
        # is lowered, so a built `jno.fem` re-assembles with a value attached after it was written.
        # An expression value is captured as written; the expression is marked (`_attached_snapshot`)
        # so the fem can refuse to solve with it once the property is re-attached.
        live = {t: AttachedLiteral(self, name, t) if _is_plain_value(v) else v for t, v in resolved.items()}
        snapshot = not all(_is_plain_value(v) for v in resolved.values())
        if has_default:
            snapshot = snapshot or not _is_plain_value(self._evaluate_attached(default, args, name, "default"))

        def mark(e):
            if snapshot:
                e._attached_snapshot = (self, name)
            e._attached_name = name  # what jno.info prints for it (jno.trace.pretty)
            if args is None:
                e._jno_property = (self, name)  # so `d.<name>(T)` re-reads it with laws evaluated at T
            return e

        if declared == {"surface"}:
            # No completeness rule on the boundary: tags are not a partition of it, and untagged
            # boundary is deliberately natural (do-nothing) in jNO. Facets no tag claims simply
            # contribute nothing to this coefficient -- documented, not silently patched. A
            # default has nothing to mean here, so asking for one is a mistake worth naming.
            if has_default:
                raise AttributeError(
                    f"domain.{name}: a bare .attach({name}=...) default was declared, but "
                    f"'{name}' lives on boundary tag(s) {sorted(values)}. Tags are not a "
                    f"partition of the boundary -- untagged boundary is natural (do-nothing) -- "
                    f"so a surface default has no meaning. Attach it to each tag instead."
                )
            return mark(self._by_tag(live))
        known = set(self.__dict__.get("_shape_regions") or {})
        missing = sorted(known - set(values))
        if missing and not has_default:
            raise AttributeError(
                f"domain.{name}: region(s) {missing} never attached a '{name}'. Every region must "
                f"declare it -- add .attach({name}=...) to each, or declare a default for the rest "
                f"with a bare .attach({name}=...)."
            )
        # The explicit targets already won: `default` only fills what they left, so the two
        # orderings `attach(Q=0).attach("hot", Q=1)` and its reverse agree.
        if has_default:
            dv = self._evaluate_attached(default, args, name, "default")
            default_live = AttachedLiteral(self, name, self._DEFAULT_TARGET) if _is_plain_value(dv) else dv
            if not live:
                # Only a default was declared: the coefficient is that value everywhere -- there is
                # no region to mask, and `_by_region` of an empty mapping is (rightly) an error.
                return mark(default_live)
        return mark(self._by_region(live, default=default_live if has_default else None))

    def irradiation(self, T):
        """The incident thermal radiation G on every radiating face, for the temperature field ``T``.

        Radiating faces are those between a region with attached ``kappa == 0`` (a transparent medium) and its
        neighbours; each connected medium is one diffuse-grey enclosure; each face's emissivity is its region's
        attached ``eps`` (a number or a law of T). Use it in the radiation term as written on paper::

            heat += [d.eps(T) * (SIGMA * T**4 - d.irradiation(T)) * v * dS]     # dS = 2 pi r (axisymmetric)

        ``jno.fem`` integrates such a term over the radiating faces with an exact tangent; see
        :mod:`jno.domain.radiation` for the scope. Axisymmetry is read from ``.domain(axisymmetric=True)``."""
        from .radiation import Irradiation

        return Irradiation(self, T)

    def _is_property_predicate(self, where) -> bool:
        """A plain function whose parameters are all names of attached properties selects REGIONS by their
        property values (``lambda kappa: kappa == 0``), rather than points by coordinates."""
        if not inspect.isroutine(where):
            return False
        props = set(self.__dict__.get("_region_attachments") or {})
        try:
            names = [p.name for p in inspect.signature(where).parameters.values()]
        except (TypeError, ValueError):
            return False
        return bool(names) and all(n in props for n in names)

    def _tag_by_property(self, name, where):
        """Tag the volume regions whose attached properties satisfy ``where`` (called with each region's values,
        by parameter name). A region without one of the properties is not selected; a law (a function of a
        field) or an expression as value cannot be compared and raises. The tag is a region selection: its
        cells are those regions' cells (a nearest-cell-centroid membership, exact at cell centroids, which is
        how jno.fem assigns cells to regions)."""
        from scipy.spatial import cKDTree

        from .mesh_utils import mesh_cell_region_membership, p1_cells_dict

        attached = self.__dict__.get("_region_attachments") or {}
        params = list(inspect.signature(where).parameters)
        regions = mesh_cell_region_membership(self.mesh, int(self.dimension))
        chosen = []
        for r in regions:
            vals = []
            for p in params:
                v = attached[p].get(r, attached[p].get(self._DEFAULT_TARGET))
                if v is None:
                    break
                if not _is_plain_value(v):
                    raise TypeError(
                        f"tag({name!r}): property {p!r} of region {r!r} is {v!r}, not a number, so a region "
                        "selection cannot compare it. Give that region a number for it, or tag it by name."
                    )
                vals.append(v)
            else:
                if bool(np.asarray(where(*vals))):
                    chosen.append(r)
        if not chosen:
            raise ValueError(f"tag({name!r}): no region's properties {params} satisfy the predicate.")
        self.__dict__.setdefault("_property_tag_regions", {})[name] = chosen
        tri = np.asarray(p1_cells_dict(self.mesh)["triangle" if int(self.dimension) == 2 else "tetra"])
        pts = np.asarray(self.mesh.points)[:, : int(self.dimension)]
        inside = np.zeros(len(tri), bool)
        for r in chosen:
            inside |= np.asarray(regions[r])
        tree = cKDTree(pts[tri].mean(axis=1))

        def membership(*xs):
            q = np.stack([np.asarray(x, float).reshape(-1) for x in xs[: int(self.dimension)]], axis=1)
            return inside[tree.query(q)[1]].reshape(np.shape(xs[0]))

        get_logger().info(f"tag {name!r}: regions {chosen} (by {params})")
        return self.tag(name, membership)

    def _is_law(self, value) -> bool:
        """Is an attached value a **material law** -- a function of fields, evaluated where it is called,
        ``d.k(T)`` -- rather than a number, an expression, or a function of position?

        A law is any callable that is not a jNO expression, except a plain function that takes exactly the
        coordinates (one parameter per dimension) and is not named after a declared field: that stays a
        function of position, called with the coordinates when ``d.k`` is read, as before. So
        ``lambda T: ...`` (one argument on a 2-D domain), a datasheet object with ``__call__``, and
        ``lambda T, c: ...`` once fields ``T`` and ``c`` are declared are laws; ``lambda r, z: ...`` is not."""
        from ..trace import Placeholder
        from ..trace.views import _VIEW_TYPES

        if not callable(value) or isinstance(value, (Placeholder, *_VIEW_TYPES)) or isinstance(value, type):
            return False
        if not inspect.isroutine(value):
            return True  # a callable object: a datasheet table, a fitted law
        try:
            all_params = list(inspect.signature(value).parameters.values())
        except (TypeError, ValueError):
            return False
        params = [p for p in all_params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty]
        fields = self.__dict__.get("_field_names") or set()
        if any(p.name in fields for p in params):
            return True
        if any(p.kind is p.VAR_POSITIONAL for p in all_params):
            return False  # `lambda *c`: takes however many coordinates it is given, a function of position
        return len(params) != int(self.dimension)

    def _evaluate_attached(self, value, args, name, target):
        """One attached value inside the coefficient: a law evaluated at ``args``, a function of position
        resolved with the coordinates, anything else as it is."""
        if not self._is_law(value):
            return self._resolve_attached(value)
        if args is None:  # unreachable from d.<name>: a law there returns a _LawProperty first
            raise TypeError(f"domain.{name}: the law in {target!r} needs its arguments: write d.{name}(T).")
        try:
            return value(*args)
        except TypeError as e:
            raise TypeError(
                f"domain.{name}({', '.join('<expr>' for _ in args)}): the law attached to {target!r} could not "
                f"be called with {len(args)} argument(s): {e}. A law takes the fields it depends on, e.g. "
                f".attach({name}=lambda T: ...) and d.{name}(T)."
            ) from e

    def attached(self, name: str) -> dict:
        """The raw ``{region: value}`` mapping for a property declared with :meth:`shape.attach`.

        ``d.<name>`` gives the per-region *coefficient*, ready for a weak form. This gives the values
        themselves, for the consumers that need a mapping rather than an expression. Unlike ``d.<name>`` this
        does not require every region to have declared the property: a mapping is allowed to be partial.
        """
        attached = self.__dict__.get("_region_attachments") or {}
        if name not in attached:
            raise KeyError(f"domain.attached: no region declared {name!r}. Declared properties: {sorted(attached)}.")
        return dict(attached[name])

    def _resolve_attached(self, value):
        """A plain function attached as a property value is called here with this domain's spatial
        variables, so ``.attach(k=lambda r, z: 2.0 + 0.5*z)`` becomes a symbolic coefficient.

        It cannot be resolved at ``shape.attach`` time: a spatially varying value has to be built from
        ``d.variable(...)``, and the domain does not exist while the geometry plan is being written.
        ``isroutine`` rather than ``callable`` on purpose -- symbolic expressions define ``__call__``
        (that is how ``u(x, y)`` binds), so ``callable`` would try to invoke them as size functions.
        """
        if not inspect.isroutine(value):
            return value
        coords = self.variable("interior", split=True)
        return value(*coords[: self.dimension])

    def _facets_owned_by(self, ents: np.ndarray, region: str, dim: int) -> np.ndarray:
        """Which facets have ALL their vertices among ``region``'s own cells' nodes?

        Ownership is decided from CELL TOPOLOGY -- the same ``_cell_region_mask`` the assembler uses to
        decide which cells a region's terms integrate over -- so a tag's facets cannot disagree with
        the region its equations were written on. ``ents`` carries coordinates rather than node ids, so
        the membership test is a rounded coordinate key at 1e-9 of the mesh extent.
        """
        mesh = getattr(self, "mesh", None)
        if mesh is None:
            return np.ones(len(ents), dtype=bool)  # no mesh yet: nothing to own anything by
        from ..utils.solver.fem_utils import _cell_region_mask
        from .mesh_utils import p1_cells_dict

        cd = p1_cells_dict(mesh) if getattr(mesh, "cells_dict", None) else {}
        vol = next((cd[k] for k in ("tetra", "hexahedron", "triangle", "quad", "line") if k in cd), None)
        if vol is None:
            return np.ones(len(ents), dtype=bool)
        vol = np.asarray(vol)
        m = np.asarray(_cell_region_mask(self, region)).reshape(-1)
        if m.shape[0] != vol.shape[0]:
            return np.ones(len(ents), dtype=bool)  # a tag, not a mesh region: nothing to restrict by
        pts = np.asarray(mesh.points)
        scale = max(float(np.max(pts[:, :dim].max(axis=0) - pts[:, :dim].min(axis=0))), 1.0)
        q = 1.0e-9 * scale

        def key(a):
            return np.round(np.asarray(a)[..., :dim] / q).astype(np.int64)

        own = {tuple(r) for r in key(pts[unique_values(vol[m > 0])]).reshape(-1, dim)}
        ek = key(ents)
        return np.array([all(tuple(v) in own for v in f) for f in ek], dtype=bool)

    def _region_surface_facets(self, region):
        """``(E, dim, dim)`` vertex coordinates of the facets separating cells of volume ``region`` from
        cells of other regions in a conforming mesh (the facets on the domain boundary are not included),
        or ``None`` without a mesh / named cell regions."""
        from .mesh_utils import mesh_cell_region_membership, p1_cells_dict, volume_cell_type

        try:
            mesh = getattr(self, "mesh", None)
        except Exception:  # noqa: BLE001  a mesh-free domain
            mesh = None
        if mesh is None:
            return None
        dim = int(self.dimension)
        memb = mesh_cell_region_membership(mesh, dim).get(str(region))
        if memb is None:
            return None
        kind = volume_cell_type(mesh, dim)
        cells = np.asarray(p1_cells_dict(mesh)[kind], dtype=np.int64)
        memb = np.asarray(memb, dtype=bool)
        k = cells.shape[1]
        # the local facets in meshio's vertex order: a simplex's are all its vertices but one; a quadrilateral's its four
        # sides; a hexahedron's its six quadrilaterals. ("All but one" on a quad gave three-vertex rows that are no facet,
        # so no interior facet was ever found and a term on such a tag integrated over nothing.)
        if kind == "quad":
            loc = [(0, 1), (1, 2), (2, 3), (3, 0)]
        elif kind == "hexahedron":
            loc = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        else:
            loc = [tuple(j for j in range(k) if j != i) for i in range(k)]
        fac = np.sort(np.concatenate([cells[:, list(lf)] for lf in loc]), axis=1)
        owner = np.tile(np.arange(len(cells)), len(loc))
        _u, inv, cnt = np.unique(fac, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        n_in = np.bincount(inv, weights=memb[owner].astype(float), minlength=len(_u))
        sel = (cnt[inv] == 2) & memb[owner] & (n_in[inv] == 1)  # interior facet, exactly one side in region
        return np.asarray(mesh.points)[fac[sel]][:, :, :dim]

    def _register_tag_boundary_region(self, name, where, region=None):
        """If any **boundary** facets satisfy ``where``, register a ``BoundaryRegion`` for ``name``
        so a ``jno.fem`` term bound to it classifies as a boundary (Dirichlet / Neumann) condition
        and ``variable(name, normals=True)`` works. Interior-only tags add nothing here (they stay
        interior sampling regions). **1-D vertices**; 2-D edges; 3-D triangles.

        With ``region=`` the search also covers **interface** facets. It has to: a non-conforming
        interface is deliberately kept out of the ``"boundary"`` region -- otherwise a plain
        ``u(boundary) - g`` would pin it and silently solve two disconnected bodies -- so a predicate
        over the interface plane would otherwise match nothing at all and the tag would never register.
        The facets of the two sides are coincident, so this cannot separate them (it dedups by
        coordinate); that is resolved later against node IDs in ``fem_native._boundary_node_ids``.
        """
        full = self._boundary_regions.get("boundary")
        if full is None:
            return
        dim = self.dimension
        if dim == 1:
            # A 1-D boundary facet IS a vertex, so there are no edges/triangles to search and the
            # endpoints themselves are the entities. Without this branch the `triangles` lookup below
            # found nothing and returned, leaving `d.tag` with no boundary region at all -- silently:
            # the tag still sampled, `d.variable(name)` still worked, and nothing complained until
            # `jno.fem` rejected `u(tag) - g` as a whole-domain residual and blamed the residual.
            _bp = np.asarray(full.points, dtype=float).reshape(len(np.asarray(full.points)), -1)
            _keep = np.asarray(where(_bp[:, 0])).reshape(-1).astype(bool)
            if not _keep.any():
                return
            self._boundary_regions[name] = BoundaryRegion(tag=name, dim=1, points=_bp[_keep][:, :1], tol=full.tol)
            # The outward sign (-1 at the left end, +1 at the right) is taken from the "boundary"
            # region's OWN per-point normals rather than recomputed, so a tagged endpoint can never
            # disagree with the built-in tag naming the same point.
            _bn = self.normals_by_tag.get("boundary")
            if _bn is not None and len(np.asarray(_bn)) == len(_bp):
                self.normals_by_tag[name] = np.asarray(_bn).reshape(len(_bp), -1)[_keep]
            return
        # Each block is carried with the region that OWNS it, where that is known. An interface block
        # is named `"a|b.a"` by `geometry.emit`, so its owner is written on the tag -- and that is the
        # only thing that can separate the two sides, because their facets are COINCIDENT. Deciding
        # them by coordinate silently gave each side both: on two touching squares meshed at the same
        # size, `sA` came back with 20 facets where the body has 16, having absorbed B's 4 seam facets.
        blocks, owners = [full.facets], [None]
        if region is not None:
            for _t, _r in self._boundary_regions.items():
                if "|" in _t and _r.facets is not None:
                    blocks.append(_r.facets)
                    owners.append(_t.rsplit(".", 1)[-1] if "." in _t else None)
            # ...and the body's own surface where it lies INSIDE a conforming mesh (facets between a cell
            # of `region` and a cell of another region): a thin conductor meshed with its surroundings
            # has its faces there, not on the domain boundary.
            _rs = self._region_surface_facets(region)
            if _rs is not None and len(_rs):
                blocks.append(_rs)
                owners.append(str(region))
                _mrs = _rs.mean(axis=1)
                if np.asarray(where(*[_mrs[:, i] for i in range(dim)])).reshape(-1).astype(bool).any():
                    # the nodal assemblers walk boundary facets only: `jno.fem` routes forms on such a
                    # tag to the non-nodal path, which integrates interior facets
                    self.__dict__.setdefault("_interior_face_tags", set()).add(name)
        _bo = [(np.asarray(b), o) for b, o in zip(blocks, owners) if b is not None and len(b)]
        blocks, owners = [b for b, _ in _bo], [o for _, o in _bo]
        # Every block must be the same kind of facet to stack: they are, on the single-cell-type mesh
        # jNO assembles on, but drop any that is not rather than raising out of numpy.
        if blocks:
            _ok = [i for i, b in enumerate(blocks) if b.shape[1:] == blocks[0].shape[1:]]
            blocks, owners = [blocks[i] for i in _ok], [owners[i] for i in _ok]
        ents = np.concatenate(blocks, axis=0) if blocks else None
        if ents is None or len(ents) == 0:
            return
        ents = np.asarray(ents)  # (E, k, dim)
        mid = ents.mean(axis=1)  # facet centroids (E, dim)
        keep = np.asarray(where(*[mid[:, i] for i in range(dim)])).reshape(-1).astype(bool)
        if region is not None:
            # `region=` names which BODY owns the face, and it has to bite here, not only later. The
            # predicate alone cannot separate two bodies that interleave or coincide -- on two disjoint
            # squares a predicate true everywhere gave `sA` and `sB` the SAME 40 facets, the whole
            # boundary, of which only 16 and 24 respectively were their own. A tag naming one body's
            # surface is what `u.gap` needs to say which side of a contact it means.
            # A named block (an interface side) is decided by its NAME, which is exact even where the two
            # sides' facets coincide. The unnamed blocks (the exterior boundary, interface blocks without
            # an owner) fall back to cell topology -- safe there, since two bodies' exterior faces cannot
            # coincide -- in ONE call: the region's cell mask behind it classifies every cell of the mesh,
            # so a call per block repeated that work once per block (dozens per tag on a many-region mesh).
            own = np.zeros(len(ents), dtype=bool)
            starts = np.cumsum([0] + [len(b) for b in blocks])
            unnamed = [i for i, o in enumerate(owners) if o is None]
            for i, o in enumerate(owners):
                if o is not None:
                    own[starts[i] : starts[i + 1]] = o == region
            if unnamed:
                rows = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in unnamed])
                own[rows] = self._facets_owned_by(ents[rows], region, dim)
            keep &= own
        if not keep.any():
            return
        sub = ents[keep]
        bpts = np.unique(sub.reshape(-1, sub.shape[-1])[:, :dim], axis=0)
        self._boundary_regions[name] = BoundaryRegion.from_facets(name, dim, bpts, sub, tol=full.tol)
        # Per-point outward normals, exactly as the facet-predicate path stores them. Without this a
        # coordinate-tagged boundary had a region but NO entry in ``normals_by_tag``, so every reader
        # of that dict silently saw nothing for the tag — the mesh cell-set path was the only source,
        # which is why the miss only surfaced once a tag was re-derived from a predicate instead.
        self.normals_by_tag[name] = _point_normals_from_facets(
            sub, _facet_normals(sub, dim, getattr(self, "mesh", None)), bpts, dim
        )

    # ----- mesh-free geometry sampling -------------------------------------------------------
    #
    # A domain built from an analytic `jno.shape` draws its collocation points from the geometry
    # instead of from mesh nodes. The tag vocabulary is identical -- `interior`, `boundary`, the
    # primitives' auto-names, and anything `tag(name, where)` adds -- so nothing above this layer
    # has to know which source it got. What changes is that the points are continuous: there is no
    # node set to be confined to, and every draw is fresh.

    _GEOMETRY_PILOT = 2048  #: boundary draws used to discover auto-names and to classify a predicate

    def _register_geometry_tags(self, plan):
        """Discover the tag vocabulary of a mesh-free plan, without meshing it.

        The auto-names are found the same way the mesher finds them -- by classifying points on the
        boundary with :func:`jno.geometry.naming._classify` -- except the points come from the
        analytic boundary rather than from gmsh entities. So ``left``/``right``/``arc``/``front``
        exist, and are samplable, before any mesh does.
        """
        from ..geometry.naming import _classify

        self._geometry_tags = {"interior": ("interior", None), "boundary": ("boundary", None)}
        pts, _nrm = plan.sample_boundary(self._GEOMETRY_PILOT, np.random.default_rng(0))
        for p in pts:
            label = _classify(plan._node, float(p[0]), float(p[1]), float(p[2]))
            if label is not None and label[1] not in self._geometry_tags:
                self._geometry_tags[label[1]] = ("boundary", label[1])
        # A multi-region plan's regions are interior tags, named exactly as the mesher names them
        # (the region's own name), so a script reads the same whether or not a mesh was ever built.
        _seen = []
        for rname, sub in _regions_of(plan):
            self._geometry_tags[rname] = ("interior", None)
            self._tag_predicates[rname] = _region_predicate(sub, tuple(_seen))
            self.__dict__.setdefault("_region_tag_predicates", set()).add(rname)
            _seen.append(sub)
        for name in self._geometry_tags:
            if name not in self.avaiable_mesh_tags:
                self.avaiable_mesh_tags.append(name)
        self._populate_reference_pool()

    def _populate_reference_pool(self):
        """Give ``_mesh_pool`` a reference point cloud per tag -- drawn when first READ, not here.

        This is **not** the collocation set -- `variable`/`sample` bypass the pool entirely and draw
        fresh from the geometry every call. It exists because a mesh-free domain still has readers
        that legitimately need *some* finite cloud to work against: `distance_function`'s KD-tree,
        `summary`, `plot`, and the pool-shape reporting. Leaving it empty made those degrade
        silently rather than loudly, which is the failure mode this codebase least wants.

        Drawing every tag here made the constructor the most expensive step of a build: on a
        welded network of 57 solids and wires, 67 of 70 s went into these clouds (rejection-sampling
        each small named face against the whole union, one Python ``_classify`` per point), and a
        solver that never reads them paid it on every rebuild. So the three stores are
        `_LazyReference` dicts: every tag is listed at once (``in``, ``boundary_tags()``), and a
        tag's cloud is drawn on the first read of its value (`_fill_reference`).
        """
        self._mesh_pool = _LazyReference(self._mesh_pool, self._fill_reference)
        self._boundary_regions = _LazyReference(self._boundary_regions, self._fill_reference)
        self._boundary_registry = _LazyReference(self._boundary_registry, self._fill_reference)
        self._reference_stores = (self._mesh_pool, self._boundary_regions, self._boundary_registry)
        for name, (kind, _sub) in self._geometry_tags.items():
            if not dict.__contains__(self._mesh_pool, name):
                self._mesh_pool._pending.add(name)
            if kind == "boundary":
                # so `boundary_tags()` lists the faces that exist, rather than only the ones a
                # predicate happened to name. The facet arrays stay empty until there is a mesh.
                for store in self._reference_stores[1:]:
                    if not dict.__contains__(store, name):
                        store._pending.add(name)

    def _fill_reference(self, name):
        """Draw tag ``name``'s reference cloud into the stores that still wait for it."""
        import zlib

        stores = [s for s in self._reference_stores if name in s._pending]
        for store in stores:
            store._pending.discard(name)
        kind, sub = self._geometry_tags[name]
        # one generator PER TAG, seeded from its name: a cloud must not wobble between reads, and
        # with lazy draws the order the tags are read in must not change any of them either
        rng = np.random.default_rng([0, zlib.crc32(name.encode())])
        n = self._REFERENCE_INTERIOR if kind == "interior" else self._REFERENCE_BOUNDARY
        try:
            pts, _nrm = self._draw_geometry_points(kind, sub, None, n, rng, kind == "boundary")
        except RuntimeError:
            return  # a region that cannot be drawn has no reference cloud; it still samples
        # Deduplicate: a 1-D domain's boundary is exactly two points, and a reference cloud of
        # 1024 copies of them is not a point cloud, it is a broadcasting hazard.
        pts, _keep = np.unique(pts, axis=0, return_index=True)
        dim = int(self.dimension)
        pool, regions, registry = self._reference_stores
        if pool in stores:
            dict.setdefault(pool, name, pts)
        if regions in stores:
            dict.setdefault(regions, name, BoundaryRegion(tag=name, dim=dim, points=pts, tol=1e-8))
        if registry in stores:
            dict.setdefault(
                registry,
                name,
                {"tag": name, "entity_kind": "point", "point_indices": np.arange(len(pts), dtype=int), "points": pts},
            )
        # Deliberately NOT `normals_by_tag`. That dict is mesh-derived everywhere else, and the
        # deferred build replaces it wholesale -- so filling it here creates arrays that go stale
        # the moment anything asks for a mesh, and a caller holding both across that boundary
        # gets a reference cloud's normals against the mesh's node indices. Mesh-free normals
        # are computed per draw in `_draw_geometry_points`, which cannot go stale.

    _REFERENCE_INTERIOR = 4096  #: reference-cloud size for an interior tag (not the collocation count)
    _REFERENCE_BOUNDARY = 1024  #: reference-cloud size for a boundary tag

    def _is_geometry_tag(self, tag: str) -> bool:
        return self.__dict__.get("_mesh") is None and tag in self.__dict__.get("_geometry_tags", {})

    def _predicate_agrees_with_geometry_face(self, name, where):
        """Fraction of the geometry region ``name``'s own points that ``where`` accepts, or ``None``.

        ``None`` means "could not tell" -- no lazy plan, an unclassifiable region, a predicate that
        raises on these coordinates -- and the caller then does not refuse. Deciding this by drawing
        from the face is the same measured-not-assumed approach as
        :meth:`_classify_predicate_region`: the predicate's source cannot be inspected, but what it
        accepts can be.
        """
        import numpy as _np

        try:
            entry = (self.__dict__.get("_geometry_tags") or {}).get(name)
            if entry is None or self.__dict__.get("_lazy_plan") is None:
                return None
            kind, gname = entry
            pts, _n = self._draw_geometry_points(kind, gname, None, 256, _np.random.default_rng(0), False)
            pts = _np.asarray(pts)
            if pts.size == 0:
                return None
            cols = [pts[:, i] for i in range(min(int(self.dimension), pts.shape[1]))]
            keep = _np.asarray(where(*cols))
            if keep.shape != (pts.shape[0],):
                return None
            return float(_np.count_nonzero(keep)) / float(pts.shape[0])
        except Exception:  # noqa: BLE001 -- "cannot tell" must never break tagging
            return None

    def _classify_predicate_region(self, where):
        """Is ``where`` selecting a slice of the boundary, or a lump of the interior?

        Decided by measurement, not by inspecting the lambda: draw from both and see which one it
        actually accepts. A boundary predicate (``x < 1e-6``) matches boundary points and almost no
        interior ones; an interior predicate (a disc) matches interior points. Getting this wrong is
        what makes a boundary tag silently unsamplable, so it is settled here rather than left to
        an empty rejection loop to discover.
        """
        # once the mesh is built the mesh-free plan is consumed; the shape it came from is kept
        plan = self.__dict__.get("_lazy_plan") or self.__dict__.get("_shape_plan")
        dim = int(self.dimension)
        rng = np.random.default_rng(0)
        inner = plan.sample_interior(self._GEOMETRY_PILOT, rng)
        edge, _nrm = plan.sample_boundary(self._GEOMETRY_PILOT, rng)
        hit_in = float(np.mean(np.asarray(where(*[inner[:, i] for i in range(dim)])).reshape(-1)))
        hit_on = float(np.mean(np.asarray(where(*[edge[:, i] for i in range(dim)])).reshape(-1)))
        # a region with volume is picked up by the interior draw; a zero-measure slice of the
        # boundary is not, however much of the boundary it covers
        return "boundary" if (hit_on > 10.0 * max(hit_in, 1e-4)) else "interior"

    def _draw_geometry_points(self, kind, name, predicate, n, rng, want_normals):
        """``(points, normals_or_None)`` for one geometry tag: draw, filter, repeat until ``n``.

        Filtering after the draw is what keeps a named or predicate-restricted region uniform --
        the survivors of a uniform draw over the whole boundary are uniform over the part kept.
        """
        from ..geometry.naming import _classify

        # once the mesh is built the mesh-free plan is consumed; the shape it came from is kept
        plan = self.__dict__.get("_lazy_plan") or self.__dict__.get("_shape_plan")
        dim = int(self.dimension)
        pts_out, nrm_out, have = [], [], 0
        for _ in range(10_000):
            batch = max(4 * (n - have), 256)
            if kind == "interior":
                pts, nrm = plan.sample_interior(batch, rng), None
            else:
                pts, nrm = plan.sample_boundary(batch, rng)
            keep = np.ones(len(pts), dtype=bool)
            if name is not None:  # an auto-named slice of the boundary
                keep &= np.array(
                    [(_classify(plan._node, float(p[0]), float(p[1]), float(p[2])) or (None, None))[1] == name for p in pts]
                )
            if predicate is not None:
                keep &= np.asarray(predicate(*[pts[:, i] for i in range(dim)])).reshape(-1).astype(bool)
            if keep.any():
                pts_out.append(pts[keep])
                if nrm is not None:
                    nrm_out.append(nrm[keep])
                have += int(keep.sum())
            if have >= n:
                pts = np.concatenate(pts_out)[:n]
                nrm = np.concatenate(nrm_out)[:n] if (want_normals and nrm_out) else None
                return pts[:, :dim], (None if nrm is None else nrm[:, :dim])
        raise RuntimeError(
            f"could not draw {n} points for '{name or kind}' (got {have}). The region the tag "
            f"names appears to be empty on this geometry."
        )

    def _geometry_sample_rng(self):
        """The generator geometry sampling draws from: reproducible per domain, and advancing.

        Seeded once and then carried, so a run repeats exactly while successive draws on the same
        domain still differ -- the resampling strategies rely on the second property and every test
        that measures a sampled distribution relies on the first. This was `default_rng()`, i.e. OS
        entropy, and nothing a caller could do made it repeat: `test_burgers_rad_...` drew a
        different working set every run, its starting mean |x| wandered between 0.47 and 0.53 here
        and 0.446 on CI, and the drop it asserts rode that spread from 0.25 down to 0.08 -- through
        a threshold of 0.10. The reference clouds below were already pinned for the same reason.
        """
        rng = getattr(self, "_sample_rng", None)
        if rng is None:
            rng = np.random.default_rng(0)
            self._sample_rng = rng
        return rng

    def _sample_geometry_tag(self, tag, source_tag, n_samples, normals, batch_count, apply_time_value):
        """Fill ``context[tag]`` from the geometry, in the ``(B, T, N, D)`` layout ``sample`` uses."""
        kind, name = self._geometry_tags[source_tag]
        predicate = self._tag_predicates.get(source_tag)
        if name is not None or kind == "boundary":
            kind = "boundary"
        rng = self._geometry_sample_rng()
        want_normals = bool(normals) and kind == "boundary"
        if normals and kind != "boundary":
            raise ValueError(f"normals are only available on a boundary tag, and '{source_tag}' is interior.")
        per_batch = [
            self._draw_geometry_points(kind, name, predicate, n_samples, rng, want_normals) for _ in range(batch_count)
        ]
        spatial = np.stack([p for p, _n in per_batch], axis=0)  # (B, N, D) — independent per batch row
        n_time = 1
        if self._is_time_dependent and self.time is not None:
            n_time = int(np.asarray(getattr(self, "_time_points", [0.0])).shape[0])
        arr = np.broadcast_to(spatial[:, None, :, :], (batch_count, n_time, spatial.shape[1], spatial.shape[2]))
        self.context[tag] = apply_time_value(tag, arr.copy())
        if want_normals and per_batch[0][1] is not None:
            nrm = np.stack([n for _p, n in per_batch], axis=0)
            self.context[f"n_{tag}"] = np.broadcast_to(
                nrm[:, None, :, :], (batch_count, int(np.asarray(self.context[tag]).shape[1]), *nrm.shape[1:])
            ).copy()

    def _materialize_tag_pool(self, name, where):
        """Populate ``_mesh_pool[name]`` with the spatial points (interior + boundary) satisfying
        ``where`` -- so ``variable(name)`` can sample it. Spatial coords only; on a time-dependent
        domain the same spatial selection is carried at every time level."""
        dim = self.dimension
        pools = {k: np.asarray(self._mesh_pool[k]) for k in ("interior", "boundary") if k in self._mesh_pool}
        time_dep = bool(self._is_time_dependent and self.time is not None)
        n_time = int(self.time[2]) if time_dep else 0

        if pools:
            # Meshed: keep the existing mesh nodes (interior + boundary) satisfying the predicate.
            ref = pools.get("interior", next(iter(pools.values())))
            time_dep = ref.ndim >= 3 or time_dep
            n_time = ref.shape[0] if ref.ndim >= 3 else n_time
            spatial = lambda a: (a[0] if a.ndim >= 3 else a)[:, :dim]  # noqa: E731  time-invariant coords
            cand = np.unique(np.concatenate([spatial(a) for a in pools.values()], axis=0), axis=0)
        else:
            # Mesh-free: rejection-sample the domain geometry, then filter by the predicate, so the
            # PINN sampler can draw from the region each step (subsampling this candidate pool).
            sampler = getattr(self, "_sample_points_in_polygon", None)
            geom = getattr(self, "_active_geometry", None)
            if sampler is None or geom is None:
                return  # cannot materialise yet; nothing to sample from
            cand = np.asarray(sampler(geom, 8000))[:, :dim]

        mask = np.asarray(where(*[cand[:, i] for i in range(dim)])).reshape(-1).astype(bool)
        sel = cand[mask]
        if time_dep and n_time > 0:
            self._mesh_pool[name] = np.broadcast_to(sel[None], (n_time, sel.shape[0], dim)).copy()
        else:
            self._mesh_pool[name] = sel

    def assemble_weak_form(self, expr, **kwargs):
        """Assemble a symbolic weak-form expression into a VPINN GroupedAssembly."""
        from ..utils.solver.weak_form import assemble_weak_form

        return assemble_weak_form(self, expr, **kwargs)

    # Generators
    def _structured_grid_setup(self, shape):
        """Resolve a :meth:`jno.shape.structured` plan into a lattice constructor.

        Returns ``(constructor, grid_meta)`` where ``constructor(geo) -> (meshio.Mesh, dim, ds)`` builds
        the regular grid over the rectangle (:meth:`Geometries.equi_distant_rect`) or box
        (:meth:`Geometries.equi_distant_box`) — the ``left/right/bottom/top[/front/back]`` +
        ``boundary`` + ``interior`` cell sets come with it — and ``grid_meta`` is the
        ``{"shape": (Nx, Ny[, Nz]), "spacing": (hx, hy[, hz]), "origin": (...)}`` descriptor stamped
        onto ``mesh_connectivity["grid"]`` and exposed as :attr:`domain.grid`. That is the key
        ``jno.fdm``'s kernels read to take the assembly-free 5-/7-point-stencil path (node order
        ``idx = ((i·Ny + j)·Nz + k)``).

        The cell comes from the plan's own :meth:`jno.shape.quad` choice: a lattice is the one 3-D plan
        that CAN be hex-meshed, so ``.structured().quad()`` is how a hexahedral mesh is spelled.

        Refuses by name rather than falling back to gmsh — a caller who then reads ``domain.grid`` or
        expects hexes would otherwise fail somewhere else, having silently solved on another mesh.
        """
        from ..geometry.primitives import Box, Rect

        node = getattr(shape, "_node", None)
        prim = node[1] if (isinstance(node, tuple) and node and node[0] == "leaf") else None
        if prim is None and isinstance(node, tuple) and node and node[0] in ("regions", "cut", "fuse", "inter"):
            return self._rectilinear_setup(shape)
        if not isinstance(prim, (Rect, Box)):
            _what = (
                f"a {type(prim).__name__.lower()}"
                if prim is not None
                else ("no plan at all" if node is None else f"a {node[0]!r} plan")
            )
            raise NotImplementedError(
                f"shape.structured() needs a single axis-aligned rect/box; this is {_what}. Mesh it "
                "unstructured (drop .structured()), or decompose it into mapped blocks. Cut-cell and "
                "transfinite/swept structured meshing are planned."
            )
        if int(getattr(shape, "_mesh_order", 1)) > 1:
            raise NotImplementedError(
                "shape.structured().curved() is not supported: a curved lattice cell is a 9-/27-node "
                "block the lattice builder does not emit. Use .curved() on an unstructured plan, or "
                "raise the BASIS order instead (jno.fem(..., order=2) on a straight mesh)."
            )
        cells = shape.cell_choices()
        if len(cells) > 1:
            raise NotImplementedError(
                f"shape.structured(): this plan asks for more than one cell type ({', '.join(sorted(cells))})."
            )
        tensor = "quad" in cells

        size = getattr(shape, "_size", None)
        counts = tuple(getattr(shape, "_structured", ()) or ())
        if not counts:
            if callable(size):
                raise NotImplementedError(
                    "shape.structured() derives its cell counts from the shape's size=, and a spatially "
                    "varying size=<callable> (a graded mesh) has no single count. Pass explicit counts "
                    "-- .structured(n=32) or .structured(n=(32, 16)) -- or drop .structured()."
                )
            h = float(size) if isinstance(size, (int, float)) and size > 0 else 0.1
            if not (isinstance(size, (int, float)) and size > 0):
                self.log.info(f"shape.structured(): no scalar size= on the shape; defaulting to spacing h={h}.")
        else:
            h = None

        def _axis(lo, hi, i):
            """``(lo, hi, n_cells)``; >= 2 cells so the 3-point edge stencil is defined."""
            a, b = sorted((float(lo), float(hi)))
            n = counts[i] if counts else int(round((b - a) / h))
            return a, b, max(2, int(n))

        if isinstance(prim, Rect):
            x_lo, x_hi, nx = _axis(prim.x0, prim.x1, 0)
            y_lo, y_hi, ny = _axis(prim.y0, prim.y1, 1)
            constructor = Geometries.equi_distant_rect(
                x_range=(x_lo, x_hi), y_range=(y_lo, y_hi), nx=nx, ny=ny, cell="quad" if tensor else "triangle"
            )
            grid_meta = {
                "shape": (nx + 1, ny + 1),
                "spacing": ((x_hi - x_lo) / nx, (y_hi - y_lo) / ny),
                "origin": (x_lo, y_lo),
            }
        else:  # Box (3-D)
            x_lo, x_hi, nx = _axis(prim.x0, prim.x1, 0)
            y_lo, y_hi, ny = _axis(prim.y0, prim.y1, 1)
            z_lo, z_hi, nz = _axis(prim.z0, prim.z1, 2)
            constructor = Geometries.equi_distant_box(
                x_range=(x_lo, x_hi),
                y_range=(y_lo, y_hi),
                z_range=(z_lo, z_hi),
                nx=nx,
                ny=ny,
                nz=nz,
                cell="hex" if tensor else "tetra",
            )
            grid_meta = {
                "shape": (nx + 1, ny + 1, nz + 1),
                "spacing": ((x_hi - x_lo) / nx, (y_hi - y_lo) / ny, (z_hi - z_lo) / nz),
                "origin": (x_lo, y_lo, z_lo),
            }

        # A named single-region plan (`rect.name("steel").attach(k=2.0)`) gets its region as a mesh tag
        # on the gmsh path, and the lattice builders know nothing about region names -- so without this
        # `d.k` resolved but `d.variable("steel")` did not. The plan is one primitive, so the region IS
        # the whole interior.
        region = getattr(shape, "_region_name", None)
        if region is not None:
            _inner = constructor

            def constructor(geo, _inner=_inner, _name=str(region)):  # noqa: F811
                mesh, dim, ds = _inner(geo)
                mesh.cell_sets[_name] = [np.asarray(b, dtype=np.int64) for b in mesh.cell_sets["interior"]]
                return mesh, dim, ds

        return constructor, grid_meta

    def _rectilinear_setup(self, shape):
        """A :meth:`jno.shape.structured` plan of several axis-aligned rects/boxes: a rectilinear lattice
        (:mod:`jno.domain.lattice`). Every primitive face is a grid plane and each slab between two planes
        is spaced at the finest region size it crosses, so interfaces are exact and opposite faces match.
        Returns ``(constructor, None)``: the spacing is not uniform, so there is no ``domain.grid`` for the
        finite-difference stencils (``jno.fdm`` assembles on the mesh instead)."""
        from . import lattice

        if int(getattr(shape, "_mesh_order", 1)) > 1:
            raise NotImplementedError(
                "shape.structured().curved() is not supported: a lattice of straight boxes has nothing to curve. "
                "Raise the basis order instead (order=2 on the field)."
            )
        if getattr(shape, "_structured", ()):
            raise ValueError(
                f"shape.structured(n={shape._structured!r}) on a plan of several boxes: cell counts cannot say which "
                "slab between two box faces gets how many cells. Set the spacing with each region's size= "
                "(`.size(h)` / `.sized(h)`) and call .structured() without n."
            )
        lattice.check_plan(shape)
        cells = shape.cell_choices()
        if len(cells) > 1:
            raise NotImplementedError(
                f"shape.structured(): this plan asks for more than one cell type ({', '.join(sorted(cells))})."
            )
        tensor = "quad" in cells
        if shape._node[0] == "regions" or getattr(shape, "_region_name", None) is not None:
            items = tuple(shape._region_items())
        else:
            items = ((None, shape),)
        default_h = 0.1
        if not any(s is not None for _p, s, _k in shape.leaves()):
            self.log.info(f"shape.structured(): no size= anywhere in the plan; defaulting to spacing h={default_h}.")
        axes, _owner = lattice.lattice_axes(shape, items, default_h, getattr(shape, "_grading", None))
        cell = ("hex" if tensor else "tetra") if int(shape.dim) == 3 else ("quad" if tensor else "triangle")
        self.log.info(
            "shape.structured(): rectilinear lattice "
            + " x ".join(str(len(x) - 1) for x in axes)
            + f" cells ({cell}), spacing {min(np.diff(x).min() for x in axes):.3g}..{max(np.diff(x).max() for x in axes):.3g}"
        )

        def constructor(geo, _axes=axes, _items=items, _cell=cell):
            return lattice.lattice_mesh(_axes, _items, _cell)

        return constructor, None

    def _generate_mesh(self, geometry_func: Callable, algorithm: int):
        """Generate mesh using PyGmsh."""
        import pygmsh

        explicit_dim = None

        with pygmsh.geo.Geometry() as geo:
            mesh, explicit_dim, ds = geometry_func(geo)

            if not isinstance(mesh, meshio.Mesh):
                mesh = geo.generate_mesh(dim=explicit_dim, algorithm=algorithm, verbose=False)

        self.mesh = mesh
        self.dimension = explicit_dim
        self.ds = ds

    def _drop_orphan_nodes(self, mesh):
        """Compact out mesh points that support no finite element (mesh hygiene).

        gmsh routinely emits geometry-construction points -- circle/arc centres, spline control
        points -- as isolated 0-D ``vertex`` cells. Such a node supports no basis function: it sits
        in the DOF vector as a zero row/column, making the assembled operator singular. The correct
        fix is to remove it (not to pin it). So: keep only the >=1-D cell blocks (line/triangle/tetra
        -- the ones FEM assembles over), drop the 0-D ``vertex``/``point`` blocks, and compact any
        node then left unreferenced. Renumbering is transparent to boundary regions -- physical
        groups / ``cell_sets`` index *cells*, and a dropped node was in none of the kept ones.
        Returns the mesh unchanged when there is nothing to remove.
        """
        import meshio

        pts = np.asarray(getattr(mesh, "points", None))
        if pts is None or pts.size == 0 or not mesh.cells:
            return mesh
        # In a 1-D domain the boundary *is* its endpoint vertices, so the 0-D block is a real
        # boundary region (named left/right), not a construction-point orphan -- keep it. Only in
        # >=2-D are stray vertex/point cells the singular geometry-construction points to drop.
        drop_types = () if getattr(self, "dimension", None) == 1 else ("vertex", "point")
        keep_blocks = [i for i, cb in enumerate(mesh.cells) if cb.type not in drop_types]
        fem_cells = [mesh.cells[i] for i in keep_blocks]
        if not fem_cells:
            return mesh
        # "which nodes are referenced" is a membership question, so it is a scatter into a flag
        # array (O(n)), not a sort (O(n log n)): np.unique over 3.1M connectivity entries cost
        # 0.29 s of a 26.7 s build to answer it. flatnonzero already returns them in order.
        seen = np.zeros(len(pts), dtype=bool)
        for cb in fem_cells:
            seen[np.asarray(cb.data).reshape(-1)] = True
        keep = np.flatnonzero(seen).astype(np.int64)
        if keep.size == len(pts) and len(keep_blocks) == len(mesh.cells):
            return mesh  # every node supports an element and there are no 0-D blocks -> nothing to do
        remap = np.full(len(pts), -1, dtype=np.int64)
        remap[keep] = np.arange(len(keep), dtype=np.int64)
        cells = [meshio.CellBlock(cb.type, remap[np.asarray(cb.data)]) for cb in fem_cells]
        # cell_sets / cell_data are lists parallel to mesh.cells -> keep only the surviving blocks
        sub = lambda d: {k: [v[i] for i in keep_blocks] for k, v in (d or {}).items()}
        point_data = {k: np.asarray(v)[keep] for k, v in (mesh.point_data or {}).items()}
        n_dropped = len(pts) - len(keep)
        if n_dropped:
            self.log.info(f"Dropped {n_dropped} orphan mesh node(s) (geometry-construction points, no element)")
        return meshio.Mesh(
            pts[keep],
            cells,
            cell_sets=sub(mesh.cell_sets),
            cell_data=sub(mesh.cell_data),
            field_data=mesh.field_data,
            point_data=point_data,
        )

    def _apply_mesh(self, mesh) -> None:
        """Run the post-mesh pipeline on a freshly attached mesh.

        Extracts boundary indices into ``_boundary_registry`` and (if
        ``compute_mesh_connectivity`` is set) builds ``mesh_connectivity``.
        Shared by the mesh-backed ``domain.__init__`` path and by
        ``PolygonDomain.build_mesh``.

        Attaching a mesh RETIRES a pending deferred plan: the caller has supplied the mesh the plan
        would have produced, so leaving the plan in place would let the next read of ``.mesh`` build
        over the top of it and hand back the generated mesh instead of the attached one. The
        deferred build pops the plan itself before it calls here (it is mid-build, and re-entering
        would recurse); this covers every other caller, which is the path a test or a user takes
        when it swaps a mesh in by hand.
        """
        self.__dict__.pop("_lazy_plan", None)
        if mesh is None:
            boundary_indices = np.asarray([], dtype=np.int64)
        else:
            _refuse_empty_mesh(mesh, int(self.dimension))
            named_points = _named_point_groups(mesh)
            if not getattr(self, "_keep_orphan_nodes", False):
                mesh = self._drop_orphan_nodes(mesh)
            _refuse_mixed_cells(mesh, int(self.dimension))
            # AFTER `_drop_orphan_nodes`, which renumbers nodes, and BEFORE the tag machinery, so a
            # derived tag goes through exactly the same path as one the file defined.
            mesh, _named, _added = _derive_region_cell_sets(mesh, int(self.dimension))
            if _named:
                self.log.info(f"Mesh physical groups {_named}")
            if _added:
                self.log.info(f"Derived mesh regions {_added} (not defined by the file)")
            self.mesh = mesh
            boundary_indices = self._extract_points_from_mesh(mesh)
            for _name, _xyz in named_points.items():
                # A physical point is a mesh node only when an element uses it; a named construction
                # point that no element touches is no node, and says so rather than vanishing.
                from scipy.spatial import cKDTree

                _p = np.asarray(mesh.points)[:, : self.dimension]
                _d, _ = cKDTree(_p).query(_xyz[:, : self.dimension])
                if (_d > 1e-9 * max(1.0, float(np.linalg.norm(np.ptp(_p, axis=0))))).any():
                    self.log.warning(f"Mesh point group {_name!r} names a point that no element uses; it is not a tag")
                    continue
                self._register_node_region(_name, _xyz)
            # Deferred: the pools are a precompute for in-JIT collocation sampling, and building them
            # was 0.45 s of a 4.1 s build at 4.2M nodes (measured) for a dict no caller reads yet.
            # `_simplex_pools` builds them on first access, so the capability costs nothing until used.
            self._simplex_pools_built = False

        if mesh is not None and self.compute_mesh_connectivity:
            # A structured grid repeats one voxel's cells everywhere (2 triangles per square, 6 Kuhn
            # tetrahedra per cube, 1 quad/hex), so its quality line needs only the first block.
            congruent = None
            if getattr(self, "_structured_grid", None) is not None:
                kinds = {c.type for c in mesh.cells}
                congruent = 6 if "tetra" in kinds else 2 if "triangle" in kinds and self.dimension == 2 else 1
            self.mesh_connectivity, msg = self._preprocess_mesh_connectivity(
                mesh, self.dimension, boundary_indices, congruent_cells=congruent
            )
            self.log.info(msg)

    def _reset_custom_tag_state(self) -> None:
        """Drop the **mesh-dependent** state of predicate-tagged regions so a re-tag on a freshly
        attached mesh re-derives them cleanly instead of layering onto stale entries from the old
        mesh. Called on remesh (see ``_domain_from_arrays``): the spatial predicates
        (``_tag_predicates``) are KEPT so callers re-materialize via ``tag(name, pred)``.

        Without this, re-tagging a surface region (Neumann / Robin / absorbing) on top of its stale
        boundary-region entry corrupts the assembled flux term -- e.g. an absorbing box's source
        collapses after the first remesh -- which silently breaks any field-parameter adaptive
        inverse-design loop.
        """
        names = set(getattr(self, "_tag_predicates", {}))
        if not names:
            return
        for attr in ("_boundary_regions", "tag_indices", "normals_by_tag", "_mesh_pool"):
            store = getattr(self, attr, None)
            if isinstance(store, dict):
                for n in names:
                    store.pop(n, None)
        ctx = getattr(self, "context", None)
        if isinstance(ctx, dict):
            for n in names:
                ctx.pop(n, None)
                ctx.pop(f"n_{n}", None)
        amt = getattr(self, "avaiable_mesh_tags", None)
        if isinstance(amt, list):
            self.avaiable_mesh_tags = [t for t in amt if t not in names]

    def refine(self, vertex_size, **mmg_options):
        """Locally remesh **in place** to a per-vertex target edge size (metric-based).

        ``vertex_size`` is a ``(n_vertices,)`` array giving the desired edge length at
        each current mesh vertex, or an ``(n_vertices, 3)`` **anisotropic** metric tensor
        (e.g. from ``hessian_metric``) that also orients the refinement; the mesh is adapted
        (via Mmg) so it is equidistributed, refining where it shrinks.  Geometric corners
        are preserved.
        Spatial tag predicates (``domain.tag(...)``) survive, so ``jno.fem`` conditions
        bound to a tag resolve geometrically on the new nodes.  Returns ``self``.

        This is the mesh-modification primitive behind ``FEM.solve(adapt=...)``; call it
        directly to apply a hand-built size field.  Requires the optional ``mmgpy``
        dependency (``pip install mmgpy``).
        """
        from ..utils.solver.fem_adapt import remesh_with_mmg

        remesh_with_mmg(self, vertex_size, copy=False, **mmg_options)
        return self

    def _remesh_periodic(self, pairs) -> bool:
        """Re-mesh IN PLACE from the stored ``jno.shape`` geometry, making the named opposite-face ``pairs``
        (``[(main, secondary), ...]``) conforming via gmsh ``setPeriodic`` — so a Nédélec (edge) field's
        per-edge DOFs line up one-to-one across the periodic faces. Inferred from the constraint list (the
        periodic ties), never requested explicitly. Idempotent: returns ``False`` (a no-op) when the domain
        is not ``shape``-backed (a user-supplied conforming mesh is used as-is) or the pairs are already
        applied; ``True`` after a re-mesh."""
        from ..geometry.shape import shape as _shape

        src = getattr(self, "_constructor_source", None)
        if not isinstance(src, _shape):
            return False  # no geometry to re-mesh; rely on the mesh as given (fails loudly if non-conforming)
        want = frozenset(frozenset(p) for p in pairs)
        if want <= getattr(self, "_periodic_meshed", frozenset()):
            return False  # already conforming for these face pairs
        if getattr(src, "_structured", None) is not None:
            # A lattice already matches node for node across opposite faces (the same planes, the same
            # diagonals); a gmsh re-mesh here would silently replace the structured mesh with a free one.
            self._periodic_meshed = getattr(self, "_periodic_meshed", frozenset()) | want
            return False
        from ..geometry.emit import build as _emit_build

        mesh, _dim, ds = _emit_build(src, periodic=list(pairs))
        self.mesh, self.ds = mesh, ds
        if hasattr(self, "_reset_custom_tag_state"):
            self._reset_custom_tag_state()
        self._apply_mesh(mesh)
        for name, pred in list(getattr(self, "_tag_predicates", {}).items()):  # re-materialize predicate tags
            self.tag(name, pred)
        if getattr(self, "_is_time_dependent", False) and self.time is not None:
            self._add_time_dimension(*self.time)  # re-broadcast the fresh (N, D) tags across time (idempotent)
        self._periodic_meshed = getattr(self, "_periodic_meshed", frozenset()) | want
        self.log.info(f"Re-meshed periodic (conforming) for face pairs {sorted(tuple(sorted(p)) for p in pairs)}")
        return True

    def tag_facets(self, name: str):
        """A tag's boundary facets as ``(n_facets, n_nodes_per_facet)`` node ids, or ``None``.

        The facets of a tag live in one of three stores according to how many nodes they have:
        2 (an edge), 3 (a triangular face), or 4 (a hexahedron's quadrilateral face). Which one
        depends on the *cell* the mesh is built from, not on the dimension — a 3-D mesh has
        triangular faces if it is tetrahedral and quadrilateral ones if it is hexahedral — so
        callers ask here instead of picking a store by dimension, which is what silently returned
        nothing for a hexahedral mesh.
        """
        if self._needs_mesh_now():
            self._build_deferred_mesh()  # facets are node ids into a mesh; the geometry has none
        for store in getattr(self, "_tag_facet_stores", ("_tag_edges", "_tag_triangles", "_tag_quads")):
            facets = (getattr(self, store, {}) or {}).get(name)
            if facets is not None and len(facets):
                return np.asarray(facets)
        return None

    @property
    def _simplex_pools(self) -> Dict[str, SimplexPool]:
        """The tags' collocation-sampling pools, built on first read.

        Building them walks every tag's facets, which cost 0.45 s of a 4.1 s domain build at 4.2M nodes
        (measured) -- paid by every build, while the dict is consulted only by a caller that samples a
        tag. Reading it here gives the same pools, at the moment they are wanted."""
        if not self._simplex_pools_built:
            self._simplex_pools_built = True
            self._build_simplex_pools()
        return self._simplex_pool_store

    @_simplex_pools.setter
    def _simplex_pools(self, value: Dict[str, SimplexPool]) -> None:
        self._simplex_pool_store = value
        self._simplex_pools_built = True

    def _lattice_boundary_nodes(self, points):
        """Which nodes lie on the boundary, in closed form, or ``None`` when this domain is not a full
        lattice.

        A full tensor grid fills its bounding box, so a node is on the boundary exactly when one of its
        coordinates is that axis' first or last -- the coordinates come from a ``linspace``, so the
        comparison is exact. The guard is ``prod(shape) == n_points``: a lattice MASKED to some other
        shape has boundary nodes strictly inside the bounding box, and a predicate that missed them would
        drop real boundary faces rather than merely fail to prune.

        It only ever prunes (:func:`jno.utils.solver.fem_facets._boundary_faces` counts what survives),
        so the faces, their order and their normals are exactly what the unpruned count gives.
        """
        grid = getattr(self, "_structured_grid", None)
        if not grid:
            return None
        shape = tuple(int(s) for s in grid.get("shape", ()) or ())
        dim = int(self.dimension)
        if len(shape) != dim or int(np.prod(shape)) != len(points):
            return None
        on = np.zeros(len(points), dtype=bool)
        for axis in range(dim):
            col = np.asarray(points)[:, axis]
            on |= (col == col.min()) | (col == col.max())
        return on

    def _build_simplex_pools(self) -> None:
        """Populate ``self._simplex_pools`` from ``_tag_edges`` / ``_tag_triangles``.

        (Tags whose facets are quadrilaterals — a hexahedral mesh's boundary — get no pool: the
        pools are barycentric, and sampling a quad needs a bilinear map. They are refused where
        they are used rather than silently sampled as if they were triangles.)

        See also :meth:`tag_facets`, which returns a tag's facets whatever their node count.

        Runs after ``_extract_points_from_mesh`` so the per-tag cell-membership
        tables are filled in.  For each mesh tag we materialise a
        ``SimplexPool``:

        * ``_tag_triangles[tag]`` (dim-2 interior) → V=3 barycentric pool.
        * ``_tag_edges[tag]`` (1-D interior or 2-D boundary) → V=2 lerp pool;
          if the tag has a per-point normal in ``normals_by_tag`` we average
          the two endpoint normals to get a per-segment normal.  Falls back to
          a geometric normal (rotate the segment vector 90° and pick the
          half-space pointing away from the mesh centroid) when no per-point
          normals are available.

        Existing pools for tags not touched by the current mesh (e.g. the
        Shapely-side pools that ``PolygonDomain._register_*_tag`` populated
        before a later ``build_mesh()``) are left intact — only tags present
        in ``_tag_triangles`` / ``_tag_edges`` are overwritten.
        """
        points = getattr(self, "points", None)
        if points is None or len(points) == 0:
            return
        points_d = points[:, : self.dimension]
        mesh_centroid = points_d.mean(axis=0) if len(points_d) else None

        # Track which tags get a triangle pool in this build so the segment
        # loop knows to skip them (a tag with both triangles + boundary edges
        # is sampled as an interior — boundary edges are auxiliary).
        triangle_tags_this_build: set = set()

        # 2-D interior tags (triangle pool, no normals).
        for tag, tri_indices in self._tag_triangles.items():
            tri_coords = points_d[tri_indices]
            if tri_coords.ndim == 3 and tri_coords.shape[1] == 3 and tri_coords.shape[2] == 2:
                self._simplex_pool_store[tag] = SimplexPool.from_triangles(tri_coords)
                triangle_tags_this_build.add(tag)

        # 1-D interior + 2-D boundary tags (segment pool, with normals on dim=2).
        for tag, edge_indices in self._tag_edges.items():
            if tag in triangle_tags_this_build:
                continue  # this tag is being sampled as an interior
            seg_coords = points_d[edge_indices]
            if seg_coords.ndim != 3 or seg_coords.shape[1] != 2:
                continue

            normals = None
            if self.dimension == 2 and mesh_centroid is not None:
                vectors = seg_coords[:, 1, :] - seg_coords[:, 0, :]
                lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
                lengths = np.where(lengths > 0, lengths, 1.0)
                tangents = vectors / lengths
                cand = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)
                midpoints = 0.5 * (seg_coords[:, 0, :] + seg_coords[:, 1, :])
                outward = midpoints - mesh_centroid
                flip = (cand * outward).sum(axis=-1) < 0.0
                cand[flip] *= -1.0
                normals = cand.astype(np.float32)

            self._simplex_pool_store[tag] = SimplexPool.from_segments(seg_coords, normals=normals)

    @staticmethod
    def _cells_of(block_data, indices, offset):
        """Rows of ``block_data`` picked out by global cell ``indices`` less ``offset``, in order.

        The Python loop this replaces ran once per CELL, and the interior tag names every cell in the
        mesh: a 1.03M-triangle 2-D mesh paid 1.03M ``set.update`` calls and built 1.03M tuples only to
        hand them straight back to ``np.array`` -- 1.05 s of a 26.7 s build. Out-of-range indices are
        dropped rather than raising, exactly as the loop's bounds test did.
        """
        data = np.asarray(block_data)
        local = np.asarray(indices, dtype=np.int64).reshape(-1) - int(offset)
        return data[local[(local >= 0) & (local < len(data))]]

    def _extract_points_from_mesh(self, mesh):
        """Extract points and normals from mesh and organize by tag."""
        points = mesh.points[:, : self.dimension]
        self.points = points
        self._mesh_pool = {}
        self._boundary_registry = {}
        self._interface_registry: Dict[str, Dict[str, Any]] = {}
        self.tag_indices = {}
        self._tag_edges = {}
        self._tag_triangles = {}
        self._tag_quads = {}
        self._boundary_regions = {}

        if self.dimension > 1:
            boundary_normals, boundary_indices = self.get_boundary_normals(
                mesh, boundary_nodes=self._lattice_boundary_nodes(points)
            )
            boundary_normals = boundary_normals[:, : self.dimension]
        else:
            left_boundary = np.where(points[:, 0] == np.min(points[:, 0]))[0]
            right_boundary = np.where(points[:, 0] == np.max(points[:, 0]))[0]

            boundary_indices = np.stack([left_boundary, right_boundary]).flatten()

            boundary_normals = np.array([[-1], [1]])

        # node id -> row in ``boundary_normals``, as a lookup ARRAY rather than a dict: it is read
        # once per point of every tag, and the interior tag holds every node in the mesh. A later
        # duplicate wins, exactly as it did when this was a dict comprehension.
        normal_pos_of = np.full(len(points), -1, dtype=np.int64)
        if len(boundary_indices):
            normal_pos_of[np.asarray(boundary_indices, dtype=np.int64)] = np.arange(len(boundary_indices))

        if hasattr(mesh, "cell_sets") and mesh.cell_sets:
            # Compute cumulative offsets: cell_sets may use global cell indices
            block_offsets = {}
            cumulative = 0
            for b_idx, cell_block in enumerate(mesh.cells):
                block_offsets[(b_idx, cell_block.type)] = cumulative
                cumulative += len(cell_block.data)

            # Also build a per-type offset map for easier lookup
            type_to_blocks = {}
            for b_idx, cell_block in enumerate(mesh.cells):
                if cell_block.type not in type_to_blocks:
                    type_to_blocks[cell_block.type] = []
                type_to_blocks[cell_block.type].append((b_idx, cell_block))

            for name, cell_data in mesh.cell_sets.items():
                if name.startswith("gmsh:"):
                    continue

                self.avaiable_mesh_tags.append(name)

                # lists of ARRAYS (one per contributing block), concatenated below
                tag_point_blocks: List[np.ndarray] = []
                tag_edge_blocks: List[np.ndarray] = []
                tag_tri_blocks: List[np.ndarray] = []
                tag_quad_blocks: List[np.ndarray] = []  # a hexahedron's boundary face
                # A tag backed by volume cells (the spatial-fill element for this dimension) is a
                # region/interior, never a boundary — so it must not pick up PCA "boundary" normals
                # (that would mislabel an interior sub-region as a boundary tag). The test is on the
                # TYPE of each block the tag selects, not on its position: gmsh writes the facet
                # blocks before the volume blocks, so a material that does not touch the outer
                # boundary was registered as a boundary when only block 0 was checked. Point clouds
                # (vertex blocks) are not volume-filling, so they still get PCA normals.
                # A dimension has more than one space-filling cell: 2-D is a triangle OR a quad,
                # 3-D a tet OR a hexahedron. Testing against a single simplex name made every cell
                # of a tensor-product mesh look like a facet, so its volume region was never
                # recognised as one.
                _vol_elems = {1: ("line",), 2: ("triangle", "quad"), 3: ("tetra", "hexahedron")}.get(self.dimension, ())
                has_volume_cells = False

                if isinstance(cell_data, dict):
                    for cell_type, indices in cell_data.items():
                        if len(indices) == 0:
                            continue

                        # Handle vertex (point) cells specially
                        if cell_type == "vertex":
                            for b_idx, cell_block in enumerate(mesh.cells):
                                if cell_block.type == "vertex":
                                    sel = self._cells_of(cell_block.data, indices, block_offsets.get((b_idx, "vertex"), 0))
                                    if len(sel):  # vertex data contains the point index
                                        tag_point_blocks.append(sel.reshape(len(sel), -1)[:, 0])
                        else:
                            if _base_cell_type(cell_type) in _vol_elems:
                                has_volume_cells = True
                            for b_idx, cell_block in enumerate(mesh.cells):
                                if cell_block.type == cell_type:
                                    sel = self._cells_of(cell_block.data, indices, block_offsets.get((b_idx, cell_type), 0))
                                    if len(sel):
                                        tag_point_blocks.append(sel.ravel())
                                        # A curved facet ("line3"/"triangle6") is still an edge/face;
                                        # downstream these arrays are P1 (2- and 3-node), so truncate
                                        # to the vertex columns rather than change every consumer.
                                        _bt = _base_cell_type(cell_block.type)
                                        if _bt == "line":
                                            tag_edge_blocks.append(sel[:, :2])
                                        elif _bt == "triangle":
                                            tag_tri_blocks.append(sel[:, :3])
                                        elif _bt == "quad":
                                            tag_quad_blocks.append(sel[:, :4])
                else:
                    # Handle list-style cell_data. meshio cell-set indices
                    # can be either block-local (manually written `.inp`
                    # files) or global gmsh cell IDs. Per-cell-set rule: if
                    # ``max(indices) >= block_len`` the indices must be
                    # global (a local index can't exceed block_len-1), so
                    # subtract ``min(indices)`` to convert to local;
                    # otherwise treat as local. This is robust to gmsh's
                    # internal numbering not aligning with meshio's
                    # cumulative block ordering.
                    for block_idx, indices in enumerate(cell_data):
                        if indices is None or len(indices) == 0:
                            continue
                        if block_idx < len(mesh.cells) and _base_cell_type(mesh.cells[block_idx].type) in _vol_elems:
                            has_volume_cells = True
                        if block_idx < len(mesh.cells):
                            cell_block = mesh.cells[block_idx]
                            block_len = len(cell_block.data)
                            idx_array = np.asarray(indices)
                            if idx_array.max() >= block_len:
                                sub = int(idx_array.min())
                            else:
                                sub = 0

                            sel = self._cells_of(cell_block.data, idx_array, sub)
                            if len(sel):
                                if cell_block.type == "vertex":
                                    tag_point_blocks.append(sel.reshape(len(sel), -1)[:, 0])
                                else:
                                    tag_point_blocks.append(sel.ravel())
                                    _bt = _base_cell_type(cell_block.type)
                                    if _bt == "line":
                                        tag_edge_blocks.append(sel[:, :2])
                                    elif _bt == "triangle":
                                        tag_tri_blocks.append(sel[:, :3])
                                    elif _bt == "quad":
                                        tag_quad_blocks.append(sel[:, :4])

                tag_edges = np.concatenate(tag_edge_blocks, axis=0) if tag_edge_blocks else np.zeros((0, 2), int)
                tag_tris = np.concatenate(tag_tri_blocks, axis=0) if tag_tri_blocks else np.zeros((0, 3), int)
                tag_quads = np.concatenate(tag_quad_blocks, axis=0) if tag_quad_blocks else np.zeros((0, 4), int)
                # De-duplicated and sorted, which is what `sorted(set(...))` did -- but by marking a
                # boolean over the node ids rather than by `np.unique`, which sorts. The ids are bounded
                # by the node count, so a scatter plus `flatnonzero` is linear where a sort is N log N,
                # and the interior tag holds EVERY cell: 25M ids at 4.2M nodes in 2-D, where the sort was
                # the single largest line of the build (measured: 1.0 s of 5.9 s).
                if tag_point_blocks:
                    seen = np.zeros(len(points), dtype=bool)
                    for _blk in tag_point_blocks:
                        seen[_blk] = True
                    tag_points = np.flatnonzero(seen)
                else:
                    tag_points = np.zeros(0, int)

                if len(tag_quads):
                    self._tag_quads[name] = np.asarray(tag_quads, dtype=int)
                if len(tag_tris):
                    self._tag_triangles[name] = np.asarray(tag_tris, dtype=int)
                if len(tag_edges):
                    self._tag_edges[name] = np.asarray(tag_edges, dtype=int)

                if len(tag_points):
                    if len(tag_edges):
                        self._boundary_loop_tags.add(name)
                        # the chain walk is a Python graph traversal: hand it plain ints, as before
                        indices_list = self._chain_edges_to_loop(tag_edges.tolist())
                        # The walk runs over P1 edges, so it returns only their vertices. A CURVED
                        # facet also carries midside nodes, which are genuine boundary DOFs -- without
                        # them a Dirichlet condition would pin the corners of each facet and leave its
                        # interior free. Append rather than merge, so the ordered loop stays a prefix
                        # for the consumers that rely on it. Empty for a straight mesh, where the chain
                        # already covers every node, so this path is unchanged there.
                        # marked over the node ids rather than `np.setdiff1d`, which sorts both sides;
                        # `tag_points` is already sorted and unique, so the result is identical
                        _seen = np.zeros(len(points), dtype=bool)
                        _seen[np.asarray(tag_points, dtype=int)] = True
                        _seen[np.asarray(indices_list, dtype=int)] = False
                        _extra = np.flatnonzero(_seen)
                        if _extra.size:
                            indices_list = np.concatenate([np.asarray(indices_list, dtype=int), _extra])
                    else:
                        indices_list = np.asarray(tag_points, dtype=int)

                    indices_list = np.asarray(indices_list, dtype=int)
                    self.tag_indices[name] = indices_list
                    self._mesh_pool[name] = points[indices_list]

                    # Only attach per-point normals when every point in this tag
                    # has one — otherwise the tag mixes boundary and interior
                    # points (e.g. the gmsh "interior" surface tag includes the
                    # boundary nodes too), and storing a partial normal array
                    # creates a shape mismatch against _mesh_pool[name].
                    found = normal_pos_of[indices_list]
                    normal_positions = found[found >= 0]
                    if len(normal_positions) == len(indices_list) and len(indices_list) > 0:
                        self.normals_by_tag[name] = boundary_normals[normal_positions]
                    elif len(normal_positions) == 0 and not has_volume_cells:
                        tag_pt_coords = points[indices_list, : self.dimension]
                        if len(tag_pt_coords) > 1:
                            tag_normals, _ = self._compute_normals_pca(
                                points,
                                indices_list,
                                self.dimension,
                                k=min(8, len(tag_pt_coords)),
                                mesh=mesh,
                            )
                            self.normals_by_tag[name] = tag_normals[:, : self.dimension]

                    # --- Generic boundary registry entry ---
                    is_boundary_tag = False
                    entity_kind = None

                    if self.dimension == 2 and len(tag_edges) > 0:
                        is_boundary_tag = True
                        entity_kind = "line"
                    elif self.dimension == 3 and len(tag_tris) > 0:
                        is_boundary_tag = True
                        entity_kind = "triangle"
                    elif self.dimension == 3 and len(tag_quads) > 0:
                        # A hexahedral mesh's boundary facet. Without this the tag fell through to the
                        # normals fallback below and registered as `boundary_points`, so its region
                        # carried no entities and `contains` degraded to a point-distance test.
                        is_boundary_tag = True
                        entity_kind = "quad"
                    elif name in self.normals_by_tag and not has_volume_cells:
                        # fallback: still treat as a boundary-like tag if normals exist (never a
                        # region of volume cells whose nodes happen to all lie on the boundary)
                        is_boundary_tag = True
                        entity_kind = "boundary_points"

                    if is_boundary_tag:

                        def _coords(facets):
                            return points[np.asarray(facets, dtype=int)][:, :, : self.dimension] if len(facets) else None

                        # pred = self._boundary_predicates.get(name, None)
                        tol = self._estimate_boundary_tol(points[indices_list][:, : self.dimension])

                        self._boundary_regions[name] = BoundaryRegion(
                            tag=name,
                            dim=self.dimension,
                            points=points[indices_list][:, : self.dimension],
                            edges=_coords(tag_edges),
                            triangles=_coords(tag_tris),
                            quads=_coords(tag_quads),
                            tol=tol,
                        )

                        # An internal material interface (auto-named "a|b" by shape.regions) is a facet
                        # region you can impose a coupling/flux condition on, but it is NOT the outer
                        # boundary -- keep it out of boundary_tags() so `dirichlet(boundary_tags())`
                        # never pins it. It stays queryable via d.variable("a|b") / interface_tags().
                        registry = self._interface_registry if "|" in name else self._boundary_registry
                        registry[name] = {
                            "tag": name,
                            "entity_kind": entity_kind,
                            "point_indices": indices_list,
                            "points": points[indices_list],
                        }
        # self._register_default_box_boundary_predicates()
        return boundary_indices

    def _add_time_dimension(self, t_start: float, t_end: float, n_time: int = 100):
        """Add time dimension to all point sets.

        After this call the mesh pool stores arrays with shape
        ``(T, N, D_spatial)`` — spatial coordinates tiled across T time
        steps.  A separate ``_time_points`` array of shape ``(T,)`` holds
        the time values.  The ``"initial"`` tag is a special case with
        ``T=1`` at ``t=t_start``.

        ``self.dimension`` is **not** incremented because time is handled
        as a separate axis, not as an extra spatial column.
        """
        self._time_points = np.linspace(t_start, t_end, n_time)  # (T,)
        self._n_time = n_time
        new_mesh_pool = {}
        for tag, points in self._mesh_pool.items():
            # The "initial" tag is always (re)derived from "interior" below, so
            # skip any pre-existing one (idempotent across re-meshing).
            if tag == "initial":
                continue

            pts = np.asarray(points)
            # Already time-broadcast (e.g. a second build_mesh on the same
            # time-dependent domain) — keep the (T, N, D) pool as is.
            if pts.ndim >= 3:
                new_mesh_pool[tag] = pts
                continue

            # points has shape (N, D_spatial)
            if tag == "interior":
                # Initial tag: spatial points at t=0 → (1, N, D_spatial)
                new_mesh_pool["initial"] = pts[np.newaxis, :, :]  # T=1

            # Tile spatial points across T time steps → (T, N, D_spatial)
            new_mesh_pool[tag] = np.broadcast_to(
                pts[np.newaxis, :, :],  # (1, N, D_spatial)
                (n_time, *pts.shape),  # (T, N, D_spatial)
            ).copy()  # copy so it's contiguous

        self._mesh_pool = new_mesh_pool
        # NOTE: self.dimension stays as D_spatial — time is a separate axis

        # Store time array in context so Variable("__time__") can be created.
        # Shape: (T, 1) — will be broadcast to (B, T, 1) during sample().
        self.context["__time__"] = self._time_points[:, np.newaxis]  # (T, 1)

        return None

    # The dominant call ``x, y, _ = dom.variable("interior")`` returns a tuple of
    # coordinate ``Variable``s; typing it (rather than ``Any``) is what makes the
    # whole traced-DSL chain — ``x.d(x)``, ``u.scalar``, … — discoverable in an
    # IDE. The tensor-tag / flagged forms stay ``Any`` (unchanged permissiveness).
    @overload
    def variable(
        self,
        tag: str,
        sample: Tuple[Optional[int], Optional[Callable]] = (None, None),
        resampling_strategy=None,
        normals: bool = False,
        reverse_normals: bool = False,
        follow_normals: bool = False,
        view_factor: bool = False,
        point_data: bool = False,
        split: bool = False,
        return_indices: Literal[False] = False,
        time_value: Optional[float] = None,
        where=None,
        region=None,
        nodes=None,
    ) -> "tuple[Variable, ...]": ...

    @overload
    def variable(
        self,
        tag: str,
        sample: Any = (None, None),
        resampling_strategy=None,
        normals: bool = False,
        reverse_normals: bool = False,
        follow_normals: bool = False,
        view_factor: bool = False,
        point_data: bool = False,
        split: bool = False,
        return_indices: bool = False,
        time_value: Optional[float] = None,
        where=None,
        region=None,
        nodes=None,
    ) -> Any: ...
    @property
    @_mesh_readout
    def cell_size(self):
        """Element size ``h`` as a symbol usable directly in a weak form.

        Isotropic per-cell size ``|det J|^(1/dim)`` (an edge-length scale), resolved at each
        quadrature point during FEM assembly. This is the handle for mesh-dependent stabilization
        — e.g. SUPG/GLS for advection-dominated transport::

            h    = dom.cell_size
            tau  = h / (2 * beta.norm())
            supg = tau * (beta[0]*ui.x + beta[1]*ui.y) * (beta[0]*vi.x + beta[1]*vi.y)

        Resolved on the native 2D/3D assembler's volume terms. A ``cell_size`` coefficient adds no
        trial/test gradient, so a stabilized term still classifies (``term_kind``) by its u/v
        gradient structure, and ``h`` is geometry (constant w.r.t. the unknown) so differentiable
        assembly is unaffected. (Not meaningful for PINN / boundary-facet terms.)

        In ``jno.fdm`` it is the per-node **spacing** ``h`` instead — the mean of ``(d!·|K|)^(1/d)`` over
        the node's cells, exactly the grid spacing on a structured grid (``h/√2`` here would break
        stencil identities such as upwinding, ``b*ui.x - abs(b)*h/2*ui.xx``).
        """
        if "cell_size" not in self.context:
            # Placeholder so the Variable constructs; the real per-cell h is packed at assembly time
            # (jno/utils/solver/fem_native.py) and overrides this everywhere it is actually used.
            # NEGATIVE on purpose: an element size is strictly positive, so a path that packs no h is
            # unmistakable. It used to be `ones`, which read as a silent h = 1.0 off the native path.
            self.context["cell_size"] = np.full((1, 1), -1.0, dtype=default_np_float_dtype())
        return Variable(tag="cell_size", dim=[0, 1], domain=self, axis="spatial")

    @property
    @_mesh_readout
    def cell_metric(self):
        """Element **metric tensor** ``G = J⁻ᵀJ⁻¹`` as a symbol usable directly in a weak form.

        The covariant metric of the reference→physical map, ``G_ij = Σ_k (∂ξ_k/∂x_i)(∂ξ_k/∂x_j)``,
        resolved per quadrature point as a ``(dim, dim)`` tensor. It carries units of ``1/length²``
        and, unlike :attr:`cell_size`, it sees **direction**: on a stretched boundary-layer cell the
        streamwise and wall-normal entries differ, which is exactly what a stabilization parameter
        needs there.

        This is the ``G`` of the residual-based stabilization literature — the SUPG/PSPG τ of
        Tezduyar & Osawa, *CMAME* **190** (2000) §3::

            G     = dom.cell_metric
            gG    = lambda a: inner(a, inner(G, a, n_contract=1), n_contract=1)   # aᵀG a
            tau_m = ((2/dt)**2 + gG(ub) + 36*nu**2 * inner(G, G, n_contract=2)) ** -0.5
            tau_c = 1.0 / (trace(G) * tau_m)

        ``trace(G)`` (the last two axes) and ``inner(G, G, n_contract=2)`` (``G:G``) both read
        naturally, since the tensor's quadrature axis leads.

        Contrast :attr:`cell_size`, which is ``|det J|^(1/dim)`` — an isotropic SIZE that cannot see
        stretch at all: a sliver and a regular element of the same area share it.

        Resolved on the **native 2-D/3-D assembler's volume terms** only, like ``cell_size``. Pure
        geometry (constant w.r.t. the unknown), so differentiable assembly is unaffected; it *is*
        differentiable in the mesh coordinates. Every other path (1-D, non-nodal, boundary facets,
        PINN/collocation) raises rather than quietly reading the placeholder.
        """
        if "cell_metric" not in self.context:
            # Placeholder so the Variable constructs. It is (1, 1) -- rank 2 -- while a packed metric is
            # always rank 3, `(n_quad, dim, dim)`. The reader keys on that, so a path that packs no
            # metric fails loudly rather than quietly reading a value that is not one.
            self.context["cell_metric"] = np.zeros((1, 1), dtype=default_np_float_dtype())
        return Variable(tag="cell_metric", dim=[0, int(self.dimension)], domain=self, axis="spatial")

    # ------------------------------------------------------------------
    # Per-cell mesh geometry as trace nodes (differentiable in the mesh)
    # ------------------------------------------------------------------
    #: Linear volume-cell blocks per dimension, simplex first. The order is the lookup order, so a
    #: mesh carrying both (which :meth:`Shape.cell_choices` refuses to build) resolves to the simplex.
    _TOPO_BLOCKS = {1: ("line",), 2: ("triangle", "quad"), 3: ("tetra", "hexahedron")}

    def _cells_topo(self):
        """``(cells, kind)`` — the mesh's linear volume cells, simplex **or** tensor-product.

        ``kind`` is the meshio block name, so a caller can branch on cell shape rather than infer it
        from the column count. Sibling of :meth:`_cells_p1` rather than a replacement: that one
        promises a simplex and a great deal of code reads it that way, while everything *geometric*
        -- volume, angles, aspect, facets, patches -- has a tensor-product counterpart and should
        take this instead.
        """
        mesh = self.built_mesh
        cd = getattr(mesh, "cells_dict", {})
        dim = int(self.dimension)
        for key in self._TOPO_BLOCKS.get(dim, ()):
            cells = cd.get(key)
            if cells is not None:
                return np.asarray(cells, dtype=np.int64), key
        want = " or ".join(repr(k) for k in self._TOPO_BLOCKS.get(dim, ()))
        raise ValueError(f"domain: no {want} cells on this {dim}-D mesh — cell geometry is unavailable.")

    def _cells_p1(self):
        """``(n_cells, dim+1)`` vertex ids of the P1 simplices."""
        mesh = self.built_mesh
        key = "triangle" if self.dimension == 2 else ("tetra" if self.dimension == 3 else "line")
        cells = getattr(mesh, "cells_dict", {}).get(key)
        if cells is None:
            raise ValueError(f"domain: no {key!r} cells on this mesh — cell geometry is unavailable.")
        return np.asarray(cells, dtype=np.int64)

    def _register_shape_stretch(self, plan):
        """Make the mesh follow a parametric plan: one coordinate spec per axis that a design moves,
        on the vertices it moves, valued by the stretch between the plan's face planes
        (:func:`jno.geometry.parametric.stretch_planes`). It rides the same route as
        ``x.trainable()`` (``_trainable_coords``), so ``jno.fem`` scatters it into the assembly
        geometry and ``∂(solve)/∂(parameter)`` is the shape derivative along the stretch."""
        from ..geometry import parametric as _par

        if not _par.has_params(plan._node):
            return
        axes = _par.stretch_planes(plan)
        if all(a is None for a in axes):
            return  # only a line moves: its solver moves it, the mesh does not carry it
        from ..trace import FunctionCall
        from ..utils.solver.parametric_helpers import _collect_runtime_parameter_exprs

        pts = np.asarray(self.mesh.points)
        registry = self.__dict__.setdefault("_trainable_coords", [])
        for a, ax in enumerate(axes):
            if ax is None or a >= pts.shape[1]:
                continue
            refs, ents = ax
            ids = _par.moving_ids(pts[:, a], refs, ents)
            if ids.size == 0:
                continue
            params = {}
            for e in ents:
                _collect_runtime_parameter_exprs(e, params)
            names, exprs = list(params), list(params.values())
            col = jnp.asarray(pts[ids, a])

            def fn(*vals, _n=tuple(names), _r=refs, _e=tuple(ents), _c=col):
                at = {n: v for n, v in zip(_n, vals)}
                return _par.stretch_column(_c, _r, _e, at)

            expr = FunctionCall(fn, exprs, name=f"shape_stretch_{'xyz'[a]}")
            registry.append({"ids": ids, "axis": a, "expr": expr, "name": f"__shape_stretch_{'xyz'[a]}", "tag": None})

    def rebuild(self, *, when, keep_opt_state=True):
        """Rebuild this domain at the current design whenever ``when`` holds, during ``jno.core.solve``.

        A parameter in the shape's coordinates (``jno.shape.box(0, y0, ...)``) does not remesh: every
        discretisation built on the domain -- its FEM mesh, a ``jno.peec`` face grid -- is built once at
        the parameters' initial values and STRETCHED to the design, which keeps the derivative exact but
        degrades the cells the further the design travels. ``when`` is a trace node over the design,
        checked after every epoch; once it is true the shape is built again with the current values as
        its new reference, every ``jno.fem`` and ``jno.peec`` built on the domain follows, and training
        continues from the same parameters::

            d.rebuild(when=d.cell_aspect().max > 6)       # the FEM mesh
            d.rebuild(when=em.cell_aspect().max > 4)      # a PEEC network's face grid

        ``keep_opt_state=False`` restarts the optimizers at each rebuild; by default their state (Adam
        moments, MMA asymptotes, a schedule's step count) carries on. The objective may jump at a
        rebuild, by as much as the two discretisations disagree. Each rebuild pays one build and one
        compile.

        Only geometry from ``jno.shape`` parameters rebuilds. Mesh coordinates moved by
        ``.trainable()`` have no shape to be rebuilt from, and are refused.
        """
        from ..geometry import parametric as _par
        from ..trace import Placeholder

        if not isinstance(when, Placeholder):
            raise TypeError(
                f"domain.rebuild(when=...): `when` must be a trace node over the design, e.g. "
                f"`d.cell_aspect().max > 6`; got {type(when).__name__}. A plain value is decided once, "
                "before training, so it cannot say WHEN the cells have degraded."
            )
        plan = self.__dict__.get("_shape_plan") or self.__dict__.get("_lazy_plan")
        if plan is None or getattr(plan, "_node", None) is None or not _par.has_params(plan._node):
            raise ValueError(
                "domain.rebuild: this domain's shape has no `jno.np.parameter` in its coordinates, so a "
                "rebuild would build the same discretisation again. Put the design in the shape -- "
                "`jno.shape.box(0, y0, ...)` -- to have one."
            )
        moved = [
            e["name"]
            for e in self.__dict__.get("_trainable_coords", ())
            if not str(e["name"]).startswith("__shape_stretch_")
        ]
        if moved:
            raise NotImplementedError(
                f"domain.rebuild: mesh coordinates moved by `.trainable()` ({moved}) have no shape to be "
                "rebuilt from. Rebuilding follows parameters in the shape's coordinates only."
            )
        self._rebuild_spec = {"when": when, "keep_opt_state": bool(keep_opt_state)}
        _REBUILDING_DOMAINS.add(self)

    def _register_solver(self, solver):
        """A ``jno.fem`` / ``jno.peec`` built on this domain, which a :meth:`rebuild` must rebuild too."""
        import weakref

        self.__dict__.setdefault("_solvers", weakref.WeakSet()).add(solver)

    def _rebuild_at(self, values):
        """Build the shape again with ``values`` (``{layer_id: value}``) as its parameters' reference, in
        place, and every solver registered on the domain with it. Parameters not in ``values`` keep
        their current reference."""
        from ..geometry import parametric as _par

        plan = self.__dict__.get("_shape_plan") or self.__dict__.get("_lazy_plan")
        for mc in _par.plan_parameters(plan).values():
            lid = mc.model.layer_id
            if lid in values:
                mc.model._rebuild_reference = np.asarray(values[lid])
        # the shape at the new reference: its primitives hold numbers, built at the old one
        plan = _par.rereferenced(plan)
        self._shape_plan = plan
        if self.__dict__.get("_lazy_plan") is not None:
            self._lazy_plan = plan
        if self.__dict__.get("_shape_regions") is not None:
            self._shape_regions = {name: sub for name, sub in plan._region_items()}
        if self.__dict__.get("_mesh") is not None:
            from ..utils.solver.fem_adapt import _apply_new_mesh

            constructor = plan
            if getattr(plan, "_structured", None) is not None:
                constructor, self._structured_grid = self._structured_grid_setup(plan)
            self._generate_mesh(constructor, getattr(self, "_algorithm", 6))
            self._trainable_coords = [
                e for e in self.__dict__.get("_trainable_coords", ()) if not str(e["name"]).startswith("__shape_stretch_")
            ]
            for attr in ("_elem_map_content_token", "_gauge_pin_coords"):
                self.__dict__.pop(attr, None)
            _apply_new_mesh(self, self.__dict__["_mesh"], copy=False)
            if self._structured_grid is not None and getattr(self, "mesh_connectivity", None):
                self.mesh_connectivity["grid"] = dict(self._structured_grid)
                self._grid_shape = self._structured_grid["shape"]
            self._register_shape_stretch(plan)
            for name, where in list(getattr(self, "_tag_predicates", {}).items()):
                self.tag(name, where)
            _remake_mesh_readouts(self)
        solvers = list(self.__dict__.get("_solvers", ()))
        # networks first: a FEM problem may read a network's readouts (its heat source)
        for sv in sorted(solvers, key=lambda o: type(o).__name__ != "PEEC"):
            sv._rebuild()
        return len(solvers)

    def _moving_points(self):
        """``(arg_exprs, rebuild)`` for the mesh coordinates *as the optimiser currently has them*.

        ``rebuild(*vals)`` returns the ``(n_points, dim)`` array with every ``.trainable()``
        coordinate scattered in. Passing ``arg_exprs`` as the traced arguments of a
        :func:`jno.fn` node is what makes a geometric quantity differentiable w.r.t. the mesh:
        the node depends on the coordinate parameters, so ``∂g/∂X`` flows without anyone writing
        a shape derivative. With no trainable coordinates the mesh is fixed and ``arg_exprs`` is
        empty, which is still valid — the quantity is then simply a constant.
        """
        dim = int(self.dimension)
        pts0 = jnp.asarray(np.asarray(self.mesh.points)[:, :dim])
        specs = list(getattr(self, "_trainable_coords", None) or [])
        meta = [(jnp.asarray(s["ids"], dtype=jnp.int32), int(s["axis"])) for s in specs]

        def rebuild(*vals):
            pts = pts0
            for (ids, axis), v in zip(meta, vals):
                pts = pts.at[ids, axis].set(jnp.asarray(v).reshape(-1))
            return pts

        return [s["expr"] for s in specs], rebuild

    @_mesh_readout
    def cell_volume(self):
        """Per-cell volume (area in 2-D) as a ``(n_cells,)`` node, differentiable in the mesh.

        ``|det J| / d!`` from the cell's own vertices, so it tracks ``.trainable()`` coordinates.
        The handle for an element-size constraint in shape or topology optimisation::

            g = (d.cell_volume() / ((2 - rho) * v_max)).pnorm(50)
            jno.core([compliance, jno.le(g, 1.0)])
        """
        import jno as _jno

        dim = int(self.dimension)
        cells_np, kind = self._cells_topo()
        cells = jnp.asarray(cells_np, dtype=jnp.int32)
        args, rebuild = self._moving_points()
        fact = {1: 1.0, 2: 2.0, 3: 6.0}[dim]  # d! — the simplex volume factor

        def _vol(*vals):
            v = rebuild(*vals)[cells]  # (n_cells, dim+1, dim)
            from ..utils.solver.small_linalg import small_det  # lazy: jno.utils.solver imports the domain

            jac = jnp.stack([v[:, i + 1] - v[:, 0] for i in range(dim)], axis=-1)
            return jnp.abs(small_det(jac)) / fact

        def _vol_quad(*vals):
            """The shoelace area, which is exact for a quadrilateral of ANY shape.

            ``|det J| / 2`` is the simplex formula and would read a quadrilateral as the parallelogram
            spanned by two of its edges -- right only when it happens to be one. The shoelace sum over
            the four corners in mesh order is exact for any simple polygon, convex or not, and is
            linear in each coordinate, so it differentiates cleanly w.r.t. the moving nodes.
            """
            v = rebuild(*vals)[cells]  # (n_cells, 4, 2)
            x, y = v[..., 0], v[..., 1]
            xn, yn = jnp.roll(x, -1, axis=-1), jnp.roll(y, -1, axis=-1)
            return jnp.abs(jnp.sum(x * yn - xn * y, axis=-1)) / 2.0

        if kind == "hexahedron":
            raise NotImplementedError(
                "domain.cell_volume(): hexahedral cells are not supported yet — the quadrilateral "
                "(2-D) and simplex paths are. A hexahedron's volume is not |det J| / 6 and its faces "
                "need not be planar, so it needs its own formula rather than the simplex one."
            )
        return _jno.fn(_vol_quad if kind == "quad" else _vol, args, name="cell_volume")

    @_mesh_readout
    def cell_angles(self, eps: float = 1e-12):
        """Per-cell angles in radians, differentiable in the mesh. **2-D and 3-D.**

        The dihedral angle is the tetrahedron's counterpart of a triangle's interior angle, so one
        name covers both and a mesh-quality constraint is the *same expression* in either dimension:

        * **triangles** → ``(n_cells, 3)``, the interior angle at each vertex, from the inverse
          cosine of its two incident edge vectors;
        * **quadrilaterals** → ``(n_cells, 4)``, the interior angle at each corner, in ``(0, 2π)``
          so that a **reflex** corner reads above ``π`` rather than being folded back below it;
        * **tetrahedra** → ``(n_cells, 6)``, the dihedral angle across each edge, from the inward
          normals of the two faces meeting there.

        Both are bounded below by the same form, since a dihedral is also under ``π``::

            g = ((2 * jno.np.pi - d.cell_angles()) / (2 * jno.np.pi - theta_min)).pnorm(50)
            jno.core([compliance, jno.le(g, 1.0)])

        **The one thing that does differ, and it is physics rather than API.** On a **triangle** a
        lower bound induces an upper bound, because three angles summing to ``π`` leave no room for a
        large one once the small ones are held up. That argument is special to the triangle:

        * a **tet's** six dihedrals sum to a *variable* quantity strictly inside ``(2π, 3π)`` —
          measured 2.207π to 2.467π on a unit box, against 2.35π for the regular tet — so a **cap**,
          two faces folded flat together, satisfies a minimum-angle bound while being degenerate;
        * a **quadrilateral's** four angles sum to exactly ``2π``, which is enough room for three
          corners at 45° and a fourth at 225°. That cell is non-convex and still has positive area,
          so nothing else in the constraint set objects to it either.

        In both cases bound the maximum explicitly as well::

            jno.le((d.cell_angles() / theta_max).pnorm(50, normalize=True), 1.0)   # tets and quads

        **What this does not catch.** A *needle* — a small base with a distant apex — keeps every
        dihedral moderate while being badly conditioned; :meth:`cell_aspect` is what sees it. The two
        are complements: a *sliver* (four near-coplanar vertices) holds its face angles above 20°
        while its dihedrals collapse to 0.03° and 179.9°, and a needle does the converse. This
        matters because of Babuška & Aziz (*SIAM J. Numer. Anal.* **13** (1976) 214–226): a needle
        still satisfies the maximum-angle condition, so it costs conditioning, while a sliver and a
        cap violate it and destroy interpolation accuracy outright.

        ``eps`` guards the denominator; it does not otherwise shift the angles. Reference: Jung, Yun
        & Kim, *Computers & Structures* **331** (2026) 108403, Sec. 2.3.3 — eq. (21)/(24) is the
        triangle case, and the tetrahedral one is the extension their Sec. 2.3.2 leaves open.
        """
        import itertools

        import jno as _jno

        dim = int(self.dimension)
        if dim not in (2, 3):
            raise NotImplementedError(f"domain.cell_angles(): 2-D or 3-D; this domain is {dim}-D.")
        cells_np, kind = self._cells_topo()
        cells = jnp.asarray(cells_np, dtype=jnp.int32)
        args, rebuild = self._moving_points()

        def _ang_quad(*vals):
            """The four interior angles, in ``(0, 2π)`` -- a **reflex** corner reads above ``π``.

            The ``arccos`` of two incident edges cannot express a reflex angle: its range is
            ``[0, π]``, so a non-convex ("dart") quadrilateral reports its 225° corner as 135° and a
            minimum-angle bound sees nothing wrong. A quadrilateral CAN go non-convex while keeping a
            positive area, which a triangle cannot, so this is a real failure mode of a deformable
            quad mesh rather than a nicety. ``atan2`` against the signed corner cross-product gives
            the true interior angle, oriented by the cell's own signed area so mesh winding does not
            matter. Checked by the four angles summing to ``2π``, reflex corners included.
            """
            v = rebuild(*vals)[cells]  # (n_cells, 4, 2)
            x, y = v[..., 0], v[..., 1]
            sgn = jnp.sign(jnp.sum(x * jnp.roll(y, -1, axis=-1) - jnp.roll(x, -1, axis=-1) * y, axis=-1))
            sgn = jnp.where(sgn == 0.0, 1.0, sgn)[:, None]
            a = jnp.roll(v, 1, axis=1) - v  # towards the previous corner
            b = jnp.roll(v, -1, axis=1) - v  # towards the next corner
            cross = b[..., 0] * a[..., 1] - b[..., 1] * a[..., 0]
            th = jnp.arctan2(sgn * cross, jnp.sum(a * b, axis=-1))
            return jnp.where(th < 0.0, th + 2.0 * np.pi, th)  # (n_cells, 4)

        def _ang_2d(*vals):
            v = rebuild(*vals)[cells]  # (n_cells, 3, 2)
            out = []
            for i in range(3):
                a = v[:, (i + 1) % 3] - v[:, i]
                b = v[:, (i + 2) % 3] - v[:, i]
                cos = jnp.sum(a * b, axis=-1) / (jnp.linalg.norm(a, axis=-1) * jnp.linalg.norm(b, axis=-1) + eps)
                out.append(jnp.arccos(jnp.clip(cos, -1.0, 1.0)))
            return jnp.stack(out, axis=-1)  # (n_cells, 3)

        # Edge (i, j) is shared by the two faces that omit the other two vertices, which is what
        # pairs an edge with the normals whose angle is its dihedral.
        edges = list(itertools.combinations(range(4), 2))

        def _inward_normal(v, k):
            """Unit normal of the face opposite vertex ``k``, oriented towards the cell interior."""
            keep = [i for i in range(4) if i != k]
            n = jnp.cross(v[:, keep[1]] - v[:, keep[0]], v[:, keep[2]] - v[:, keep[0]])
            n = n / (jnp.linalg.norm(n, axis=-1, keepdims=True) + eps)
            s = jnp.sign(jnp.sum(n * (v[:, k] - v[:, keep[0]]), axis=-1, keepdims=True))
            return n * jnp.where(s == 0.0, 1.0, s)

        def _ang_3d(*vals):
            v = rebuild(*vals)[cells]  # (n_cells, 4, 3)
            nrm = [_inward_normal(v, k) for k in range(4)]
            out = []
            for i, j in edges:
                a, b = [k for k in range(4) if k not in (i, j)]
                cos = jnp.sum(nrm[a] * nrm[b], axis=-1)
                # Both normals point inward, so the dihedral is π minus the angle between them.
                out.append(np.pi - jnp.arccos(jnp.clip(cos, -1.0, 1.0)))
            return jnp.stack(out, axis=-1)  # (n_cells, 6)

        if kind == "hexahedron":
            raise NotImplementedError(
                "domain.cell_angles(): hexahedral cells are not supported yet — quadrilaterals (2-D) "
                "and simplices are. A hexahedron's faces need not be planar, so 'the' dihedral across "
                "an edge is not well defined without first deciding how to split them."
            )
        return _jno.fn(_ang_quad if kind == "quad" else (_ang_2d if dim == 2 else _ang_3d), args, name="cell_angles")

    @_mesh_readout
    def cell_aspect(self, eps: float = 1e-30):
        """Per-cell **aspect ratio** as a ``(n_cells,)`` node, differentiable in the mesh. 2-D and 3-D.

        The longest edge over the inradius, scaled so a **regular** simplex is exactly ``1.0`` and a
        stretched one is larger (a sliver diverges). This is the quantity a mesh-quality condition is
        written on, and unlike :meth:`cell_angles` it is dimension-generic, so the same expression
        works on triangles and tetrahedra::

            fem.solve(adapt=jno.solve.relocate(objective=...)
                                     .remesh(criterion=jno.le(d.cell_aspect(), 6.0)))

        Differentiable in the vertex positions like its neighbours here (checked against central
        differences at 2.7e-10), which is what a constrained optimiser needs. It is **not** usable as
        ``relocate(objective=...)`` yet: that path assembles a weak term, and a per-cell node is not
        one -- it fails on the runtime coordinate parameters rather than being refused, so the shape
        of the fix is a per-cell objective path, not a message.

        Contrast :meth:`cell_size`, which is ``|det J|^(1/dim)`` -- an isotropic SIZE. It cannot see
        stretch at all: a sliver and a regular element of the same area share it.

        ``eps`` guards the inradius denominator on a collapsed element; it does not otherwise shift
        the ratio. Reference: Shewchuk, *What Is a Good Linear Finite Element? Interpolation,
        Conditioning, Anisotropy, and Quality Measures* (2002), §2 -- the length/inradius family.
        """
        import itertools

        import jno as _jno

        dim = int(self.dimension)
        if dim not in (2, 3):
            raise NotImplementedError(f"domain.cell_aspect(): 2-D or 3-D; this domain is {dim}-D.")
        cells_np, kind = self._cells_topo()
        if kind == "hexahedron":
            raise NotImplementedError(
                "domain.cell_aspect(): hexahedral cells are not supported yet — quadrilaterals (2-D) and simplices are."
            )
        if kind == "quad":
            # The SAME measure, longest edge over the inradius: r = 2A/P is the inradius of any
            # tangential polygon and reads as an inscribed-circle scale for the rest, exactly as
            # `dim * vol / surf` already does for a simplex. Only the normalising constant differs,
            # because the reference cell does: a unit square has A = 1, P = 4, so r = 1/2 and the
            # longest edge is 1, giving 2.0 where an equilateral triangle gives 2*sqrt(3). The
            # measure is 1.0 on ANY square, grows with elongation (1.5 on a 1x2 rectangle) and with
            # skew, and diverges as the cell collapses.
            cells_q = jnp.asarray(cells_np, dtype=jnp.int32)
            args_q, rebuild_q = self._moving_points()

            def _asp_quad(*vals):
                v = rebuild_q(*vals)[cells_q]  # (n_cells, 4, 2)
                e = jnp.roll(v, -1, axis=1) - v  # the four edges, in mesh order
                lengths = jnp.linalg.norm(e, axis=-1)
                x, y = v[..., 0], v[..., 1]
                area = jnp.abs(jnp.sum(x * jnp.roll(y, -1, axis=-1) - jnp.roll(x, -1, axis=-1) * y, axis=-1)) / 2.0
                inradius = 2.0 * area / (jnp.sum(lengths, axis=-1) + eps)
                return jnp.max(lengths, axis=-1) / (2.0 * inradius + eps)

            return _jno.fn(_asp_quad, args_q, name="cell_aspect")
        cells = jnp.asarray(cells_np, dtype=jnp.int32)
        args, rebuild = self._moving_points()
        fact = {2: 2.0, 3: 6.0}[dim]  # d!
        fac_fact = {2: 1.0, 3: 2.0}[dim]  # (d-1)!
        # longest-edge / inradius for a REGULAR simplex, so the measure reads 1.0 there: 2*sqrt(3) on
        # a triangle, 2*sqrt(6) on a tetrahedron.
        norm = {2: 2.0 * np.sqrt(3.0), 3: 2.0 * np.sqrt(6.0)}[dim]
        pairs = list(itertools.combinations(range(dim + 1), 2))

        def _asp(*vals):
            v = rebuild(*vals)[cells]  # (n_cells, dim+1, dim)
            longest = jnp.max(jnp.stack([jnp.linalg.norm(v[:, j] - v[:, i], axis=-1) for i, j in pairs], axis=-1), axis=-1)
            jac = jnp.stack([v[:, i + 1] - v[:, 0] for i in range(dim)], axis=-1)
            from ..utils.solver.small_linalg import small_det  # lazy: jno.utils.solver imports the domain

            vol = jnp.abs(small_det(jac)) / fact
            # Facet measures by the Gram determinant, which is the one formula that covers both
            # dimensions: a triangle's facet is an edge (length) and a tet's is a triangle (area).
            surf = 0.0
            for k in range(dim + 1):
                keep = [i for i in range(dim + 1) if i != k]
                e = jnp.stack([v[:, keep[i + 1]] - v[:, keep[0]] for i in range(dim - 1)], axis=-1)
                gram = jnp.einsum("cij,cik->cjk", e, e)
                surf = surf + jnp.sqrt(jnp.clip(small_det(gram), 0.0, None)) / fac_fact
            inradius = dim * vol / (surf + eps)  # r = d V / S for a d-simplex
            return longest / (norm * inradius + eps)

        return _jno.fn(_asp, args, name="cell_aspect")

    def measure(self):
        """Total volume (area in 2-D) of the domain, as a node differentiable in the mesh.

        The denominator of a volume fraction. A node rather than a cached float because the mesh
        deforms: anything summed over element measures has to track the moving geometry.
        """
        return self.cell_volume().sum

    def transfer_cell_field(self, values, target, *, outside=0.0, points=None):
        """Carry a per-element field onto another mesh, by centroid containment.

        The transfer a **reanalysis** needs: an optimisation whose mesh coordinates are design
        variables can lower its objective either by improving the structure or by distorting
        elements until they under-integrate strain energy, and it cannot tell those apart. The
        only way to find out is to put the converged density on a fresh, undistorted mesh and
        re-solve. Measured once on a design reporting ``C = 77.97``: the same field on a clean
        mesh gave ``205.24``, a 163 % over-report, from a picture that looked entirely correct.

        Each target element takes the value of whichever source element contains its centroid,
        which is exact for a piecewise-constant field up to the target's own resolution -- so
        refine the target well past the source.

        Args:
            values: ``(n_cells,)`` field on THIS domain's elements.
            target: The domain to transfer onto.
            outside: Value for target centroids that fall outside this mesh (disjoint domains).
            points: Optional ``(n_points, dim)`` node positions to use for THIS mesh instead of
                its own — pass the *deformed* coordinates when the source mesh has moved under
                ``.trainable()``, since the domain still holds the positions it was built with.

        Returns:
            ``(target_n_cells,)`` numpy array.

        Triangles in 2-D and tetrahedra in 3-D. The point location underneath
        (:func:`fem_adapt._locate_in_cells`) is dimension-generic on a simplex -- ``dim + 1``
        vertices and one ``dim x dim`` solve for the barycentric coordinates -- so the tetrahedral
        case is the same code, not a second implementation.

        References:
            Jung, Yun & Kim, *Computers & Structures* **331** (2026) 108403, Fig. 7c-d, where the
            gap is +17.6 % for conventional elements and -0.5 % with the enriched formulation.
        """
        dim = int(self.dimension)
        if dim not in (2, 3):
            raise NotImplementedError(f"domain.transfer_cell_field(): simplices in 2-D or 3-D; this domain is {dim}-D.")
        if int(target.dimension) != dim:
            raise ValueError(
                f"domain.transfer_cell_field(): the target is {int(target.dimension)}-D but this domain is "
                f"{dim}-D; a per-element field cannot cross dimensions."
            )
        src_cells, _ = self._cells_topo()
        src_pts = np.asarray(self.mesh.points)[:, :dim] if points is None else np.asarray(points)[:, :dim]
        vals = np.asarray(values).reshape(-1)
        if vals.size != src_cells.shape[0]:
            raise ValueError(
                f"domain.transfer_cell_field(): values has {vals.size} entries but this mesh has "
                f"{src_cells.shape[0]} cells."
            )
        tgt_cells, _ = target._cells_topo()
        tgt_centroids = np.asarray(target.mesh.points)[:, :dim][tgt_cells].mean(axis=1)

        from jno.utils.solver.fem_adapt import _locate_in_cells

        # 4-tuple: `_locate_in_cells` grew a reference-coordinate return with the quad/hex elements
        # (271363d3), after this call site was written against the 3-tuple.
        #
        # `k` is how many nearest CENTROIDS are tested for containment, and 32 is calibrated on
        # triangles. It is not enough on tetrahedra: a tet is pointier than a triangle, so its
        # centroid sits further from parts of the cell, and the containing tet can rank well down
        # the centroid ordering. Measured on a 138-tet box against its own refinement, one target
        # centroid of 767 -- at (1.545, 0.996, 1.015), the middle of the mesh, not a boundary case
        # -- had its true tet at rank exactly 32, so a k=32 search missed it by one and the point
        # was silently reported outside the mesh and given `outside`.
        #
        # So escalate, and only on the points that missed: the common path stays at k=32, and a
        # handful of stragglers get a wider search rather than every query paying for one (the
        # candidate solve is (Q, k, dim, dim), so a blanket k=128 would quadruple its memory).
        # Genuinely exterior points -- disjoint domains, which `outside=` exists for -- never
        # resolve, hence the cap: past it they are accepted as outside, which is the right answer
        # for them and a bounded cost for everyone.
        k, k_max = 32, min(512, int(src_cells.shape[0]))
        owner, _w, _ref, inside = _locate_in_cells(src_pts, src_cells, tgt_centroids, tol=1e-9, k=k)
        owner, inside = np.asarray(owner).copy(), np.asarray(inside).copy()
        while not inside.all() and k < k_max:
            k = min(k * 4, k_max)
            miss = ~inside
            o_m, _w_m, _r_m, in_m = _locate_in_cells(src_pts, src_cells, tgt_centroids[miss], tol=1e-9, k=k)
            owner[miss], inside[miss] = o_m, in_m
        return np.where(inside, vals[owner], float(outside))

    def _interior_facets(self):
        """Interior facets — those shared by exactly two cells. Edges in 2-D, triangles in 3-D.

        Returns a dict of host-side numpy arrays:
            ``cells`` ``(n_facets, 2)`` int — the two cells meeting at each facet.
            ``nodes`` ``(n_facets, n_face_nodes)`` int — the facet's corner nodes, for its measure
            (2 in 2-D, giving a length; 3 in 3-D, giving a triangle area).

        Boundary facets are excluded: they carry no density jump, since there is no element on the
        far side. This is the traversal a perimeter functional needs (Haber, Jog & Bendsoe,
        *Struct. Optim.* **11**, 1996, 1-12) — in 3-D the same functional measures the material
        boundary's AREA rather than a length, which is what its target has to be given in.

        Named for the facet rather than the edge because that is the dimension-generic word, and the
        one :mod:`jno.utils.solver.fem_facets` already uses; the local-face tables come from there
        (:func:`_face_table`) rather than being written out again per cell type.
        """
        from jno.utils.solver.fem_facets import _face_table

        cells, kind = self._cells_topo()
        dim = int(self.dimension)
        # `_face_table` already carries the tensor-product tables, so a quadrilateral's four edges
        # come from the same place a triangle's three do; only the block name has to be translated.
        cell_key = {"triangle": "triangle", "quad": "quad", "tetra": "tetrahedron"}.get(kind)
        if cell_key is None or dim not in (2, 3):
            raise NotImplementedError(
                f"domain._interior_facets(): triangles, quadrilaterals or tetrahedra; got {kind!r} in {dim}-D."
            )
        local_faces, n_face_nodes = _face_table(cell_key)
        lf = np.asarray([f[:n_face_nodes] for f in local_faces], dtype=np.int64)  # (n_local, n_fn)
        n_cells, n_local = cells.shape[0], lf.shape[0]

        # Canonical key per (cell, local facet): the sorted corner ids, so the two cells sharing a
        # facet produce the same row whatever order they list it in.
        keys = np.sort(cells[:, lf], axis=-1).reshape(n_cells * n_local, n_face_nodes)
        uniq, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        inverse = np.asarray(inverse).ravel()

        # The two owners of each shared facet: order the slots by facet id, then a facet used twice
        # occupies two adjacent positions. A stable sort keeps that pair in cell order.
        slot_cell = np.repeat(np.arange(n_cells, dtype=np.int64), n_local)
        order = np.argsort(inverse, kind="stable")
        cell_sorted = slot_cell[order]
        starts = np.searchsorted(inverse[order], np.arange(len(uniq), dtype=np.int64))
        shared = np.where(counts == 2)[0]
        return {
            "cells": np.stack([cell_sorted[starts[shared]], cell_sorted[starts[shared] + 1]], axis=1),
            "nodes": uniq[shared],
        }

    def _facet_ridges(self):
        """:meth:`_interior_facets`, grouped by the **ridge** each facet borders.

        A ridge is the facet's own facet — a *point* in 2-D, an *edge* in 3-D — so two interior
        facets sharing a ridge are neighbours on the material boundary, and the angle between them
        is that boundary's discrete curvature. This is the traversal a bending functional needs,
        the way :meth:`_interior_facets` alone is the traversal a perimeter needs.

        Returns :meth:`_interior_facets`' ``cells`` and ``nodes``, plus:
            ``facet_ridge`` ``(n_facets, n_local_ridges)`` int — which ridge each of the facet's
                sides belongs to. 2 per facet in 2-D (its endpoints), 3 in 3-D (its edges).
            ``ridge_nodes`` ``(n_ridges, n_ridge_nodes)`` int — the ridge's own corners: 1 in 2-D,
                2 in 3-D. Its measure follows — a point counts 1, an edge contributes its length.

        **A ridge collects every incident interior facet, not two.** In 3-D a mesh edge is shared
        by a whole fan of tetrahedra, hence by a fan of faces — 6 on average, not 2 — so there is
        no such thing as "the" neighbour across it. Which of them the material boundary actually
        runs through is a property of the *density*, not of the mesh, and so cannot be decided
        here; a functional over this table has to weight the pairs by their density jump and let
        the ones that carry no boundary contribute nothing. Grouping rather than pairing is what
        leaves that open.
        """
        facets = self._interior_facets()
        nodes = facets["nodes"]  # (F, n_face_nodes)
        # The facet's own facets. An edge's ridges are its two endpoints; a triangle's are its
        # three edges. Both are "drop one corner", which is why the tables are one line each.
        local = np.array([[0], [1]] if nodes.shape[1] == 2 else [[0, 1], [1, 2], [0, 2]], dtype=np.int64)
        keys = np.sort(nodes[:, local], axis=-1).reshape(-1, local.shape[1])
        uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        return {
            **facets,
            "facet_ridge": np.asarray(inverse).reshape(nodes.shape[0], local.shape[0]),
            "ridge_nodes": uniq,
        }

    def patch_filter(self):
        """The patch filter of eq. (17)-(19) as a pure ``(n_cells,) -> (n_cells,)`` callable.

        Jung, Yun & Kim, *Computers & Structures* **331** (2026) 108403, Sec. 2.3.2. It maps the
        design density to the **physical** density, and it is a manufacturability operator rather
        than a smoothing one: it drives to zero exactly those elements whose surroundings make the
        layout unbuildable, and leaves every other element untouched.

        Around each vertex of element ``k`` the elements form a patch, walked counterclockwise
        (:meth:`_patch_topology`). For that patch,

            f_k = [ prod_{i=2}^{N-2} { 1 - r_i (1 - mean(r_1..r_{i-1})) (1 - mean(r_{i+1}..r_{N-1})) }
                    * { 1 - r_k (1 - (r_1 + r_{N-1}) / 2) } ] ^ (1 / (N - 2))

        with ``r_1 ... r_{N-1}`` the other elements in order. The product detects a **one-node
        connection** -- a dense element joined to the rest of the structure through this vertex
        alone -- and the final factor a **single dense element** in an otherwise void patch, which
        puts a sharp corner on the boundary. Both drive ``f_k`` to zero; a sound patch leaves it at
        one. The physical density is ``rho_bar_k = rho_k (f^I + f^J + f^K) / P_k`` over the
        element's three vertices, ``P_k`` counting only the patches with at least three elements
        (eq. 19). With SIMP downstream a suppressed element's stiffness vanishes, so the
        configuration removes itself.

        **Boundary patches drop the final factor** (Fig. 2d): one-node connections are still
        suppressed there, but a single dense element on the domain boundary is *preserved*, since
        it costs little smoothness and helps keep a natural boundary profile. The paper states this
        rule in prose without an equation, so the placement is our reading; the value stays 1 when
        nothing is detected either way, so both branches remain on one scale.

        Two ways to use it, and a design needs both::

            rho.constrain(d.patch_filter())   # the PHYSICS sees rho_bar (paramax reparameterises
                                              # before every forward pass; MMA still steps in rho)
            rho_bar = rho.patch()             # the same map as a trace node, for constraints,
                                              # reporting and `crux.eval`

        The filter is non-local -- an element's physical density depends on its whole
        neighbourhood -- so it cannot be written inside the weak form, where the kernel sees one
        element at a time. That is why the physics route is a reparameterisation.
        """
        topo = self._patch_topology()
        others = jnp.asarray(topo["others"], dtype=jnp.int32)  # (K, 3, M) with -1 padding
        n_int = jnp.asarray(topo["size"], dtype=jnp.int32)  # (K, 3)
        interior = jnp.asarray(~topo["boundary"])  # (K, 3)
        m = others.shape[-1]
        pos = jnp.arange(m, dtype=jnp.int32)[None, None, :]  # array index p; r_{p+1} of the paper

        def _patch(rv):
            r = jnp.asarray(rv).reshape(-1)
            n = n_int  # (K, 3) patch size N
            vals = jnp.where(others >= 0, r[jnp.maximum(others, 0)], 0.0)  # (K, 3, M)
            live = (pos < (n - 1)[..., None]).astype(vals.dtype)  # entries 1..N-1 are real
            vals = vals * live
            csum = jnp.cumsum(vals, axis=-1)  # csum[p] = sum_{j<=p+1} r_j
            total = jnp.sum(vals, axis=-1, keepdims=True)

            # Factor i of the product, at array index p = i - 1, live for 1 <= p <= N-3.
            denom_pre = jnp.maximum(pos, 1).astype(vals.dtype)  # i - 1
            pre = jnp.concatenate([jnp.zeros_like(csum[..., :1]), csum[..., :-1]], -1) / denom_pre
            denom_suf = jnp.maximum((n - 2)[..., None] - pos, 1).astype(vals.dtype)  # N - i - 1
            suf = (total - csum) / denom_suf
            term = 1.0 - vals * (1.0 - pre) * (1.0 - suf)
            active = ((pos >= 1) & (pos <= (n - 3)[..., None])).astype(vals.dtype)
            prod = jnp.prod(jnp.where(active > 0, term, 1.0), axis=-1)  # (K, 3)

            # The final factor: k itself dense between two void neighbours in the patch.
            r_first = vals[..., 0]
            r_last = jnp.take_along_axis(vals, jnp.clip(n - 2, 0, m - 1)[..., None], axis=-1)[..., 0]
            rk = r[:, None]
            last = 1.0 - rk * (1.0 - 0.5 * (r_first + r_last))
            last = jnp.where(interior, last, 1.0)  # preserved on the boundary (Fig. 2d)

            valid = n >= 3
            expo = 1.0 / jnp.maximum(n.astype(vals.dtype) - 2.0, 1.0)
            f = jnp.where(valid, jnp.clip(prod * last, 0.0, None) ** expo, 0.0)
            p_k = jnp.sum(valid.astype(f.dtype), axis=-1)  # (K,)
            # P_k = 0 means no patch around this element reaches three elements; there is nothing
            # to judge it by, so it passes through unchanged rather than becoming 0/0.
            return r * jnp.where(p_k > 0, jnp.sum(f, axis=-1) / jnp.maximum(p_k, 1.0), 1.0)

        return _patch

    # Local edges of a tetrahedron as vertex-index pairs. Only the six pairs matter here (a fan is
    # keyed by the edge's two GLOBAL vertices, not by a local slot), so this is written out rather
    # than taken from BASIX_TET_EDGES -- nothing indexes these against an element table.
    _TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

    def _patch_topology(self):
        """The element patches eq. (17)-(19) walks — vertex fans in 2-D, edge fans in 3-D.

        Jung, Yun & Kim, *Computers & Structures* **331** (2026) 108403. The formula's indices
        ``rho_{k,1} ... rho_{k,N-1}`` are a walk around a patch, with ``rho_{k,1}`` and
        ``rho_{k,N-1}`` the two elements sharing a facet with ``k``, so the patch has to come back
        as an ORDER, not a set.

        Returns a dict of numpy arrays, all host-side and computed once:
            ``others``   ``(n_cells, P, Nmax-1)`` int — the ordered other-element ids, ``-1`` padded.
            ``size``     ``(n_cells, P)`` int — ``N``, the patch's element count, including ``k``.
            ``boundary`` ``(n_cells, P)`` bool — whether that patch is open (touches the boundary).

        ``P`` is the number of patches an element belongs to: **3 vertices** of a triangle, **4** of
        a quadrilateral, or the **6 edges** of a tetrahedron.

        **Quadrilaterals use vertex patches, like triangles, and are the sharpest case measured.**
        Nothing in the walk is simplex-specific — the fan is ordered by the angle of each incident
        cell's centroid about the shared vertex, which reads a quad exactly as it reads a triangle.
        What changes is the patch SIZE, and eq. (18) is a geometric mean over ``N - 2`` factors, so
        size is what governs its contrast: a structured quad mesh has valence 4 against a
        triangulation's ~6, and ``tests/test_patch_filter_scaling.py`` measures a hinge scoring
        **0.001** of solid at ``N = 4`` against 0.04 at ``N = 6``. A deforming structured grid also
        holds that valence fixed wherever its nodes go, so unlike an unstructured mesh the criterion
        behaves identically at every vertex.

        **Why edges and not vertices in 3-D.** Around an interior edge, a tet's four faces contain
        both endpoints in exactly two cases, so the fan's dual graph is 2-regular — a cycle — and
        eq. (18) transfers verbatim with ``N^I -> N^edge``. Around an interior *vertex* the dual is
        3-regular and there is no total order to walk at all, and the patch is far larger:
        ``4T/V ~ 27`` against ``6T/E ~ 5.2`` for the edge fan on a Delaunay tetrahedral mesh. That
        size is the real obstacle rather than the ordering — eq. (18) is a geometric mean, so its
        contrast collapses as the patch grows, measured in ``tests/test_patch_filter_scaling.py``
        as a hinge scoring 0.04 of solid at ``N=6`` but 0.85 at ``N=27``. The edge fan lands at
        ``N ~ 5``, where the criterion is at its sharpest.

        The **ordering is taken once, from the current mesh**. Connectivity is fixed under
        ``.trainable()`` coordinates (relocation, not remeshing), so the patches themselves never
        change; only a distortion large enough to reorder the fan would invalidate the walk, which
        the geometric constraints of eq. (24)-(28) exist to prevent.
        """
        cells, kind = self._cells_topo()
        dim = int(self.dimension)
        if kind == "tetra":
            return self._edge_fan_topology(cells)
        if dim != 2 or kind not in ("triangle", "quad"):
            raise NotImplementedError(
                f"domain._patch_topology(): triangles or quadrilaterals in 2-D, tetrahedra in 3-D; got {kind!r} in {dim}-D."
            )
        pts = np.asarray(self.mesh.points)[:, :dim]
        n_cells, n_vert = cells.shape
        centroids = pts[cells].mean(axis=1)

        incident: List[List[int]] = [[] for _ in range(pts.shape[0])]
        for k, cell in enumerate(cells):
            for n in cell:
                incident[int(n)].append(k)

        # A vertex is on the domain boundary iff one of its incident edges is used by one cell only.
        # The cell's edges are its consecutive corner pairs, which is the same statement for a
        # triangle and a quadrilateral -- both list their corners in cyclic order.
        local_edges = tuple((i, (i + 1) % n_vert) for i in range(n_vert))
        edge_count: dict = {}
        for cell in cells:
            for a, b in local_edges:
                e = (int(min(cell[a], cell[b])), int(max(cell[a], cell[b])))
                edge_count[e] = edge_count.get(e, 0) + 1
        on_boundary = np.zeros(pts.shape[0], dtype=bool)
        for (a, b), c in edge_count.items():
            if c == 1:
                on_boundary[a] = on_boundary[b] = True

        ccw = {}
        for n, ks in enumerate(incident):
            if not ks:
                continue
            rel = centroids[ks] - pts[n]
            ang = np.arctan2(rel[:, 1], rel[:, 0])
            ccw[n] = [ks[i] for i in np.argsort(ang)]

        n_max = max((len(v) for v in ccw.values()), default=1)
        others = np.full((n_cells, n_vert, max(n_max - 1, 1)), -1, dtype=np.int64)
        size = np.zeros((n_cells, n_vert), dtype=np.int64)
        boundary = np.zeros((n_cells, n_vert), dtype=bool)
        for k, tri in enumerate(cells):
            for v, n in enumerate(tri):
                ring = ccw[int(n)]
                q = ring.index(k)
                rest = ring[q + 1 :] + ring[:q]  # counterclockwise, starting adjacent to k
                others[k, v, : len(rest)] = rest
                size[k, v] = len(ring)
                boundary[k, v] = bool(on_boundary[int(n)])
        return {"others": others, "size": size, "boundary": boundary}

    def _edge_fan_topology(self, cells):
        """The 3-D half of :meth:`_patch_topology`: the tetrahedra around each edge, in fan order.

        For a tet ``(a,b,c,d)`` containing edge ``(a,b)``, only faces ``(a,b,c)`` and ``(a,b,d)``
        contain both endpoints, so each tet in the fan has exactly two neighbours and the fan is a
        **cycle** — the property that makes eq. (18)'s walk well defined without any angular sort.
        Two tets are adjacent in it when they share a face through the edge, which is exactly when
        their *far* vertices (the two that are not ``a`` or ``b``) overlap. That is the whole
        traversal: no geometry is read, only connectivity, which is why the fan is valid for any
        node positions the optimiser reaches.

        A **boundary** edge is an open chain rather than a cycle — its end tets have one neighbour —
        and is flagged so :meth:`patch_filter` applies the Fig. 2c-d boundary rule.
        """
        n_cells = cells.shape[0]
        edges: dict = {}
        for k in range(n_cells):
            t = cells[k]
            for slot, (i, j) in enumerate(self._TET_EDGES):
                a, b = int(t[i]), int(t[j])
                edges.setdefault((min(a, b), max(a, b)), []).append((k, slot))

        rings: dict = {}
        n_max = 1
        for (a, b), members in edges.items():
            ks = [k for k, _ in members]
            # The two vertices of each tet that are NOT on the edge; sharing one means sharing the
            # face through the edge, i.e. being neighbours in the fan.
            far = [tuple(int(v) for v in cells[k] if int(v) not in (a, b)) for k in ks]
            by_vertex: dict = {}
            for idx, pair in enumerate(far):
                for v in pair:
                    by_vertex.setdefault(v, []).append(idx)
            adj: List[List[int]] = [[] for _ in ks]
            for lst in by_vertex.values():
                if len(lst) == 2:  # an interior face: exactly two tets meet across it
                    adj[lst[0]].append(lst[1])
                    adj[lst[1]].append(lst[0])
            closed = all(len(nb) == 2 for nb in adj)
            if closed and len(ks) > 2:
                # 2-regularity is the structural claim this rests on; a violation means a
                # non-manifold mesh or a mis-extracted patch, and would silently give eq. (18) a
                # walk that revisits an element.
                assert sum(len(nb) for nb in adj) == 2 * len(ks), f"edge ({a},{b}) fan is not a cycle"
            start = 0 if closed else next(i for i in range(len(ks)) if len(adj[i]) < 2)
            order, seen, cur = [start], {start}, start
            while len(order) < len(ks):
                nxt = next((j for j in adj[cur] if j not in seen), None)
                if nxt is None:  # a fan split by a non-manifold edge; keep what was reachable
                    break
                order.append(nxt)
                seen.add(nxt)
                cur = nxt
            rings[(a, b)] = ([ks[i] for i in order], closed)
            n_max = max(n_max, len(order))

        n_slots = len(self._TET_EDGES)
        others = np.full((n_cells, n_slots, max(n_max - 1, 1)), -1, dtype=np.int64)
        size = np.zeros((n_cells, n_slots), dtype=np.int64)
        boundary = np.zeros((n_cells, n_slots), dtype=bool)
        for (a, b), members in edges.items():
            ring, closed = rings[(a, b)]
            for k, slot in members:
                if k not in ring:  # dropped by a broken traversal above
                    continue
                q = ring.index(k)
                rest = ring[q + 1 :] + ring[:q]  # fan order, starting adjacent to k
                others[k, slot, : len(rest)] = rest
                size[k, slot] = len(ring)
                boundary[k, slot] = not closed
        return {"others": others, "size": size, "boundary": boundary}

    def variable(
        self,
        tag: str,
        sample: Union[Tuple[Optional[int], Optional[Callable]], np.ndarray, jnp.ndarray] = (None, None),
        resampling_strategy=None,
        normals: bool = False,
        reverse_normals: bool = False,
        follow_normals: bool = False,
        view_factor: bool = False,
        point_data: bool = False,
        split: bool = False,
        return_indices=False,
        time_value: Optional[float] = None,
        where=None,
        region=None,
        nodes=None,
    ) -> Any:
        """Create Variable placeholders for a tagged point set or tensor.

        Args:
            tag: Name of the point set (e.g., 'interior', 'boundary')
                or tensor tag (e.g., 'diffusivity')
            where: Optional spatial predicate ``f(x, y[, z]) -> bool`` (or a shapely geometry).
                 When given, the region ``tag`` is defined on the fly -- exactly as
                 :meth:`tag` would -- and then its coordinates are returned, so naming a
                 region and grabbing its coords is a single call::

                     xl, yl, zl, _ = dom.variable("left", where=lambda x, y, z: x < 1e-6)
            sample: Optional sampling specification for this tag:
                - (n_samples, sampler) tuple to trigger sampling
                - np.ndarray / jnp.ndarray to register a tensor tag

                When ``sample`` is an array, the leading dimension determines
                how the tensor is routed by the compiler:

                  * ``shape[0] == B`` (the domain's effective batch count) —
                    vmapped over the batch axis, one row per sample.
                  * ``shape[0] == 1`` — broadcast across the batch.
                  * ``shape[0]`` anything else — *shared*: the full array is
                    exposed at every step (use this for labeled supervised
                    data, lookup tables, or gather indices that are not
                    aligned with the physics batch).

                A routed tensor of rank >= 3 is ``(B, T, ...)``. A missing time axis is
                inserted where axis 1 cannot be time -- a steady ``(B, H, W, C)``, or
                per-node data ``(B, n, k)`` whose ``n`` is a point set's node count --
                and refused where it could be; ``(B, 1, n, k)`` is never ambiguous.

            resampling_strategy: Optional ResamplingStrategy for adaptive point selection
            normals: If True, also compute and return normal vectors for this tag
            reverse_normals: If True, flip the sign of the normal vectors
            follow_normals: If True, the normal is the **deformed** surface's normal, recomputed from
                ``x = X + u`` each time the residual is evaluated, instead of the reference surface's.
                That is the difference between a **dead** load and a **follower** load: gravity still
                points down after a body tips over (reference), while pressure stays perpendicular to
                the skin however the skin moves (deformed). Contact belongs with pressure — the contact
                force is normal to the surfaces that are actually touching.

                **Use it with finite-strain kinematics, not with** ``sym(grad u)``. The reference and
                deformed normals differ by ``O(theta)`` for a surface rotation ``theta``, and that is
                exactly the regime where the small-strain measure also fails: ``sym(grad u)`` is not
                rotation invariant, so a pure rotation manufactures ``cos(theta) - 1`` of strain out of
                nothing. Measured on a sheet-forming march at 38 degrees, ``||sym(grad u)|| = 0.300``
                against a Green-Lagrange strain of ``1.9e-17``. Following the normal there buys a better
                force *direction* applied to a materially wrong *stress*, which is worse than either
                mistake alone because it looks more correct. Write ``F = I + grad u``,
                ``E = (F^T F - I)/2`` and a PK stress, and then follow the normal.

                It makes the form **nonlinear**: the traction direction now depends on the solution, so
                a form that assembles as ``linear`` without it needs a Newton solve with it.
            view_factor: If True, also compute the diffuse view-factor matrix of this boundary point set
                (and its visibility matrix), stored as the tensor tags ``f_<tag>`` and ``v_<tag>``. Not
                supported on batched domains.
            point_data: With an array ``sample``, store it as per-point data in the context rather than
                as a tensor (parameter) tag.
            split: Return the coordinate Variables as separate elements (``x, y, [z], t``) rather than
                packed.
            return_indices: Whether to also return the indices of the selected mesh points.
            time_value: For a time-dependent domain, the time at which an ``"initial"`` or fixed-time
                slice is taken (default: the start time).
            region: With ``where=``, restrict the new tag to one body or region -- the way to pick a
                single side of a non-conforming interface.
            nodes: For a spectral problem (``domain.unknown(space="spectral", ...)``): the node set the points
                belong to -- a spectral unknown (its own nodes) or ``jno.sp.gauss(...)`` /
                ``jno.sp.lobatto(...)``. Without it, a domain with a spectral unknown hands back the first such
                unknown's nodes on ``tag``; no mesh is built. See ``docs/methods/spectral.md``.

        Returns:
            For point sets: Tuple of Variable placeholders, one per dimension.
            For point sets with normals=True: with ``split=True``, the flat tuple of coordinate + normal
                *component* variables ``(x, y, [z], t, nx, ny, [nz])``; with ``split=False`` (the default),
                the boundary normal as a **single vector** Variable — so it drops straight into vector ops,
                e.g. ``u.vector.cross(domain.variable(region, normals=True))``. (Coordinates in that case come
                from a separate ``domain.variable(region)`` / ``split=True`` call.)
            For tensor tags: Single TensorTag placeholder.
        """

        # A spectral problem's points are the nodes of a spectral space, resolved by tag (no mesh, no sampling).
        if nodes is not None or (
            self.__dict__.get("_spectral_unknowns")
            and isinstance(sample, tuple)
            and sample == (None, None)
            and where is None
            and not point_data
        ):
            from .._spectral.domain import spectral_variable

            handled = spectral_variable(self, tag, nodes, normals=normals, split=split, time_value=time_value)
            if handled is not None:
                tag, sample, normals = handled, None, normals
        # Define-and-fetch: a predicate names the region here, then we return its coordinates.
        # `region=` restricts it to one body -- the only way to pick a single side of a
        # non-conforming interface, whose two surfaces share coordinates exactly. See `tag`.
        if where is not None:
            self.tag(tag, where, region=region)
        elif region is not None:
            raise TypeError("domain.variable: `region=` applies only with `where=`, which is what it restricts.")

        # Optional sampling / tensor-tag attachment
        if sample is not None:
            if _is_lazy_source(sample):
                # A LAZY source: anything array-like that jNO can slice without reading -- an
                # h5py.Dataset, a zarr.Array, an np.memmap. Stored as the handle itself, never
                # materialized here, so the dataset may exceed memory. It is read one batch at a
                # time by `core.solve(offload_data=True)`, which is the only path that can stream
                # it; the on-device path has to hold the whole array and refuses (see core.solve).
                if point_data:
                    self.context[tag] = sample
                else:
                    self._check_lazy_tensor_layout(tag, sample)
                    self.context[tag] = sample
                    self._param_tags.add(tag)
            elif isinstance(sample, jnp.ndarray) or isinstance(sample, np.ndarray):
                # Attach as tensor tag (parameter field) or point data.
                # Three shape conventions for tensor tags are documented above
                # and routed in jno/trace_compiler.py at attach time; we do
                # not validate the leading dim here.
                if point_data:
                    self.context[tag] = sample
                else:
                    # a host array is used as it is (no second copy in RAM: jnp.asarray would make one); it goes to
                    # the device per batch, or whole on the on-device path, when the solve places the context
                    tensor = np.asarray(sample) if isinstance(sample, np.ndarray) else jnp.asarray(sample)
                    if tensor.ndim < 1:
                        tensor = tensor.reshape(1, 1)
                    self.context[tag] = self._normalize_tensor_time_axis(tag, tensor)
                    self._param_tags.add(tag)
            elif not isinstance(sample, tuple):
                raise TypeError(
                    f"domain.variable({tag!r}, sample=...): expected a sampling spec `(n, sampler)`, an array, "
                    f"or a lazy array-like exposing BOTH `.shape` and `__getitem__` (h5py.Dataset, zarr.Array, "
                    f"np.memmap). Got {type(sample).__name__}"
                    + (" -- it has `.shape` but is not indexable." if hasattr(sample, "shape") else ".")
                )

        # ------------------------------------------------------------------
        # Clean API for initial condition:
        #   x0, y0, t0 = domain.variable("initial", split=True)
        #
        # requested_tag = public tag returned to the user.
        # source_tag    = internal mesh/context tag used for sampling.
        #
        # For time-dependent domains, "initial" means t = self.time[0].
        # If an explicit "initial" mesh pool exists, sample from it.
        # Otherwise fall back to "interior" but materialize the result
        # under the public tag "initial".
        # ------------------------------------------------------------------
        requested_tag = tag
        source_tag = requested_tag

        if requested_tag == "initial" and self._is_time_dependent and self.time is not None:
            if time_value is None:
                time_value = float(self.time[0])

            if requested_tag not in self._mesh_pool and "interior" in self._mesh_pool:
                source_tag = "interior"

        sample_tag = source_tag

        # An INTERFACE tag (`A|B`) is the mesher's shared conforming facet between two regions. No
        # amount of point sampling reconstructs it, so naming one on a deferred domain IS a request
        # for the mesh -- served rather than refused, and only for a tag whose two halves are both
        # known regions, so a typo still gets the "unknown tag" message instead of a surprise build.
        if self.__dict__.get("_lazy_plan") is not None and _is_interface_tag(sample_tag, self._lazy_plan):
            self._build_deferred_mesh()

        if self._is_geometry_tag(sample_tag) and isinstance(sample, tuple) and len(sample) > 0:
            if sample[0] is None:
                # "No count" on a mesh-free domain could mean collocation points or the node set,
                # and which is right depends on what the caller does *later* -- so it is settled by
                # whether a resolution was ever declared. `size=` is that declaration: asking for a
                # mesh of a given density and then for "the interior" unambiguously means its nodes,
                # and that is what a convergence study over `size` is built on. With no `size=` there
                # is no declared resolution and nothing to hand back, so it refuses rather than
                # inventing one -- guessing there would be silent, since finite differences over a
                # single collocation point return a number, just not the one that was asked for.
                if _declared_size(self.__dict__.get("_lazy_plan")) is None:
                    raise ValueError(
                        f"domain.variable({tag!r}): this domain is mesh-free and no mesh size was "
                        f"declared, so the tag has no node set to hand back and no natural point "
                        f"count. Say which you want:\n"
                        f"  - continuous collocation points:  variable({tag!r}, sample=(n, None))\n"
                        f"  - a mesh's nodes:                 give the shape a size, e.g. "
                        f"shape.rect(..., size=0.05), or read d.mesh first\n"
                        f"Mesh-free sampling is opt-in precisely so that neither is chosen for you."
                    )
                self._build_deferred_mesh()  # a declared resolution: hand back that mesh's nodes

        if (
            (sample_tag in self._mesh_pool.keys() or self._is_geometry_tag(sample_tag))
            and isinstance(sample, tuple)
            and len(sample) > 0
            and isinstance(sample[0], (int, type(None)))
        ):
            # Sample points for this tag on demand.
            self.sample_dict.append([sample_tag, (None, None), resampling_strategy, normals, view_factor])

            # Pass time_value through so "initial" / fixed-time slices can be materialized.
            points, idx, sampled_tag = self.sample(
                {sample_tag: sample},
                normals,
                return_indices,
                time_value=time_value,
            )

            # If user asked for "initial" but we sampled from "interior",
            # expose the sampled/sliced data under "initial".
            if requested_tag != sampled_tag:
                if sampled_tag in self.context:
                    self.context[requested_tag] = self.context[sampled_tag]

                sampled_time_tag = f"__time_{sampled_tag}__"
                requested_time_tag = f"__time_{requested_tag}__"

                if sampled_time_tag in self.context:
                    self.context[requested_time_tag] = self.context[sampled_time_tag]
                elif time_value is not None:
                    base_time = self.context.get("__time__", np.asarray([[time_value]], dtype=default_np_float_dtype()))
                    dtype = np.asarray(base_time).dtype
                    self.context[requested_time_tag] = np.asarray([[time_value]], dtype=dtype)

                if normals and f"n_{sampled_tag}" in self.context:
                    self.context[f"n_{requested_tag}"] = self.context[f"n_{sampled_tag}"]

                tag = requested_tag
            else:
                tag = sampled_tag

            # Safety: if a fixed time was requested, ensure the tag-specific
            # temporal context exists even when sample(...) did not create it.
            if time_value is not None:
                requested_time_tag = f"__time_{tag}__"
                if requested_time_tag not in self.context:
                    base_time = self.context.get("__time__", np.asarray([[time_value]], dtype=default_np_float_dtype()))
                    dtype = np.asarray(base_time).dtype
                    self.context[requested_time_tag] = np.asarray([[time_value]], dtype=dtype)

        # Store resampling strategy if provided
        if resampling_strategy is not None:
            self._resampling_strategies[tag] = resampling_strategy

        # Check if it's a parametric (TensorTag) entry
        if tag in self._param_tags:
            if split:
                return tuple(TensorTag(tag=tag, dim_index=i, domain=self) for i in range(sample.shape[-1]))  # type: ignore[attr-defined,union-attr]
            else:
                return TensorTag(tag=tag, domain=self)

        if point_data:
            if split:
                return tuple(Variable(tag=tag, dim=[i, i + 1], domain=self) for i in range(sample.shape[-1]))  # type: ignore[attr-defined,union-attr]
            else:
                return Variable(tag=tag, dim=[0, None], domain=self)

        if tag not in self.context:
            available = sorted(k for k in self.context.keys() if not k.startswith("__"))
            mesh_keys = sorted(getattr(self, "_mesh_pool", {}).keys())
            if tag in mesh_keys:
                hint = (
                    f"Tag '{tag}' exists in the mesh pool but has not been sampled yet. "
                    f"Call domain.variable('{tag}', sample=(n, sampler)) to materialize it."
                )
            else:
                hint = (
                    f"Tag '{tag}' is not in the mesh pool or context. "
                    f"Available context tags: {available}. "
                    f"Available mesh-pool tags: {mesh_keys}."
                )
            raise ValueError(hint)

        fem_meta = None
        if getattr(self, "_variational_initialized", False):
            fem_meta = getattr(self, "_variational_sampling_registry", {}).get(tag, None)

        # Create Variable placeholder for each spatial dimension
        coord_vars: List[Any] = [
            Variable(tag=tag, dim=[i, i + 1], domain=self, axis="spatial", fem_meta=fem_meta) for i in range(self.dimension)
        ]

        # Always add temporal variable.
        # If a time-specialized tag exists for this sampled point set
        # (e.g. "__time_interior_0__"), use it; otherwise fall back to "__time__".
        time_tag = f"__time_{tag}__" if f"__time_{tag}__" in self.context else "__time__"

        coord_vars.append(
            Variable(
                tag=time_tag,
                dim=[0, 1],
                domain=self,
                axis="temporal",
                fem_meta=None,
            )
        )

        if normals:
            if f"n_{tag}" not in self.context:
                raise ValueError(
                    f"domain.variable('{tag}', normals=True): no outward normals found for "
                    f"tag '{tag}'. Normals are only available for boundary tags on mesh-based "
                    "domains. Check that the tag refers to a boundary region."
                )
            if reverse_normals:
                self.context[f"n_{tag}"] = -self.context[f"n_{tag}"]
            if follow_normals:
                # Recorded on the DOMAIN, not on the returned symbol: the assembler binds `n_{region}`
                # per boundary facet when it walks the surface terms, so this is where it has to look.
                self.__dict__.setdefault("_follow_normals", set()).add(tag)
            # ``split`` controls the *shape* of the normal (mirroring the tensor-tag path): ``split=True``
            # appends the normal's scalar components to the flat ``(x, y, [z], t, nx, ny, [nz])`` tuple;
            # ``split=False`` (the default) returns the boundary normal as a **single vector** so it drops
            # straight into vector ops, e.g. ``u.vector.cross(d.variable(region, normals=True))`` — no need
            # to slice the components out and rebuild them. (Coordinates are still available via
            # ``d.variable(region, ..., split=True)`` or a plain ``d.variable(region)`` call.)
            if not split and not view_factor and not return_indices:
                return Variable(tag=f"n_{tag}", dim=[0, len(self.spatial)], domain=self)
            coord_vars += [Variable(tag=f"n_{tag}", dim=[i, i + 1], domain=self) for i in range(len(self.spatial))]

        if view_factor and hasattr(self, "mesh_connectivity"):
            # Only take the first batch index
            Nrm = -self.context[f"n_{tag}"][0, ...]  # Reverse the normals
            P = self.context[tag][0, ...]

            ds = self.mesh_connectivity["nodal_ds"][self.mesh_connectivity["boundary_indices"]]

            if ds.shape[0] != P.shape[0]:
                ds = self.ds * np.ones(P.shape[0])
                self.log.warning("Size of elements is constant due to mismatch in boundary array.")

            all_bp = self.mesh_connectivity["boundary_points"]
            all_VM = self.mesh_connectivity["VM"]
            subset_bp = P[0]

            # Check if all points are in the global boundary points (outer boundary)
            # If not, compute a local visibility matrix for internal boundaries
            point_to_idx = {tuple(pt): i for i, pt in enumerate(all_bp)}
            points_in_boundary = [tuple(pt) in point_to_idx for pt in subset_bp]

            if all(points_in_boundary):
                # All points are on outer boundary, use global visibility matrix
                subset_indices = np.array([point_to_idx[tuple(pt)] for pt in subset_bp])
                subset_VM = all_VM[np.ix_(subset_indices, subset_indices)]
            else:
                # Internal boundary - compute local visibility matrix
                # Order points into a proper closed polygon first
                order = self._order_boundary_loop(subset_bp)
                ordered_bp = subset_bp[order]
                edges = np.array(
                    [[i, (i + 1) % len(ordered_bp)] for i in range(len(ordered_bp))],
                    dtype=np.int32,
                )
                ordered_VM = self.get_visibility_matrix_raytrace(ordered_bp, edges, n_ray_samples=3)
                # Map VM back to original point order
                inv_order = np.argsort(order)
                subset_VM = np.asarray(ordered_VM)[np.ix_(inv_order, inv_order)]

            if self.dimension == 1:
                VF = self.get_view_factor_1d(P[0], subset_VM, Nrm[0], ds)
            elif self.dimension == 2:
                VF = self.get_view_factor_2d(P[0], subset_VM, Nrm[0], ds)
            elif self.dimension == 3:
                VF = self.get_view_factor_3d(P[0], subset_VM, Nrm[0], ds)
            else:
                raise ValueError(
                    f"view_factor=True is only supported for spatial dimension 1, 2, or 3 (got dimension={self.dimension})."
                )

            # view_factor stores tensors with a hard-coded batch size of 1.
            # Reject the batched-domain case explicitly instead of silently
            # producing wrong results when the domain has been merged via `+`.
            batch_count = getattr(self, "_batch_count", 1) or 1
            if batch_count > 1:
                raise NotImplementedError(
                    f"view_factor=True is not supported on batched domains "
                    f"(_batch_count={batch_count}). Compute view factors on a "
                    "single-batch domain or open an issue if you need this."
                )
            self.context[f"v_{tag}"] = subset_VM[None, None, ...]
            self._param_tags.add(f"v_{tag}")
            self.context[f"f_{tag}"] = VF[None, ...]
            self._param_tags.add(f"f_{tag}")
            coord_vars += [TensorTag(tag=f"f_{tag}", domain=self)]

        # if view_factor and not hasattr(self, "mesh_connectivity"):
        #    self.log.error("In order to calcuate the view factor please set compute_mesh_connectivity in the domain initialization to true.")

        if return_indices:
            coord_vars += [idx]

        return tuple(coord_vars)

    def distance_function(
        self,
        tag: str = "interior",
        boundary_tags=None,
        name=None,
    ):
        """Compute minimum distance from boundary to each sampled point at *tag*.

        Returns a Variable placeholder of shape (N, 1) per batch — suitable
        for hard Dirichlet BC enforcement::

            d = dom.distance_function("interior")
            u_phys = net(jno.np.concat([x, y], axis=-1)) * d  # u=0 on ∂Ω

        Args:
            tag: Source tag whose points get distances computed.
            boundary_tags: Tags used as boundary reference. Defaults to
                ["boundary"] if present, else all non-interior tags.
            name: Context key for the result. Auto-generated if None.
        """
        import numpy as _np

        # --- resolve interior points ---
        if tag in self._mesh_pool:
            pts = _np.asarray(self._mesh_pool[tag])
        elif tag in self.context:
            raw = self.context[tag]
            # context shape is (B, 1, N, D) or (1, 1, N, D); use first batch
            pts = _np.asarray(raw[0, 0])
        else:
            raise ValueError(f"distance_function: tag '{tag}' not found in mesh_pool or context.")

        pts_spatial = pts[:, : self.dimension]

        # --- resolve boundary points ---
        if boundary_tags is None:
            if "boundary" in self._mesh_pool:
                boundary_tags = ["boundary"]
            else:
                boundary_tags = [t for t in self._mesh_pool if t not in (tag, "initial")]

        bdry_parts = [_np.asarray(self._mesh_pool[t])[:, : self.dimension] for t in boundary_tags if t in self._mesh_pool]
        if not bdry_parts:
            raise ValueError(f"distance_function: no boundary tags found (tried {boundary_tags}).")
        bdry_pts = _np.vstack(bdry_parts)

        # --- compute distances ---
        try:
            from scipy.spatial import cKDTree

            tree = cKDTree(bdry_pts)
            dists, _ = tree.query(pts_spatial)
        except ImportError:
            diffs = pts_spatial[:, None, :] - bdry_pts[None, :, :]
            dists = _np.sqrt((diffs**2).sum(-1)).min(-1)

        # Store as (1, 1, N, 1) — same layout as other context entries
        dist_arr = dists.astype(_np.float32)[_np.newaxis, _np.newaxis, :, _np.newaxis]
        dist_tag = name or f"__dist_{tag}__"
        self.context[dist_tag] = dist_arr
        self._param_tags.add(dist_tag)

        return Variable(tag=dist_tag, dim=[0, 1], domain=self, axis="spatial")

    def __getitem__(self, tag: str) -> Tuple[Variable, ...]:
        """Shorthand for domain.variable(tag).

        Example::

            x, y = domain['interior']
        """
        return self.variable(tag)

    @staticmethod
    def _chain_edges_to_loop(edges):
        """Chain a set of ``(a, b)`` edge pairs into one ordered path of point indices.

        Handles both a **closed loop** (every node degree 2 -> N edges give N nodes) and an **open
        chain** (a box face: two endpoints of degree 1 -> N edges give N+1 nodes). The open case must
        keep *both* endpoints: a shared corner is an endpoint of a face's chain, and dropping it (the
        old closed-loop-only walk did) removes the corner from that face's tag -- which silently breaks
        multidirectional periodicity, where a corner must belong to every face it lies on.

        Args:
            edges: List of 2-tuples (global point indices) forming a single connected path/loop.

        Returns:
            np.ndarray of global point indices in traversal order.
        """
        from collections import defaultdict

        adj = defaultdict(list)
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)

        # Start at an endpoint (degree 1) for an open chain; anywhere for a closed loop.
        endpoints = [n for n, nbrs in adj.items() if len(nbrs) == 1]
        start = endpoints[0] if endpoints else edges[0][0]
        visited = {start}
        order = [start]
        current = start
        while True:
            nxt = next((nb for nb in adj[current] if nb not in visited), None)
            if nxt is None:
                break
            visited.add(nxt)
            order.append(nxt)
            current = nxt
        return np.array(order, dtype=int)

    @staticmethod
    def _extract_volume_boundary(triangles):
        """Extract boundary edges from a set of triangles.

        Boundary edges appear in exactly one triangle (interior edges appear
        in two).

        Args:
            triangles: (N, 3) array of triangle vertex indices.

        Returns:
            List of (a, b) edge tuples forming the boundary.
        """
        from jno.domain.mesh_utils import MeshUtils

        edges = MeshUtils._get_boundary_elements(np.asarray(triangles), "triangle")
        return [tuple(e) for e in edges.tolist()]

    @staticmethod
    def _chain_edges_to_loops(edges):
        """Chain a set of (a, b) edge pairs into one or more ordered loops.

        Unlike ``_chain_edges_to_loop`` which assumes a single loop, this
        handles disconnected boundaries (e.g. an annular region has two
        boundary loops).

        Args:
            edges: List of 2-tuples (global point indices).

        Returns:
            List of np.ndarray, each an ordered loop of global point indices.
        """
        from collections import defaultdict

        adj = defaultdict(set)
        for a, b in edges:
            adj[a].add(b)
            adj[b].add(a)

        visited_global = set()
        loops = []
        for start in adj:
            if start in visited_global:
                continue
            loop = [start]
            visited_global.add(start)
            current = start
            while True:
                nxt = None
                for nb in adj[current]:
                    if nb not in visited_global:
                        nxt = nb
                        break
                if nxt is None:
                    break
                visited_global.add(nxt)
                loop.append(nxt)
                current = nxt
            loops.append(np.array(loop, dtype=int))
        return loops

    @staticmethod
    def _order_boundary_loop(pts):
        """Order 2D boundary points into a proper closed polygon.

        Uses angular sorting from the centroid.  This is exact for convex
        loops (rectangles, circles, etc.) and a good heuristic for mildly
        non-convex ones.

        Args:
            pts: (N, 2) array of boundary points.

        Returns:
            order: (N,) index array such that ``pts[order]`` forms a
                proper polygon.
        """
        n = len(pts)
        if n <= 2:
            return np.arange(n)

        centroid = pts.mean(axis=0)
        angles = np.arctan2(pts[:, 1] - centroid[1], pts[:, 0] - centroid[0])
        return np.argsort(angles)

    def compute_enclosure_view_factor(self, tags, opaque_tags=None):
        """Compute view factors over a combined radiation enclosure.

        All listed tags must have been sampled (with ``normals=True``) before
        calling this method.  The method combines the points from every tag,
        computes normals directly from the loop geometry (more reliable than
        PCA for internal boundaries), auto-orients them to point into the gas
        region, and then builds the visibility and view-factor matrices.

        Args:
            tags: List of tag names that form the enclosure, e.g.
                ``["interior_boundary", "interior_boundary_outer"]``.
            opaque_tags: Optional list of tag names whose boundary edges block
                  rays but whose points do **not** participate in the view-factor
                  matrix.  Use this for solid obstacles inside the enclosure,
                  e.g. ``opaque_tags=["solid0", "solid1"]``.

        Returns:
            Nested list of ``TensorTag`` view-factor matrices.  For *n* tags
            the result is an *n x n* list-of-lists::

                [[F_AA, F_AB],
                 [F_BA, F_BB]]

            where ``F_AB`` has shape ``(N_A, N_B)`` and gives the view factor
            from each point on tag A to points on tag B.

        Example::

            (F00, F01), (F10, F11) = domain.compute_enclosure_view_factor(
                ["interior_boundary", "interior_boundary_outer"],
                opaque_tags=["solid0", "solid1"],
            )
            bc_rad0 = ... - eps * sigma * (u_b0**4 - jnn.sum(F00 * u_b0**4) - jnn.sum(F01 * u_b1**4))
        """
        if opaque_tags is None:
            opaque_tags = []

        # ----- 1. Gather ordered points per tag -------------------------------
        tag_pts = []  # list of (N_i, D)
        tag_sizes = []
        for tag in tags:
            if tag not in self.context:
                raise ValueError(f"Tag '{tag}' not yet sampled.  Call domain.variable('{tag}') first.")

            # Use _mesh_pool directly if available (already in loop order)
            if tag in self._mesh_pool:
                pts = np.array(self._mesh_pool[tag], dtype=np.float64)
                if pts.ndim > 2:
                    pts = pts[0]  # time-dep: (T, N, D) -> (N, D)
            else:
                pts = np.asarray(self.context[tag], dtype=np.float64)
                while pts.ndim > 2:
                    pts = pts[0]
                # Fallback: angular sort
                order = self._order_boundary_loop(pts)
                pts = pts[order]

            tag_pts.append(pts)
            tag_sizes.append(pts.shape[0])

        all_pts = np.concatenate(tag_pts, axis=0)  # (N_total, D)
        N_total = all_pts.shape[0]

        # ----- 2. Build edge list for ray-tracing (per-tag closed loops) ------
        edges = []
        offset = 0
        for n in tag_sizes:
            for i in range(n):
                edges.append([offset + i, offset + (i + 1) % n])
            offset += n

        # ----- 2b. Gather opaque obstacle edges (block rays, no VF) -----------
        # Opaque tags add blocking edges.  Two kinds are supported:
        #   - Boundary-loop tags (line cells): use directly as a closed loop.
        #   - Volume tags (triangle cells): extract boundary edges of the
        #     triangulated region automatically.
        opaque_loop_pts = []
        for otag in opaque_tags:
            if otag in self._boundary_loop_tags:
                # --- Boundary loop tag: already ordered ---
                if otag in self._mesh_pool:
                    opts = np.array(self._mesh_pool[otag], dtype=np.float64)
                    if opts.ndim > 2:
                        opts = opts[0]
                else:
                    self.log.warning(f"Opaque tag '{otag}' not in mesh pool, skipping.")
                    continue
                opaque_loop_pts.append(opts)
            elif otag in self._tag_triangles:
                # --- Volume tag: extract boundary edges from triangles ---
                tris = self._tag_triangles[otag]
                bnd_edges = self._extract_volume_boundary(tris)
                if len(bnd_edges) == 0:
                    self.log.warning(f"Opaque tag '{otag}': no boundary edges found. Skipping.")
                    continue
                # Chain edges into one or more loops
                loops = self._chain_edges_to_loops(bnd_edges)
                pts = np.asarray(self.points, dtype=np.float64)
                for loop_indices in loops:
                    opaque_loop_pts.append(pts[loop_indices])
            else:
                self.log.warning(
                    f"Opaque tag '{otag}' has no line or triangle cells. "
                    f"Available boundary loops: {sorted(self._boundary_loop_tags)}, "
                    f"volume tags: {sorted(self._tag_triangles.keys())}. Skipping."
                )
                continue

        # Append opaque points and their closed-loop edges.
        #
        # Subtlety: when a volume tag (e.g. solid0) is opaque, its mesh
        # boundary edges lie on the *same geometric curve* as one of the
        # participating tag loops, but they use different point positions
        # (original mesh vertices vs. resampled boundary points).  If we
        # add them blindly, the duplicate overlapping edges block all
        # rays.  Fix: detect and skip any opaque loop whose geometry
        # coincides with a participating loop (Hausdorff distance < tol).
        if opaque_loop_pts:
            from scipy.spatial import cKDTree

            # Build per-tag kd-trees for coincidence testing
            tag_trees = []
            for pts in tag_pts:
                tag_trees.append(cKDTree(pts))

            # Tolerance: use mesh spacing as proxy (average edge length
            # of the first participating loop)
            ref = tag_pts[0]
            edge_lens = np.linalg.norm(np.diff(ref, axis=0, append=ref[:1]), axis=1)
            tol = edge_lens.mean() * 0.5

            extra_pts = []
            next_idx = N_total
            kept_loops = 0
            skipped_loops = 0

            for loop_coords in opaque_loop_pts:
                # Check if this loop coincides with ANY participating loop
                coincides = False
                for tree_i in tag_trees:
                    dists, _ = tree_i.query(loop_coords)
                    if dists.max() < tol:
                        coincides = True
                        break

                if coincides:
                    skipped_loops += 1
                    continue  # skip – same boundary, different discretisation

                kept_loops += 1
                n_op = len(loop_coords)
                # All points are truly new (not on any participating loop)
                start_idx = next_idx
                for k in range(n_op):
                    extra_pts.append(loop_coords[k])
                next_idx += n_op
                for k in range(n_op):
                    edges.append([start_idx + k, start_idx + (k + 1) % n_op])

            if extra_pts:
                raytrace_pts = np.concatenate([all_pts, np.array(extra_pts, dtype=np.float64)], axis=0)
            else:
                raytrace_pts = all_pts

            if skipped_loops:
                self.log.info(f"Opaque: kept {kept_loops} loop(s), skipped {skipped_loops} coincident loop(s)")
        else:
            raytrace_pts = all_pts

        edges = np.array(edges, dtype=np.int32)

        # ----- 3. Compute normals from loop geometry --------------------------
        # Much more reliable than PCA for internal boundaries.
        # For each point, average the normals of its two adjacent edges.
        tag_nrm = []
        for loop_pts in tag_pts:
            n = len(loop_pts)
            normals = np.zeros_like(loop_pts)
            for i in range(n):
                # Forward and backward edge tangents
                t_fwd = loop_pts[(i + 1) % n] - loop_pts[i]
                t_bwd = loop_pts[i] - loop_pts[(i - 1) % n]
                # 2D: outward normal for CCW polygon = rotate tangent 90° CW
                n_fwd = np.array([t_fwd[1], -t_fwd[0]])
                n_bwd = np.array([t_bwd[1], -t_bwd[0]])
                avg = n_fwd + n_bwd
                norm = np.linalg.norm(avg)
                if norm > 1e-12:
                    normals[i] = avg / norm
                else:
                    normals[i] = n_fwd / (np.linalg.norm(n_fwd) + 1e-30)
            tag_nrm.append(normals)

        # ----- 4. Orient normals to point INTO the gas region -----------------
        # Use only the PARTICIPATING edges for the ray-cast test.
        # Opaque edges must NOT be included here -- they would change the
        # parity and flip normals for boundaries whose gas side is between
        # the participating loop and the opaque loop.
        participating_edges = []
        offset = 0
        for n in tag_sizes:
            for i in range(n):
                participating_edges.append([offset + i, offset + (i + 1) % n])
            offset += n
        participating_edges = np.array(participating_edges, dtype=np.int32)

        E0_p = all_pts[participating_edges[:, 0]]
        E1_p = all_pts[participating_edges[:, 1]]

        def _ray_cast_inside(test_pts):
            """Even-odd ray cast over PARTICIPATING enclosure edges only."""
            x = test_pts[:, 0:1]
            y = test_pts[:, 1:2]
            y0 = E0_p[np.newaxis, :, 1]
            y1 = E1_p[np.newaxis, :, 1]
            x0 = E0_p[np.newaxis, :, 0]
            x1 = E1_p[np.newaxis, :, 0]
            straddles = (y0 > y) != (y1 > y)
            dy = y1 - y0
            dy_safe = np.where(np.abs(dy) < 1e-14, 1.0, dy)
            x_int = x0 + (x1 - x0) * (y - y0) / dy_safe
            crossings = straddles & (x < x_int)
            n_cross = np.sum(crossings.astype(np.int32), axis=1)
            return (n_cross % 2) == 1

        for loop_idx, (pts, nrm) in enumerate(zip(tag_pts, tag_nrm)):
            # Sample several non-corner points and vote
            n = len(pts)
            n_test = min(8, n)
            test_indices = np.linspace(0, n - 1, n_test + 2, dtype=int)[1:-1]
            gas_votes = 0
            for ti in test_indices:
                test_pt = pts[ti] + 1e-4 * nrm[ti]
                inside = _ray_cast_inside(test_pt[None, :])
                gas_votes += 1 if inside[0] else -1
            if gas_votes < 0:
                tag_nrm[loop_idx] = -nrm

        all_nrm = np.concatenate(tag_nrm, axis=0)

        # ----- 5. Visibility matrix over combined set -------------------------
        # Run ray-tracing over ALL points (participating + opaque) so opaque
        # edges block rays, then slice out only the participating rows/cols.
        VM_full = np.asarray(self.get_visibility_matrix_raytrace(raytrace_pts, edges, n_ray_samples=3))
        VM = np.array(VM_full[:N_total, :N_total], copy=True)  # writable copy

        # ----- 5b. Block self-visibility through enclosed solid ---------------
        # For a convex boundary loop enclosing a solid region, rays between
        # two points on the same loop pass through the solid interior without
        # crossing any boundary edge (the adjacency mask skips edges touching
        # source/target).  Fix: for each boundary loop whose interior is solid
        # (normals point OUTWARD, away from centroid), test every same-loop
        # visible pair's midpoint; if it falls inside the polygon, block it.
        offset = 0
        for loop_idx, (lpts, nrm, n) in enumerate(zip(tag_pts, tag_nrm, tag_sizes)):
            centroid = lpts.mean(axis=0)
            # Use a mid-side sample point (not a corner) to test normal dir
            sample_idx = n // 4
            to_centroid = centroid - lpts[sample_idx]
            dot_val = np.dot(to_centroid, nrm[sample_idx])
            if dot_val >= 0:
                # Normals point toward centroid → interior is gas, not solid
                offset += n
                continue

            # Interior is solid — block same-loop pairs whose midpoint is inside
            # Compute all pairwise midpoints (n, n, 2)
            mid_x = (lpts[:, 0:1] + lpts[:, 0:1].T) / 2  # (n, n)
            mid_y = (lpts[:, 1:2] + lpts[:, 1:2].T) / 2

            # Even-odd ray-cast point-in-polygon for all midpoints at once
            loop_e0 = lpts  # (n, 2)
            loop_e1 = np.roll(lpts, -1, axis=0)  # (n, 2)
            inside = np.zeros((n, n), dtype=bool)
            for e in range(n):
                ey0, ey1 = loop_e0[e, 1], loop_e1[e, 1]
                ex0, ex1 = loop_e0[e, 0], loop_e1[e, 0]
                straddle = (ey0 > mid_y) != (ey1 > mid_y)
                dy = ey1 - ey0
                if abs(dy) < 1e-14:
                    continue
                x_int = ex0 + (ex1 - ex0) * (mid_y - ey0) / dy
                inside ^= straddle & (mid_x < x_int)

            # Zero out VM entries for through-solid pairs
            blk = VM[offset : offset + n, offset : offset + n]
            n_blocked = int((inside & (blk > 0)).sum())
            blk[inside] = 0
            if n_blocked:
                self.log.info(
                    f"Blocked {n_blocked} self-visible pairs through solid interior for loop {loop_idx} ({tags[loop_idx]})"
                )
            offset += n

        # ----- 6. Element sizes (constant ds assumed for internal boundaries) -
        ds = self.ds * np.ones(N_total)

        # ----- 7. View-factor matrix ------------------------------------------
        # Normals now point INTO the gas (the participating medium).  The VF
        # formula expects exactly this convention:
        #   cos_i = dot(Nrm_i, r_hat_{i->j})  >0 when j is in the outward
        #           hemisphere of surface i
        #   cos_j = -dot(Nrm_j, r_hat_{i->j}) >0 when i is in the outward
        #           hemisphere of surface j
        # No negation is needed because the normals already point correctly.
        if self.dimension == 1:
            VF = np.asarray(self.get_view_factor_1d(all_pts, VM, all_nrm, ds))
        elif self.dimension == 2:
            VF = np.asarray(self.get_view_factor_2d(all_pts, VM, all_nrm, ds))
        else:
            VF = np.asarray(self.get_view_factor_3d(all_pts, VM, all_nrm, ds))

        # ----- 8. Store combined VM for plotting ------------------------------
        enclosure_name = "+".join(tags)
        self.context[f"v_{enclosure_name}"] = VM[None, None, ...]
        self._param_tags.add(f"v_{enclosure_name}")

        # ----- 9. Extract per-tag cross-blocks --------------------------------
        result = []
        row_offset = 0
        for i, tag_i in enumerate(tags):
            row = []
            col_offset = 0
            for j, tag_j in enumerate(tags):
                block = VF[
                    row_offset : row_offset + tag_sizes[i],
                    col_offset : col_offset + tag_sizes[j],
                ]
                key = f"f_{tag_i}__{tag_j}"
                self.context[key] = block[None, None, ...]
                self._param_tags.add(key)
                row.append(TensorTag(tag=key, domain=self))
                col_offset += tag_sizes[j]
            result.append(tuple(row))
            row_offset += tag_sizes[i]

        opaque_info = f", opaque=[{', '.join(opaque_tags)}]" if opaque_tags else ""
        self.log.info(f"Computed enclosure view factor for [{', '.join(tags)}]{opaque_info} ({N_total} total boundary pts)")

        return tuple(result)

    def _sample_one_source(
        self,
        tag: str,
        n_samples: int,
        sampler,
        batch_count: int,
        same_domain: bool,
        mesh_pool: Dict[str, Any],
        normals_by_tag: Dict[str, np.ndarray],
        normals: bool,
    ):
        """Sample *n_samples* points from a single mesh source.

        Returns ``(samples, normals_or_None)`` where shapes are
        ``(batch_count, 1, n_samples, D)`` for steady-state.
        """
        is_time_dep = self._is_time_dependent

        if tag not in mesh_pool:
            return None, None

        available_points = mesh_pool[tag]
        normals_available = tag in normals_by_tag
        if normals_available and normals:
            available_normals = normals_by_tag[tag]

        n_available = available_points.shape[1] if is_time_dep else available_points.shape[0]

        effective_n = n_samples
        if effective_n is None:
            effective_n = n_available
        if effective_n > n_available:
            self.log.warning(
                f"Requested {effective_n} samples for '{tag}' but only "
                f"{n_available} available in sub-domain. Using all points."
            )
            effective_n = n_available

        all_samples = []
        all_normals = []

        if not same_domain:
            for _ in range(batch_count):
                if sampler is not None:
                    if callable(sampler):
                        idx = sampler(available_points, effective_n)
                    elif isinstance(sampler, np.ndarray):
                        idx = sampler
                else:
                    if n_available != effective_n:
                        idx = np.random.choice(n_available, size=effective_n, replace=False)
                    else:
                        idx = np.arange(n_available)

                is_time_expanded = getattr(available_points, "ndim", 0) == 3

                if is_time_expanded:
                    all_samples.append(available_points[:, idx, :])
                else:
                    all_samples.append(available_points[idx])

                if normals_available and normals:
                    all_normals.append(available_normals[idx])

            stacked = np.stack(all_samples, axis=0)
            if not is_time_expanded:
                stacked = stacked[:, np.newaxis, :, :]
            nrm_stacked = None
            if normals_available and normals:
                nrm_stacked = np.stack(all_normals, axis=0)
                if not is_time_expanded:
                    nrm_stacked = nrm_stacked[:, np.newaxis, :, :]
            return stacked, nrm_stacked
        else:
            if sampler is not None:
                idx = sampler(available_points, effective_n)
            else:
                if n_available != effective_n:
                    idx = np.random.choice(n_available, size=effective_n, replace=False)
                else:
                    idx = np.arange(n_available)

            is_time_expanded = getattr(available_points, "ndim", 0) == 3

            if is_time_expanded:
                sampled_pts = available_points[:, idx, :]
            else:
                sampled_pts = available_points[idx][np.newaxis, :, :]

            result = np.broadcast_to(
                sampled_pts[np.newaxis, ...],
                (batch_count, *sampled_pts.shape),
            ).copy()

            nrm_result = None
            if normals_available and normals:
                sampled_nrm = available_normals[idx]
                if not is_time_expanded:
                    sampled_nrm = sampled_nrm[np.newaxis, :, :]
                nrm_result = np.broadcast_to(
                    sampled_nrm[np.newaxis, ...],
                    (batch_count, *sampled_nrm.shape),
                ).copy()

            return result, nrm_result

    def sample(
        self,
        sample_spec: Dict[str, Tuple[int, Optional[Callable]]],
        normals: bool = False,
        return_indices: bool = False,
        time_value: float | None = None,
    ):
        """
        Sample points from the domain.

        Args:
            sample_spec: Mapping of tag names to ``(n_samples, optional_sampler)``, e.g.
                ``{"interior": (2000, None), "boundary": (500, None)}``. For time-dependent problems use
                ``"initial"`` to sample points at ``t = t0``: ``{"interior": (2000, None), "initial": (500, None)}``.
            normals: Also compute the boundary normals of the sampled points.
            return_indices: Also return the indices of the sampled mesh points.
            time_value: The time at which a fixed-time slice (``"initial"``) is taken; default the start time.

        If domain was batched (e.g., 10 * domain), samples n_samples for each
        batch independently and concatenates results.

        Shapes stored in ``self.context``:

        * **Always**: ``(B, T, N, D_spatial)`` for spatial tags.
          For steady-state problems T=1.
        * **Time-dependent only**: ``(T, 1)`` for ``"__time__"``
          (shared across batches).
        """

        batch_count = self._effective_batch_count()
        is_time_dep = self._is_time_dependent

        def _apply_time_value_to_sampled(tag_out, arr):
            """If time_value is given, reduce (B,T,N,D) to (B,1,N,D)."""
            if time_value is None or not is_time_dep:
                return arr

            t_points = np.asarray(getattr(self, "_time_points", [self.time[0]]), dtype=float)
            tidx = int(np.argmin(np.abs(t_points - float(time_value))))

            arr = np.asarray(arr)
            arr = arr[:, tidx : tidx + 1, :, :]

            # Create a tag-specific time context, e.g. "__time_initial__".
            self.context[f"__time_{tag_out}__"] = np.asarray(
                [[t_points[tidx]]],
                dtype=np.asarray(self.context.get("__time__", np.asarray([[time_value]]))).dtype,
            )

            return arr

        for tag, (n_samples, sampler) in sample_spec.items():
            # Handle special "initial" tag for time-dependent problems
            source_tag = tag
            if tag == "initial" and self._is_time_dependent and self.time is not None:
                if "initial" not in self._mesh_pool and "interior" in self._mesh_pool:
                    source_tag = "interior"

            if self._is_geometry_tag(source_tag):
                # Mesh-free: draw from the shape itself. No node pool, so no cap on `n_samples`
                # and no two draws alike.
                ii, og_tag = 0, tag
                while tag in self.context and tag not in self._param_tags:
                    tag = og_tag + f"_{ii}"
                    ii += 1
                self._sample_geometry_tag(tag, source_tag, n_samples, normals, batch_count, _apply_time_value_to_sampled)
                idx = None
                if self._verbose:
                    self.log.info(f"Sampled {n_samples} points for '{tag}' from the geometry (no mesh)")
                continue

            if source_tag not in self._mesh_pool:
                available = list(self._mesh_pool.keys())
                self.log.error(f"Tag '{tag}' not found. Available: {available}")

            sampling_groups = self._sampling_groups_for_tag(source_tag, for_normals=bool(normals))
            normals_available = normals and any(group_normals is not None for _, _, group_normals in sampling_groups)

            available_points = sampling_groups[0][1]
            n_available_by_group = []
            for _, group_points, _ in sampling_groups:
                if is_time_dep:
                    n_available_by_group.append(group_points.shape[1])
                else:
                    n_available_by_group.append(group_points.shape[0])
            n_available = min(n_available_by_group)

            ii = 0
            og_tag = tag
            while tag in self.context and tag not in self._param_tags:
                tag = og_tag + f"_{ii}"
                ii += 1

            if n_samples is None:
                n_samples = n_available

            if n_samples > n_available:
                self.log.warning(
                    f"Requested {n_samples} samples for '{tag}' but only {n_available} available across all batches. Using all shared points."
                )
                n_samples = n_available

            all_samples = []
            all_normals = []

            if not self.same_domain:
                for group_count, group_points, group_normals in sampling_groups:
                    group_n_available = group_points.shape[1] if is_time_dep else group_points.shape[0]
                    group_n_samples = min(n_samples, group_n_available)
                    for _ in range(group_count):
                        if sampler is not None:
                            if callable(sampler):
                                idx = sampler(group_points, group_n_samples)
                            elif isinstance(sampler, np.ndarray):
                                idx = sampler
                        else:
                            if group_n_available != group_n_samples:
                                idx = np.random.choice(
                                    group_n_available,
                                    size=group_n_samples,
                                    replace=False,
                                )
                            else:
                                idx = np.arange(group_n_available)

                        if is_time_dep:
                            # Index spatial axis: (T, N, D) → (T, n_samples, D)
                            all_samples.append(group_points[:, idx, :])
                        else:
                            # (N, D) → (n_samples, D)
                            all_samples.append(group_points[idx])

                        if normals_available and group_normals is not None:
                            all_normals.append(group_normals[idx])

                # Stack → (B, T, N, D) for time-dep, (B, N, D) for steady
                stacked = np.stack(all_samples, axis=0)
                if not is_time_dep:
                    # (B, N, D) → (B, 1, N, D)  — T=1 for steady-state
                    stacked = stacked[:, np.newaxis, :, :]
                self.context[tag] = _apply_time_value_to_sampled(tag, stacked)

                if normals_available and all_normals:
                    nrm_stacked = np.stack(all_normals, axis=0)  # (B, N, D)
                    if is_time_dep:
                        # Normals are geometric (time-independent), but the coords are tiled to (B, T, N, D);
                        # tile the normals across T too so the eval's time-scan slices them per step. Without
                        # this they stay (B, N, D) and the scan collapses them to a single point (a silently
                        # wrong, constant boundary flux).
                        t_steps = int(np.asarray(stacked).shape[1])
                        nrm_stacked = np.broadcast_to(
                            nrm_stacked[:, np.newaxis], (nrm_stacked.shape[0], t_steps, *nrm_stacked.shape[1:])
                        ).copy()
                    else:
                        nrm_stacked = nrm_stacked[:, np.newaxis, :, :]  # (B, 1, N, D) — T=1 for steady
                    self.context[f"n_{tag}"] = nrm_stacked

            else:
                # Sample once -> broadcast to all batches
                _, available_points, available_normals = sampling_groups[0]
                if sampler is not None:
                    idx = sampler(available_points, n_samples)
                else:
                    if n_available != n_samples:
                        idx = np.random.choice(n_available, size=n_samples, replace=False)
                    else:
                        idx = np.arange(n_available)

                if is_time_dep:
                    # (T, N, D) → (T, n_samples, D) → broadcast to (B, T, n_samples, D)
                    sampled_pts = available_points[:, idx, :]
                else:
                    # (N, D) → (1, n_samples, D)  — T=1 for steady-state
                    sampled_pts = available_points[idx][np.newaxis, :, :]

                self.context[tag] = np.broadcast_to(
                    sampled_pts[np.newaxis, ...],
                    (batch_count, *sampled_pts.shape),
                )
                self.context[tag] = _apply_time_value_to_sampled(tag, self.context[tag])

                if normals_available and available_normals is not None:
                    sampled_nrm = available_normals[idx]  # (n_samples, D)
                    if is_time_dep:
                        # tile the (time-independent) normals across T so the eval's time-scan slices them
                        # per step (matching the coords); otherwise the scan collapses them to one point.
                        t_steps = int(sampled_pts.shape[0])  # sampled_pts is (T, n_samples, D) here
                        sampled_nrm = np.broadcast_to(sampled_nrm[np.newaxis], (t_steps, *sampled_nrm.shape))
                    else:
                        sampled_nrm = sampled_nrm[np.newaxis, :, :]  # (1, n_samples, D) — T=1 for steady
                    self.context[f"n_{tag}"] = np.broadcast_to(
                        sampled_nrm[np.newaxis, ...],
                        (batch_count, *sampled_nrm.shape),
                    )

            if self._verbose:
                if is_time_dep:
                    tag_arr = np.asarray(self.context[tag])
                    # Time-dependent tag arrays are typically (B, T_tag, N, D).
                    # Use tag-specific T so regions like 'initial' (T=1) log correctly.
                    n_time = int(tag_arr.shape[1]) if tag_arr.ndim >= 3 else 1
                    per_batch_total = n_samples * n_time
                    if batch_count > 1:
                        grand_total = per_batch_total * batch_count
                        self.log.info(
                            f"Sampled {n_samples} spatial points x {n_time} timesteps x {batch_count} batches "
                            f"= {grand_total} spatiotemporal points for '{tag}' with shape {self.context[tag].shape}"
                        )
                    else:
                        self.log.info(
                            f"Sampled {n_samples} spatial points x {n_time} timesteps "
                            f"= {per_batch_total} spatiotemporal points for '{tag}'"
                        )
                    continue
                if batch_count > 1:
                    self.log.info(
                        f"Sampled {n_samples} x {batch_count} = {batch_count * n_samples} points for '{tag}' with shape {self.context[tag].shape}"
                    )
                else:
                    self.log.info(f"Sampled {n_samples} points for '{tag}'")

        if return_indices:
            return self.context[tag], idx, tag
        else:
            return self.context[tag], None, tag

    def plot(
        self,
        save_path: str = "./runs/domain.png",
        figsize: Tuple[int, int] = (10, 8),
        show_normals: bool = True,
        arrow_scale: float = 0.05,
        interactive: bool = False,
    ):
        """Plot the sampled points and normals.

        Args:
            save_path: Output path. For 3D, ``.html`` enables interactive view.
            figsize: Figure size (width, height)
            show_normals: Whether to display normal vectors as arrows
            arrow_scale: Scale factor for normal vector arrows. In 3D this is
                interpreted relative to the tag bounding-box diagonal.
            interactive: If True and in 3D, export interactive Plotly HTML
                (zoom/rotate/pan) with sampled points and normal vectors.
        """
        import os

        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

        if not self.context:
            self.log.warning("No sampled points to plot")
            return

        # Get spatial dimension (exclude time)
        spatial_dim = len(self.spatial)

        def _extract_points(arr):
            """Normalize sampled point arrays to shape (N, D)."""
            a = np.asarray(arr)
            # Typical shapes: (B,T,N,D), (B,N,D), (N,D)
            if a.ndim == 4:
                return a[0, 0]
            if a.ndim == 3:
                return a[0]
            if a.ndim == 2:
                return a
            return None

        def _extract_normals(arr):
            """Normalize sampled normal arrays to shape (N, D)."""
            a = np.asarray(arr)
            # Typical shapes: (B,T,N,D), (B,N,D), (N,D)
            if a.ndim == 4:
                return a[0, 0]
            if a.ndim == 3:
                return a[0]
            if a.ndim == 2:
                return a
            return None

        # Interactive 3D path for easier exploration (zoom/rotate/pan).
        if spatial_dim == 3 and (interactive or save_path.lower().endswith(".html")):
            try:
                import plotly.graph_objects as go
            except Exception as e:
                raise ImportError("plotly is required for interactive 3D plotting") from e

            traces = []
            colors = [
                "#1f77b4",
                "#ff7f0e",
                "#2ca02c",
                "#d62728",
                "#9467bd",
                "#8c564b",
                "#e377c2",
                "#7f7f7f",
                "#bcbd22",
                "#17becf",
            ]

            for i, (tag, points) in enumerate(self.context.items()):
                if tag.startswith("n_") or tag in self._param_tags or tag == "__time__":
                    continue

                pts = _extract_points(points)
                if pts is None or pts.ndim != 2 or pts.shape[-1] < 3:
                    continue

                color = colors[i % len(colors)]
                n_points = pts.shape[0]

                traces.append(
                    go.Scatter3d(
                        x=pts[:, 0],
                        y=pts[:, 1],
                        z=pts[:, 2],
                        mode="markers",
                        marker=dict(size=2.5, color=color, opacity=0.75),
                        name=f"{tag} ({n_points})",
                    )
                )

                if show_normals and f"n_{tag}" in self.context:
                    normals = _extract_normals(self.context[f"n_{tag}"])
                    if normals is None or normals.ndim != 2 or normals.shape[-1] < 3:
                        continue

                    m = min(len(pts), len(normals))
                    if m == 0:
                        continue

                    pts_m = pts[:m]
                    nrm_m = normals[:m]

                    # Downsample only for very dense clouds to keep HTML responsive.
                    max_arrows = 8000
                    step = max(1, m // max_arrows)
                    pts_s = pts_m[::step]
                    nrm_s = nrm_m[::step]

                    diag = float(np.linalg.norm(np.ptp(pts_m, axis=0)))
                    scale3d = (arrow_scale * diag) if diag > 0 else arrow_scale

                    x0, y0, z0 = pts_s[:, 0], pts_s[:, 1], pts_s[:, 2]
                    x1 = x0 + scale3d * nrm_s[:, 0]
                    y1 = y0 + scale3d * nrm_s[:, 1]
                    z1 = z0 + scale3d * nrm_s[:, 2]

                    # Draw normals as lightweight line segments.
                    xs = np.empty(3 * len(x0))
                    ys = np.empty(3 * len(y0))
                    zs = np.empty(3 * len(z0))
                    xs[0::3], xs[1::3], xs[2::3] = x0, x1, np.nan
                    ys[0::3], ys[1::3], ys[2::3] = y0, y1, np.nan
                    zs[0::3], zs[1::3], zs[2::3] = z0, z1, np.nan

                    traces.append(
                        go.Scatter3d(
                            x=xs,
                            y=ys,
                            z=zs,
                            mode="lines",
                            line=dict(color=color, width=2),
                            opacity=0.7,
                            name=f"{tag} normals",
                        )
                    )

            fig = go.Figure(data=traces)
            fig.update_layout(
                title="Sampled Points (Interactive 3D)",
                template="plotly_white",
                scene=dict(
                    xaxis_title=self.spatial[0],
                    yaxis_title=self.spatial[1],
                    zaxis_title=self.spatial[2],
                    aspectmode="data",
                ),
                legend=dict(itemsizing="constant"),
            )

            if not save_path.lower().endswith(".html"):
                root, _ = os.path.splitext(save_path)
                save_path = f"{root}.html"
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            fig.write_html(save_path, include_plotlyjs="cdn")
            self.log.info(f"Saved interactive domain plot to {save_path}")
            return

        # Create figure
        if spatial_dim == 3:
            fig = plt.figure(figsize=figsize)
            ax = fig.add_subplot(111, projection="3d")
        else:
            fig, ax = plt.subplots(figsize=figsize)

        colors = plt.cm.tab10.colors  # type: ignore[attr-defined]

        # Plot points by tag
        for i, (tag, points) in enumerate(self.context.items()):
            # Skip normal tags, parameter tags, and time tags
            if tag.startswith("n_") or tag in self._param_tags or tag == "__time__":
                continue

            color = colors[i % len(colors)]

            pts = _extract_points(points)
            if pts is None or pts.ndim != 2:
                continue
            n_points = pts.shape[0]

            if spatial_dim == 1:
                # 1D: plot as points on a line
                ax.scatter(
                    pts[:, 0],
                    np.zeros(n_points),
                    c=[color],
                    s=10,
                    alpha=0.7,
                    label=f"{tag} ({n_points})",
                )

                # Plot normals if available
                if show_normals and f"n_{tag}" in self.context:
                    normals = _extract_normals(self.context[f"n_{tag}"])
                    if normals is None or normals.ndim != 2 or normals.shape[-1] < 1:
                        continue
                    for j in range(n_points):
                        ax.arrow(
                            pts[j, 0],
                            0,
                            normals[j, 0] * arrow_scale,
                            0,
                            head_width=0.02,
                            head_length=0.01,
                            fc=color,
                            ec=color,
                            alpha=0.8,
                            linewidth=1.5,
                        )

            elif spatial_dim == 2:
                # 2D: scatter plot
                ax.scatter(
                    pts[:, 0],
                    pts[:, 1],
                    c=[color],
                    s=10,
                    alpha=0.7,
                    label=f"{tag} ({n_points})",
                )

                # Plot normals if available
                if show_normals and f"n_{tag}" in self.context:
                    normals = _extract_normals(self.context[f"n_{tag}"])
                    if normals is None or normals.ndim != 2 or normals.shape[-1] < 2:
                        continue
                    ax.quiver(
                        pts[:, 0],
                        pts[:, 1],
                        normals[:, 0],
                        normals[:, 1],
                        color=color,
                        alpha=0.6,
                        scale=1 / arrow_scale,
                        width=0.003,
                        label=f"{tag} normals",
                    )

            elif spatial_dim == 3:
                # 3D: scatter plot
                ax.scatter(
                    pts[:, 0],
                    pts[:, 1],
                    pts[:, 2],
                    c=[color],
                    s=10,
                    alpha=0.7,
                    label=f"{tag} ({n_points})",
                )

                # Plot normals if available
                if show_normals and f"n_{tag}" in self.context:
                    normals = _extract_normals(self.context[f"n_{tag}"])
                    if normals is None or normals.ndim != 2 or normals.shape[-1] < 3:
                        continue
                    m = min(len(pts), len(normals))
                    diag = float(np.linalg.norm(np.ptp(pts[:m], axis=0)))
                    scale3d = (arrow_scale * diag) if diag > 0 else arrow_scale
                    ax.quiver(
                        pts[:m, 0],
                        pts[:m, 1],
                        pts[:m, 2],
                        normals[:m, 0],
                        normals[:m, 1],
                        normals[:m, 2],
                        color=color,
                        alpha=0.6,
                        length=scale3d,
                        normalize=True,
                        label=f"{tag} normals",
                    )

        # Set labels
        if spatial_dim == 1:
            ax.set_xlabel(self.spatial[0])
            if self._is_time_dependent:
                ax.set_ylabel("time")
            else:
                ax.set_ylabel("(placeholder)")
                ax.set_ylim(-0.1, 0.1)
        elif spatial_dim == 2:
            ax.set_xlabel(self.spatial[0])
            ax.set_ylabel(self.spatial[1])
            ax.set_aspect("equal")
        elif spatial_dim == 3:
            ax.set_xlabel(self.spatial[0])
            ax.set_ylabel(self.spatial[1])
            ax.set_zlabel(self.spatial[2])

        # Time info
        time_info = ""
        if self._is_time_dependent and spatial_dim > 1:
            if "t" in self.context:
                t_vals = self.context["t"]
                if t_vals.ndim == 3:
                    t_vals = t_vals[0, :, 0]
                elif t_vals.ndim == 2:
                    t_vals = t_vals[0, :]
                time_info = f" (t ∈ [{t_vals.min():.3f}, {t_vals.max():.3f}])"

        ax.set_title(f"Sampled Points: {time_info}")
        ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", fontsize=8)

        import matplotlib.pyplot as plt  # already imported above, but safe

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.log.info(f"Saved domain plot to {save_path}")

        # --- Visibility fan plots for tags with view factors ---
        vf_tags = [k[2:] for k in self.context if k.startswith("v_")]
        if vf_tags and spatial_dim == 2:
            self._plot_visibility_fans(save_path, vf_tags, figsize=figsize)

    def _plot_visibility_fans(self, base_save_path: str, tags, figsize=(10, 8), n_show: int = 25):
        """Plot visibility fans for boundary tags that have view factors.

        Combines all boundary tags into a single 5x5 grid. For each source
        point, draws lines to every visible boundary point across all tags.

        Args:
            base_save_path: Base path for saving (``_visibility`` is appended)
            tags: List of tag names that have visibility matrices
            figsize: Ignored (fixed 5x5 layout)
            n_show: Total number of source points across all tags (default 25)
        """
        import os

        import matplotlib.pyplot as plt

        # Collect all boundary data across tags
        tag_data = []  # list of (tag_label, pts, VM)
        for tag in tags:
            vm_key = f"v_{tag}"
            if vm_key not in self.context:
                continue

            VM = np.asarray(self.context[vm_key])
            while VM.ndim > 2:
                VM = VM[0]

            # Combined enclosure tag (e.g. "interior_boundary+interior_boundary_outer")
            if "+" in tag:
                sub_tags = tag.split("+")
                sub_pts = []
                for st in sub_tags:
                    if st not in self.context:
                        continue
                    p = np.asarray(self.context[st])
                    if p.ndim == 4:
                        p = p[0, 0]
                    elif p.ndim == 3:
                        p = p[0]
                    sub_pts.append(p)
                if not sub_pts:
                    continue
                pts = np.concatenate(sub_pts, axis=0)
            else:
                if tag not in self.context:
                    continue
                pts = np.asarray(self.context[tag])
                if pts.ndim == 4:
                    pts = pts[0, 0]
                elif pts.ndim == 3:
                    pts = pts[0]

            if pts.shape[0] > 0:
                tag_data.append((tag, pts, VM))

        if not tag_data:
            return

        # Collect all boundary points for background rendering
        all_pts = np.concatenate([pts for _, pts, _ in tag_data], axis=0)

        # Distribute n_show slots across tags proportionally to point count
        total_bnd = sum(pts.shape[0] for _, pts, _ in tag_data)
        source_specs = []  # list of (tag, pts, VM, local_idx)
        remaining = n_show
        for i, (tag, pts, VM) in enumerate(tag_data):
            if i == len(tag_data) - 1:
                n_tag = remaining
            else:
                n_tag = max(1, int(round(n_show * pts.shape[0] / total_bnd)))
                remaining -= n_tag
            n_tag = min(n_tag, pts.shape[0])
            indices = np.linspace(0, pts.shape[0] - 1, n_tag, dtype=int)
            for idx in indices:
                source_specs.append((tag, pts, VM, idx))

        n_total = len(source_specs)
        ncols, nrows = 5, 5
        n_total = min(n_total, nrows * ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 5 * nrows))

        tag_names = ", ".join(t for t, _, _ in tag_data)
        fig.suptitle(
            f"Visibility Fans — {tag_names}  ({total_bnd} boundary pts)",
            fontsize=14,
            y=1.01,
        )

        for i, ax in enumerate(axes.flat):
            if i >= n_total:
                ax.set_visible(False)
                continue

            tag, pts, VM, idx = source_specs[i]
            n_bnd = pts.shape[0]

            visible = np.where(VM[idx] == 1)[0]
            visible = visible[visible != idx]

            # Draw all boundary points from all tags as light background
            ax.scatter(
                all_pts[:, 0],
                all_pts[:, 1],
                c="lightgrey",
                s=6,
                zorder=1,
                edgecolors="none",
            )

            # Lines to visible points
            for j in visible:
                ax.plot(
                    [pts[idx, 0], pts[j, 0]],
                    [pts[idx, 1], pts[j, 1]],
                    color="lime",
                    alpha=0.15,
                    lw=0.5,
                    zorder=2,
                )

            # Visible points
            ax.scatter(
                pts[visible, 0],
                pts[visible, 1],
                c="green",
                s=12,
                zorder=3,
                edgecolors="none",
            )
            # Source point
            ax.scatter(
                pts[idx, 0],
                pts[idx, 1],
                c="red",
                marker="*",
                s=150,
                zorder=5,
                edgecolors="k",
                linewidths=0.5,
            )

            n_vis = len(visible)
            ax.set_title(f"{tag} i={idx}, sees {n_vis}/{n_bnd - 1}", fontsize=9)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6)

        fig.tight_layout()

        base, ext = os.path.splitext(base_save_path)
        fan_path = f"{base}_visibility{ext}"
        fig.savefig(fan_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        self.log.info(f"Saved visibility fan plot to {fan_path}")
