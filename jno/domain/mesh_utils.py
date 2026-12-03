from __future__ import annotations


def _mesh_quality(points, elements, element_type: str) -> str:
    """A one-line quality summary for the connectivity log: size range, worst aspect, inverted count.

    Aspect is the Shewchuk length/inradius ratio, normalised so a REGULAR simplex is 1.0 -- the same
    definition :meth:`domain.cell_aspect` uses, so the log and the adaptivity criterion cannot
    disagree. `inverted` counts cells whose signed measure is <= 0; that is not a quality complaint
    but a correctness one, and it is the thing worth seeing before a solve rather than after.
    """
    import numpy as _np

    try:
        v = _np.asarray(points, dtype=float)[_np.asarray(elements, dtype=_np.int64)]
        if element_type.startswith("triangle") and v.shape[1] >= 3:
            v = v[:, :3, :2]
            e0, e1 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]
            signed = 0.5 * (e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0])
            a = _np.linalg.norm(v[:, 1] - v[:, 0], axis=1)
            b = _np.linalg.norm(v[:, 2] - v[:, 1], axis=1)
            c = _np.linalg.norm(v[:, 0] - v[:, 2], axis=1)
            area = _np.abs(signed)
            inradius = 2.0 * area / _np.maximum(a + b + c, 1e-300)
            aspect = _np.maximum.reduce([a, b, c]) / _np.maximum(inradius, 1e-300) / (2.0 * _np.sqrt(3.0))
            size = _np.sqrt(_np.maximum(area, 0.0))
        elif element_type.startswith("tetra") and v.shape[1] >= 4:
            v = v[:, :4, :3]
            e1, e2, e3 = v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]
            signed = _np.einsum("ij,ij->i", e1, _np.cross(e2, e3)) / 6.0
            pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
            edges = _np.stack([_np.linalg.norm(v[:, i] - v[:, j], axis=1) for i, j in pairs])
            faces = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
            surf = sum(0.5 * _np.linalg.norm(_np.cross(v[:, j] - v[:, i], v[:, k] - v[:, i]), axis=1) for i, j, k in faces)
            vol = _np.abs(signed)
            inradius = 3.0 * vol / _np.maximum(surf, 1e-300)
            aspect = edges.max(axis=0) / _np.maximum(inradius, 1e-300) / (2.0 * _np.sqrt(6.0))
            size = _np.cbrt(_np.maximum(vol, 0.0))
        else:
            return ""
        bad = int((signed <= 0).sum())
        return (
            f" · h {size.min():.3g}–{size.max():.3g} · worst aspect {aspect.max():.2f}{f' · INVERTED {bad}' if bad else ''}"
        )
    except Exception:  # noqa: BLE001 - a log line must never be what fails a mesh build
        return ""


import jax
import jax.numpy as jnp
import numpy as np
from scipy.spatial import KDTree

from ..utils.sets import unique_values


class MeshConnectivity(dict):
    """The mesh-connectivity mapping, with entries that may be computed on **first read**.

    An ordinary ``dict`` in every respect a caller can observe -- ``mc["VM"]``, ``mc.get("VM")`` and
    ``"VM" in mc`` all behave exactly as when the value was precomputed -- except that a registered
    entry costs nothing until something actually asks for it.

    This exists for ``VM``, the boundary-to-boundary visibility matrix. Preprocessing built it for
    every 2-D domain, while exactly one consumer reads it: the radiation view-factor path
    (``domain_class._compute_view_factors``, guarded by ``view_factor=``). It is not cheap and it is
    not linear -- it raytraces each of the ``n_b^2`` boundary pairs against every boundary edge, so
    the cost grows roughly as ``n_b^3``. Measured on a 2-D unit square, as a share of the whole
    domain build::

        boundary pts     80    160    320    432
        VM               10     30    185    519  ms
        share of build    4%    12%    27%    36%

    Doubling the boundary again would put it past 70%. The 3-D branch has the same problem in
    memory rather than time: its all-visible placeholder is a dense ``(n_b, n_b)`` array, which is
    hundreds of MB on a real 3-D mesh and, being a placeholder, is usually never read at all.

    Deferring rather than deleting is deliberate: a domain that *does* radiate still gets the same
    matrix, computed identically, at the moment it is needed.

    Args:
        *args: as for ``dict``.
        **kwargs: as for ``dict``.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._deferred = {}

    def defer(self, key, thunk):
        """Register ``key`` to be produced by ``thunk()`` the first time it is read."""
        self._deferred[key] = thunk

    def __missing__(self, key):  # only called by __getitem__, and only when the key is absent
        thunk = self._deferred.pop(key, None)
        if thunk is None:
            raise KeyError(key)
        self[key] = value = thunk()
        return value

    def __contains__(self, key):
        return super().__contains__(key) or key in self._deferred

    def get(self, key, default=None):  # dict.get does NOT consult __missing__
        """``mc[key]`` if present (computing a deferred entry on first read), else ``default``.

        Args:
            key: the entry name.
            default: returned when the key is absent.
        """
        try:
            return self[key]
        except KeyError:
            return default

    def keys(self):
        """All entry names, including deferred ones not yet computed."""
        return (super().keys() | self._deferred.keys()) if self._deferred else super().keys()


#: Curved (isoparametric) block -> its first-order block and the vertex count per cell.
_CURVED_BLOCKS = {"tetra10": ("tetra", 4), "triangle6": ("triangle", 3), "line3": ("line", 2)}


def base_cell_type(name):
    """The first-order name of a cell block: ``"triangle6" -> "triangle"``, identity otherwise.

    The companion of :func:`p1_cells_dict` for the *other* shape this leak takes — code that compares
    block names rather than indexing them, e.g. ``cell_block.type == "triangle"``. A curved mesh's
    volume block is ``triangle6``, so those comparisons silently answer False and every tag derived
    from them is mis-classified (measured: a plain Dirichlet term stopped classifying onto its own
    boundary region).
    """
    entry = _CURVED_BLOCKS.get(name)
    return entry[0] if entry else name


def curved_block_of(mesh):
    """The curved volume/facet block names present on ``mesh``, or ``()``. Non-empty means the mesh
    came from :meth:`jno.shape.curved` and carries geometry a straight-sided path must not silently
    reinterpret."""
    return tuple(k for k in _CURVED_BLOCKS if k in mesh.cells_dict)


def refuse_curved(mesh, what: str):
    """Raise if ``mesh`` is curved and ``what`` cannot honour it.

    Deliberately a refusal rather than a fallback. Reading a curved mesh through
    :func:`p1_cells_dict` would make these paths *appear* to work while quietly reinstating the O(h²)
    straight-sided geometry error that ``shape.curved()`` exists to remove -- the answer would look
    plausible and be wrong, which is the failure mode this codebase keeps paying for.
    """
    blocks = curved_block_of(mesh)
    if blocks:
        raise NotImplementedError(
            f"{what} does not support curved (isoparametric) geometry; this mesh carries {blocks[0]!r} "
            "cells from shape.curved(). Drop .curved() for this path -- reading it as straight-sided "
            "would silently restore the O(h^2) geometry error that curving removes."
        )


#: meshio cell type -> the plural key its connectivity is stored under in a `mesh_connectivity`.
_MC_CELL_KEY = {
    "line": "lines",
    "triangle": "triangles",
    "tetra": "tetrahedra",
    "quad": "quads",
    "hexahedron": "hexahedra",
}


def mc_cells(mesh_connectivity):
    """``(cells, cell_type)`` from a ``mesh_connectivity``, whatever cell it was built on.

    The stored key depends on the cell (``"triangles"`` vs ``"quads"``), so reading it by
    guessing from ``dimension`` is exactly the assumption quad/hex meshes break. Older
    connectivities predate the ``cell_type`` entry and are inferred from the keys present.
    """
    ct = mesh_connectivity.get("cell_type")
    if ct is None:  # pre-cell_type connectivity: infer from whichever block is present
        for name, key in _MC_CELL_KEY.items():
            if key in mesh_connectivity:
                ct = name
                break
    return np.asarray(mesh_connectivity[_MC_CELL_KEY[ct]]), ct


def p1_cells_dict(mesh):
    """``mesh.cells_dict`` with the P1 blocks filled in from any curved ones.

    A mesh from ``shape.curved()`` stores ``triangle6`` / ``tetra10`` / ``line3``, and the first
    ``dim+1`` columns of such a cell are its vertices. Everything that works on mesh *topology* —
    boundary extraction, apex orientation, nodal volumes, the FD connectivity — wants those vertices
    and is unchanged by the curving, so it reads through here instead of each site learning the
    second-order names. Only code that needs the curved *geometry* (the assembler's Jacobian) should
    go to the second-order block directly.
    """
    cd = mesh.cells_dict
    extra = {p1: np.asarray(cd[c])[:, :n] for c, (p1, n) in _CURVED_BLOCKS.items() if c in cd and p1 not in cd}
    return {**cd, **extra} if extra else cd


#: The top-dimensional ("volume") cell blocks jNO assembles on, per spatial dimension. One canonical
#: list: a mesh carries exactly one of these (``_refuse_mixed_cells``), and every site that has to
#: ask "which blocks are cells rather than facets?" reads it from here.
VOLUME_BLOCKS_BY_DIM = {1: ("line",), 2: ("triangle", "quad"), 3: ("tetra", "hexahedron")}


def volume_cell_type(mesh, dim: int):
    """The mesh's volume block name in the **P1 view**, or ``None`` for a surface/shell mesh.

    Goes through :func:`p1_cells_dict`, so a curved mesh -- which stores only ``tetra10`` /
    ``triangle6`` -- answers ``"tetra"`` / ``"triangle"`` rather than nothing.
    """
    cd = p1_cells_dict(mesh) if getattr(mesh, "cells_dict", None) else {}
    return next((n for n in VOLUME_BLOCKS_BY_DIM.get(int(dim), ()) if n in cd), None)


def mesh_cell_region_membership(mesh, dim: int):
    """``{region_name: (n_cells,) bool}`` for the mesh's NAMED volume cell regions.

    A mesh loaded from a file keeps its gmsh physical volumes in ``cell_sets``. This is the one
    place that turns them into a flat per-cell membership over ``p1_cells_dict[volume_type]`` order
    -- the cell axis every assembler vmaps over -- so the remesh label path and the per-region
    coefficient path cannot drift apart.

    Three things it has to get right, each of which has already cost a debugging session:

    * **Block offsets.** ``cell_sets[name]`` is a list parallel to ``mesh.cells`` with indices local
      to each block, while ``cells_dict[...]`` is the concatenation. A real gmsh mesh has many
      blocks (17 observed on one device), so each block's indices need its cumulative offset.
    * **Curved blocks.** Matching ``blk.type`` against ``"tetra"`` misses ``tetra10`` entirely and
      silently yields no regions. Compare :func:`base_cell_type` instead.
    * **Reader metadata.** ``gmsh:bounding_entities`` and friends are not regions: they carry
      NEGATIVE sentinel indices that would write a label from the wrong end of the array.

    ``interior`` and ``boundary`` are excluded -- they are jNO's own whole-domain sets, not
    materials.
    """
    cell_sets = getattr(mesh, "cell_sets", None) or {}
    want = volume_cell_type(mesh, dim)
    if not cell_sets or want is None:
        return {}
    n_cells = int(np.asarray(p1_cells_dict(mesh)[want]).shape[0])

    offset, seen = {}, 0
    for bi, blk in enumerate(getattr(mesh, "cells", None) or []):
        if base_cell_type(getattr(blk, "type", "")) == want:
            offset[bi] = seen
            seen += len(blk.data)

    out = {}
    for name, entries in cell_sets.items():
        if name in ("interior", "boundary") or ":" in str(name):
            continue  # jNO's own whole-domain sets, and reader metadata
        m = np.zeros(n_cells, dtype=bool)
        hit = False
        for bi, arr in enumerate(entries or []):
            if arr is None or len(arr) == 0 or bi not in offset:
                continue
            idx = np.asarray(arr, dtype=np.int64)
            # Same local-vs-global rule the mesh loader applies: a block-local index cannot exceed
            # block_len - 1, so anything larger must be a global id and is rebased. Reading these
            # arrays with a different convention than the loader would resolve DIFFERENT cells for
            # the same region name on the same mesh.
            block_len = len(getattr(mesh, "cells")[bi].data)
            if idx.size and int(idx.max()) >= block_len:
                idx = idx - int(idx.min())
            idx = idx + offset[bi]
            sel = idx[(idx >= 0) & (idx < n_cells)]
            if sel.size:
                m[sel] = True
                hit = True
        if hit:
            out[str(name)] = m
    return out


class MeshUtils:
    """Static mesh helpers: boundary extraction and normals, nodal measures, visibility and view-factor matrices.

    The class is a namespace; every method is static.
    """

    #: Memory budget, in float64 elements, for one row-block of the axisymmetric ring kernel's
    #: (M, M, n_phi) intermediate. Lower it if the view-factor build OOMs on a small GPU; it changes
    #: only how the work is split, never the result.
    _kernel_block_doubles = 2**24

    @staticmethod
    def _preprocess_mesh_connectivity(mesh, dimension, boundary_indices, congruent_cells=None):
        """Preprocess mesh to build FEM connectivity matrices for finite differences.

        ``congruent_cells=k``: the cells repeat in identical blocks of ``k`` (a structured grid: 2 triangles
        per square, 6 Kuhn tetrahedra per voxel), so the quality line is computed on the first block --
        it is exact there, and the full pass took 29 s of a 42 s build at 96³ (measured)."""
        if mesh is None:
            return

        points = mesh.points[:, :dimension]
        n_points = len(points)
        cells_dict = p1_cells_dict(mesh)  # curved meshes carry only second-order blocks

        if dimension == 1:
            # Check for line elements in the mesh
            if "line" not in cells_dict:
                raise ValueError("1D finite difference support requires line meshes")

            elements = cells_dict["line"]
            element_type = "lines"
            cell_type = "line"

        elif dimension == 2:
            if "triangle" in cells_dict:
                elements = cells_dict["triangle"]
                element_type = "triangles"
                cell_type = "triangle"
                pass  # the constant P1 geometry (area, grad_phi) is deferred to first read, below
            elif "quad" in cells_dict:
                # A quadrilateral mesh carries nodal measures and boundary topology exactly as a
                # triangular one does. What it cannot carry is `p1_grad_phi`: that is the
                # CONSTANT-per-cell P1 gradient the finite-difference stencils are built on, and a
                # bilinear quad's gradient is not constant. Consumers that need it raise by name
                # rather than reading a key that quietly is not there.
                elements = cells_dict["quad"]
                element_type = "quads"
                cell_type = "quad"
            else:
                raise ValueError("2D mesh connectivity requires triangular or quadrilateral meshes")

        elif dimension == 3:
            if "tetra" in cells_dict:
                elements = cells_dict["tetra"]
                element_type = "tetrahedra"
                cell_type = "tetra"
            elif "hexahedron" in cells_dict:
                elements = cells_dict["hexahedron"]
                element_type = "hexahedra"
                cell_type = "hexahedron"
            else:
                raise ValueError("3D mesh connectivity requires tetrahedral or hexahedral meshes")

        else:
            raise ValueError(f"Finite difference not supported for dimension {dimension}")

        # Store connectivity info
        mesh_connectivity = MeshConnectivity(
            {
                "points": points,
                element_type: elements,
                "n_points": n_points,
                "dimension": dimension,
                # The cell topology behind `element_type`. Read it rather than inferring the key
                # from `dimension`: 2-D is now "triangles" OR "quads", 3-D "tetrahedra" OR "hexahedra".
                "cell_type": cell_type,
            }
        )

        if cell_type == "triangle":
            # Deferred: computed on the device, it was a 43-word-per-node transient at every 2-D build
            # (361 MB at 1M nodes, measured) for a table only some consumers read.
            _p1 = {}

            def _p1_geometry(key, points=points, elements=elements):
                if not _p1:
                    area, grad_phi = MeshUtils.precompute_p1_triangle_geometry(points, elements)
                    _p1.update(p1_area=np.array(area), p1_grad_phi=np.array(grad_phi))
                return _p1[key]

            mesh_connectivity.defer("p1_area", lambda: _p1_geometry("p1_area"))
            mesh_connectivity.defer("p1_grad_phi", lambda: _p1_geometry("p1_grad_phi"))

        # Deferred: a quadrature weight per node, which only an integral reads. Measured on a 2-D
        # structured build at 4.2M nodes, computing the volumes eagerly was 2.1 s of a 6.3 s build --
        # a finite-difference solve, which collocates at the nodes and has no quadrature at all,
        # never asks for them. `IntegrationOperators.nodal_volumes` reads the key when it wants it.
        mesh_connectivity.defer("nodal_ds", lambda mc=mesh_connectivity: MeshUtils.compute_nodal_ds(mc))
        mesh_connectivity.defer("nodal_volumes", lambda mc=mesh_connectivity: MeshUtils.compute_nodal_volumes(mc))
        mesh_connectivity["boundary_indices"] = boundary_indices

        bp = points[boundary_indices]
        # The complement of a bounded index set: mark and read off, which is linear, rather than
        # `np.setdiff1d`, which sorts both sides. Same array -- sorted and unique either way.
        _interior = np.ones(len(points), dtype=bool)
        _interior[np.asarray(boundary_indices, dtype=int)] = False
        non_boundary_indices = np.flatnonzero(_interior)
        _bp = points[non_boundary_indices]

        mesh_connectivity["boundary_points"] = bp
        # Use raytrace-based visibility for multi-connected domains (holes),
        # fall back to ordered method for simple single-loop boundaries.
        if dimension == 2 and "triangle" in cells_dict:
            bpe_global = MeshUtils.extract_boundary_edges(cells_dict["triangle"], len(bp))
            bpe_global = np.asarray(bpe_global)

            # Re-map edge indices from full-mesh space to boundary-only space
            global_to_local = {int(gi): li for li, gi in enumerate(boundary_indices)}
            bpe_local = np.array(
                [
                    [global_to_local[int(e[0])], global_to_local[int(e[1])]]
                    for e in bpe_global
                    if int(e[0]) in global_to_local and int(e[1]) in global_to_local
                ]
            )

            mesh_connectivity["boundary_edges"] = bpe_local
            # Deferred: ~n_b^3 raytracing, read only by the view-factor path. See MeshConnectivity.
            mesh_connectivity.defer(
                "VM", lambda: MeshUtils.get_visibility_matrix_raytrace(bp, bpe_local, _bp[0], n_ray_samples=20)
            )
        elif dimension <= 2:
            # 1-D domains: boundary is just 2 points; ordered visibility still works.
            mesh_connectivity.defer("VM", lambda: MeshUtils.get_visibility_matrix_ordered(bp, _bp[0]))
        else:
            # 3-D (and higher): the 2-D ordered visibility algorithm does not
            # generalise to higher-dimensional boundaries.  Store a trivial
            # all-visible placeholder so the rest of the pipeline keeps working.
            # Deferred because the placeholder is dense (n_b, n_b) -- hundreds of MB on a real 3-D
            # mesh, allocated for every domain, and read by nothing unless radiation is in play.
            n_bp = len(bp)
            mesh_connectivity.defer("VM", lambda: np.ones((n_bp, n_bp), dtype=np.float32) - np.eye(n_bp, dtype=np.float32))

        sample = elements if not congruent_cells else np.asarray(elements)[: int(congruent_cells)]
        msg = f"Preprocessed mesh connectivity: {n_points} points, {len(elements)} {element_type}" + _mesh_quality(
            points, sample, str(element_type)
        )

        return mesh_connectivity, msg

    @staticmethod
    def compute_nodal_ds(mesh_connectivity, boundary_indices=None):
        """Compute element measure (length/area/volume) attributed to each node.

        For boundary view factors:
        - 1D domain: ds = length of adjacent line segments (÷2 per node)
        - 2D domain: ds = length of adjacent boundary edges (÷2 per node)
        - 3D domain: ds = area of adjacent boundary faces (÷3 per node)

        Args:
            mesh_connectivity (dict): Preprocessed mesh connectivity from _preprocess_mesh_connectivity
            boundary_indices (array, optional): Indices of boundary nodes. If None, returns ds for all
                nodes.

        Returns:
            ndarray of shape (n_boundary_points,): ds
        """
        dimension = mesh_connectivity["dimension"]
        points = mesh_connectivity["points"]
        n_points = mesh_connectivity["n_points"]

        def scatter(nodes, measure):
            """Split each element's measure equally over its own nodes and accumulate."""
            per_node = np.repeat(measure / nodes.shape[1], nodes.shape[1])
            return np.bincount(nodes.ravel(), weights=per_node, minlength=n_points)

        cells, cell_type = mc_cells(mesh_connectivity)

        if dimension == 1:
            # Boundary = endpoints, ds = half of adjacent line element
            lengths = np.linalg.norm(points[cells[:, 1]] - points[cells[:, 0]], axis=-1)
            ds = scatter(cells, lengths)

        elif dimension == 2:
            # Boundary = edges that appear once in the mesh. A quad's facet is a straight 2-node
            # edge exactly as a triangle's is, so the measure below is unchanged.
            edges = MeshUtils._get_boundary_elements(cells, cell_type)
            lengths = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=-1)
            ds = scatter(edges, lengths)

        elif dimension == 3:
            # Boundary = faces that appear once. Tets give triangles, hexes give quadrilaterals —
            # and a quad face's area needs its cyclic order, so it comes from the unsorted path.
            if cell_type == "hexahedron":
                faces, _ = MeshUtils._boundary_facets_unsorted(cells, cell_type)
                q0, q1, q2, q3 = (points[faces[:, i]] for i in range(4))
                areas = 0.5 * np.linalg.norm(np.cross(q2 - q0, q3 - q1), axis=-1)
            else:
                faces = MeshUtils._get_boundary_elements(cells, cell_type)
                p0, p1, p2 = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
                areas = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=-1)
            ds = scatter(faces, areas)

        else:
            raise ValueError(f"Unsupported dimension: {dimension}")

        if boundary_indices is not None:
            return ds[boundary_indices]

        return ds

    @staticmethod
    def compute_nodal_volumes(mesh_connectivity: dict) -> np.ndarray:
        """Per-node volume weights for interior integration.

        Mirrors ``compute_nodal_ds`` for boundary, but distributes element
        volume/area/length to all interior nodes:

        - 1D: ½ of adjacent segment lengths (trapezoidal rule)
        - 2D: ⅓ of incident triangle areas
        - 3D: ¼ of incident tetrahedron volumes

        Called once during mesh preprocessing and stored as
        ``mesh_connectivity["nodal_volumes"]``.
        """
        # Dispatch on the CELL, not the dimension: 2-D is a triangle or a quad, 3-D a tet or a hex.
        points = mesh_connectivity["points"]
        n_points = mesh_connectivity["n_points"]

        cells, cell_type = mc_cells(mesh_connectivity)

        if cell_type == "line":
            measure = np.linalg.norm(points[cells[:, 1]] - points[cells[:, 0]], axis=-1)

        elif cell_type == "triangle":
            a, b, c = points[cells[:, 0]], points[cells[:, 1]], points[cells[:, 2]]
            ba, ca = b - a, c - a
            measure = 0.5 * np.abs(ba[:, 0] * ca[:, 1] - ba[:, 1] * ca[:, 0])

        elif cell_type == "quad":
            # Shoelace over the 4 vertices — exact for any planar quad, convex or not, and it does
            # not assume the cell is a parallelogram (a general quad's area is not base times height).
            x, y = points[cells][..., 0], points[cells][..., 1]
            measure = 0.5 * np.abs(np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1))

        elif cell_type == "tetra":
            a, b, c, d = (points[cells[:, i]] for i in range(4))
            measure = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6.0

        elif cell_type == "hexahedron":
            measure = np.abs(MeshUtils._hex_signed_volumes(points, cells))

        else:
            raise ValueError(f"Unsupported cell type: {cell_type!r}")

        # each of an element's nodes takes an equal share of its measure
        n_local = cells.shape[1]
        return np.bincount(cells.ravel(), weights=np.repeat(measure / n_local, n_local), minlength=n_points)

    @staticmethod
    def get_boundary_normals(mesh, k=8, boundary_nodes=None):
        """Outward unit normals at the boundary nodes of a mesh.

        ``boundary_nodes`` is an optional boolean over node ids, true for at least every node on the
        boundary, which prunes the face count without changing its answer -- see
        :func:`jno.utils.solver.fem_facets._boundary_faces`.

        Args:
            mesh: the ``meshio.Mesh``.
            k: neighbours used for the k-NN fit where a facet-based normal is unavailable.
            boundary_nodes: optional boolean mask over node ids (see above).

        Returns:
            The normals, one per node.
        """
        points = mesh.points
        # A curved mesh stores second-order blocks; boundary topology and apex orientation come from
        # the vertices, which `p1_cells_dict` supplies. The normals stay straight-facet for now --
        # making them follow the curved surface (Nanson) is a separate step, and slipping it in here
        # would silently change every flux and radiation term.
        cd = p1_cells_dict(mesh)
        if "tetra" in cd:
            bfaces, bapex = MeshUtils._boundary_faces_with_apex(cd["tetra"], boundary_nodes)
            return MeshUtils._compute_normals_from_boundary_faces(points, bfaces, apex_points=points[bapex])
        if "hexahedron" in cd:
            # A hex face has no opposite vertex; the owning cell's centroid orients it instead.
            bfaces, bcent = MeshUtils._boundary_facets_with_centroid(points, cd["hexahedron"], "hexahedron")
            return MeshUtils._compute_normals_from_boundary_faces(points, bfaces, apex_points=bcent)
        if "quad" in cd:
            bedges, bcent = MeshUtils._boundary_facets_with_centroid(points, cd["quad"], "quad")
            if len(bedges):
                return MeshUtils._compute_edge_normals_2d(points, bedges, bcent)
        if "triangle" in cd:
            # 2-D gets the SAME apex orientation 3-D has had: a boundary edge belongs to exactly one
            # triangle, so "outward" is "away from that triangle's opposite vertex" -- exact for any
            # geometry, concave included. It used to fall through to the k-NN PCA fit below. Measured on
            # an annulus (32 boundary vertices), ``n·r̂`` where outward is -1 on the inner ring and +1 on
            # the outer:
            #
            #     PCA fit    inner -0.34591 .. +0.31098      outer +0.87748 .. +1.00000
            #     apex       inner -1.00000 .. -1.00000      outer +1.00000 .. +1.00000
            #
            # i.e. on the concave ring it was not merely mis-oriented but scattered across zero -- some
            # normals pointing each way, none of them radial. The 3-D branch's docstring already called
            # the centroid/PCA family "valid only for convex / star-shaped domains"; 2-D simply never got
            # the exact path.
            bedges, bapex = MeshUtils._boundary_edges_with_apex(cd["triangle"], boundary_nodes)
            if len(bedges):
                return MeshUtils._compute_edge_normals_2d(points, bedges, points[bapex])
            boundary_elements = MeshUtils._get_boundary_elements(cd["triangle"], "triangle")
            actual_dim = 2
        else:
            raise ValueError("Unsupported mesh type.")

        boundary_indices = unique_values(boundary_elements)
        return MeshUtils._compute_normals_pca(points, boundary_indices, actual_dim, k, mesh=mesh)

    @staticmethod
    def _boundary_edges_with_apex(triangle_cells, boundary_nodes=None):
        """Boundary edges of a triangle mesh, each with the apex of its owning element.

        The 2-D twin of :meth:`_boundary_faces_with_apex`. ``_LOCAL_FACES_TRI[k]`` already stores the
        opposite vertex as its 3rd entry, so the apex follows from the local face index with no search,
        and ``_boundary_faces`` is the same cached sort+unique the assembler runs.
        """
        from ..utils.solver.fem_facets import _LOCAL_FACES_TRI, _boundary_faces

        cells = np.asarray(triangle_cells, dtype=np.int64)
        flat, sel, n_local = _boundary_faces(cells, _LOCAL_FACES_TRI, 2, boundary_nodes)
        parent_cell, local_face = sel // n_local, sel % n_local
        apex_local = np.asarray([entry[2] for entry in _LOCAL_FACES_TRI], dtype=np.int64)
        return flat[sel], cells[parent_cell, apex_local[local_face]]

    @staticmethod
    def _compute_edge_normals_2d(points, boundary_edges, apex_points):
        """Per-vertex outward normals for a 2-D boundary, oriented away from each edge's apex.

        Returns ``(normals, boundary_indices)`` to match :meth:`_compute_normals_from_boundary_faces` and
        :meth:`_compute_normals_pca`. Edge normals are accumulated at their two endpoints **unnormalised**,
        so the average is length-weighted exactly as the 3-D path is area-weighted, then normalised once.
        """
        pts = np.asarray(points, dtype=np.float64)[:, :2]
        e = np.asarray(boundary_edges, dtype=np.int64)
        p0, p1 = pts[e[:, 0]], pts[e[:, 1]]
        t = p1 - p0
        n = np.stack([t[:, 1], -t[:, 0]], axis=1)  # rotate the tangent 90 degrees
        flip = np.einsum("ij,ij->i", n, 0.5 * (p0 + p1) - np.asarray(apex_points, dtype=np.float64)[:, :2]) < 0.0
        n = np.where(flip[:, None], -n, n)

        acc = np.zeros_like(pts)
        for c in range(2):
            # ``e.ravel()`` interleaves per edge -- (e0a, e0b, e1a, e1b, ...) -- so the weights must
            # ``repeat`` (each edge's normal twice, adjacent), not ``tile``.
            acc[:, c] = np.bincount(e.ravel(), weights=np.repeat(n[:, c], 2), minlength=len(pts))
        idx = unique_values(e)
        out = acc[idx]
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-20), idx

    @staticmethod
    def _boundary_faces_with_apex(tetra_cells, boundary_nodes=None):
        """Boundary faces of a tetrahedral mesh, each with the apex of its owning element.

        A boundary face is shared by exactly one tetrahedron; that tet's fourth vertex (the
        one not on the face) is the ``apex``. Returns ``(faces, apex)`` where ``faces`` are
        node triples and ``apex`` the per-face opposite-vertex node index -- enough to orient
        each face outward exactly (away from the apex), for any geometry incl. concave ones.
        """
        from ..utils.solver.fem_facets import _LOCAL_FACES_TET, _boundary_faces

        # Reuses the shared (cached) face computation rather than repeating the sort+unique a third
        # time -- this was 0.93 s of a 2.95 s domain build, and the assembler had already done the
        # identical work. ``_LOCAL_FACES_TET[k]`` stores the apex as its 4th entry, so the opposite
        # vertex follows from the local face index without any extra search.
        cells = np.asarray(tetra_cells, dtype=np.int64)
        flat, sel, n_local = _boundary_faces(cells, _LOCAL_FACES_TET, 3, boundary_nodes)
        parent_cell, local_face = sel // n_local, sel % n_local
        apex_local = np.asarray([entry[3] for entry in _LOCAL_FACES_TET], dtype=np.int64)
        return flat[sel], cells[parent_cell, apex_local[local_face]]

    @staticmethod
    def _hex_signed_volumes(points, cells):
        """Signed volume of each hexahedron, by the divergence theorem over its 6 faces.

        ``∫_V dV = (1/3) ∮_∂V x·n dA``, evaluated by splitting every quadrilateral face into two
        triangles. Exact for a trilinear hex whose faces are planar (a structured or swept mesh);
        for a warped face the two-triangle split is the same approximation the face normals use, so
        the two stay consistent. Signed rather than absolute so a caller can also use it to detect
        an inverted cell.
        """
        from ..utils.solver.fem_facets import _LOCAL_FACES_HEX

        v = np.asarray(points, dtype=np.float64)[np.asarray(cells, dtype=np.int64)]  # (n, 8, 3)
        vol = np.zeros(len(v))
        for a, b, c, d in _LOCAL_FACES_HEX:
            for t in ((a, b, c), (a, c, d)):
                p0, p1, p2 = v[:, t[0]], v[:, t[1]], v[:, t[2]]
                vol += np.einsum("ij,ij->i", p0, np.cross(p1 - p0, p2 - p0)) / 6.0
        return vol

    @staticmethod
    def _boundary_facets_with_centroid(points, cells, cell_type):
        """Boundary facets of a tensor-product mesh, each with its owning cell's centroid.

        The tensor-product twin of :meth:`_boundary_faces_with_apex` / :meth:`_boundary_edges_with_apex`.
        Those orient a facet outward using the owning cell's *opposite vertex*, which a quad edge or
        a hex face does not have -- there is no single vertex off the facet. The cell centroid plays
        the same role and is exact for a convex cell (every cell of a structured or recombined mesh),
        so the two agree wherever both are defined.

        Returns ``(facet_nodes, centroid_points)``, matching the ``apex_points`` contract of the
        normal builders: one *coordinate* per facet to point away from.
        """
        cells = np.asarray(cells, dtype=np.int64)
        facets, parent_cell = MeshUtils._boundary_facets_unsorted(cells, cell_type)
        centroids = np.asarray(points, dtype=np.float64)[cells[parent_cell]].mean(axis=1)
        return facets, centroids

    @staticmethod
    def _boundary_facets_unsorted(cells, cell_type):
        """``(facet_nodes, parent_cell)`` for the boundary facets, in LOCAL-TABLE node order.

        The companion of :meth:`_get_boundary_elements`, which returns the same facets with each
        row *sorted* into a canonical key. Sorting is what makes "occurs once" cheap to test, and it
        is harmless for a triangle (any permutation spans the same triangle) -- but it destroys a
        quadrilateral's cyclic order, and a quad's area and normal both depend on which pair of
        vertices is its diagonal. Anything geometric about a 4-node facet must come through here.
        """
        from ..utils.solver.fem_facets import _boundary_faces, _face_table

        cells = np.asarray(cells, dtype=np.int64)
        local_faces, n_face_nodes = _face_table(cell_type)
        flat, sel, n_local = _boundary_faces(cells, local_faces, n_face_nodes)
        return flat[sel], sel // n_local

    @staticmethod
    def _compute_normals_from_boundary_faces(points, boundary_faces, apex_points=None):
        """Compute robust 3D boundary vertex normals from boundary triangle faces.

        When ``apex_points`` is given -- one point per face, the opposite vertex of the single
        volume element that owns that face -- each face normal is oriented to point *away* from
        that vertex. This is exact for any geometry, including concave boundaries (a roll
        contact arc, an L-shape, a T-junction). Without it, faces are oriented by the global
        mesh centroid, which is valid only for convex / star-shaped domains and is kept as a
        fallback for callers that have no volume connectivity. Normals are accumulated per
        vertex (area-weighted via unnormalized face normals).

        Vectorized over faces: the per-face Python loop this replaces called ``np.cross`` and
        ``np.linalg.norm`` on 3-vectors once per boundary face, which cost 0.52 s of a 5.6 s 3-D
        build. The per-vertex accumulation becomes three ``bincount`` scatters, so it sums in vertex
        order rather than face order -- a last-ulp difference on a quantity that is normalized
        immediately afterwards.
        """
        pts = np.asarray(points[:, :3], dtype=np.float64)
        faces = np.asarray(boundary_faces, dtype=np.int64)
        if faces.size == 0:
            return np.zeros((0, 3), dtype=np.float64), np.array([], dtype=np.int64)

        apex = None if apex_points is None else np.asarray(apex_points[:, :3], dtype=np.float64)
        centroid = np.mean(pts, axis=0)
        eps = 1e-20

        if faces.shape[1] == 4:
            # A quadrilateral face (hexahedral mesh): the cross product of the DIAGONALS is the
            # right generalization -- for a planar quad its magnitude is 2*area, exactly as the
            # triangle formula below, and it uses all four nodes so a slight non-planarity averages
            # rather than picking whichever three nodes came first.
            q0, q1, q2, q3 = (pts[faces[:, i]] for i in range(4))
            n = np.cross(q2 - q0, q3 - q1)
            fc = (q0 + q1 + q2 + q3) / 4.0
        else:
            p0, p1, p2 = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
            # Unnormalized normal magnitude is 2*face_area.
            n = np.cross(p1 - p0, p2 - p0)
            fc = (p0 + p1 + p2) / 3.0
        # Outward = away from the owning element's apex (exact); else away from centroid.
        ref = centroid[None, :] if apex is None else apex
        n = np.where((np.einsum("ij,ij->i", n, fc - ref) < 0.0)[:, None], -n, n)
        # a degenerate face contributes nothing, exactly as the loop's `continue` did
        n = np.where((np.linalg.norm(n, axis=1) >= eps)[:, None], n, 0.0)

        # faces.ravel() is face-major (f0's nodes, then f1's...), which is what the repeat pairs with
        flat, contrib = faces.ravel(), np.repeat(n, faces.shape[1], axis=0)
        vnorm = np.stack([np.bincount(flat, weights=contrib[:, c], minlength=len(pts)) for c in range(3)], axis=1)

        boundary_indices = unique_values(faces.ravel())
        out = vnorm[boundary_indices]
        lens = np.linalg.norm(out, axis=1, keepdims=True)

        # Fallback for numerically degenerate vertices.
        bad = lens[:, 0] < eps
        if np.any(bad):
            radial = pts[boundary_indices[bad]] - centroid
            radial_len = np.linalg.norm(radial, axis=1, keepdims=True)
            radial_len[radial_len < eps] = 1.0
            out[bad] = radial / radial_len
            lens[bad] = 1.0

        out = out / lens
        return out, boundary_indices

    @staticmethod
    def _get_boundary_elements(cells, cell_type):
        """Finds elements (lines/triangles) that appear only once.

        Delegates to the assembler's cached face computation so that a domain build and the
        assembly that follows it share one sort+unique over the mesh rather than paying ~1 s each.
        """
        from ..utils.solver.fem_facets import boundary_face_set

        return boundary_face_set(np.asarray(cells), cell_type)

    @staticmethod
    def _get_boundary_elements_reference(cells, cell_type):
        """Independent implementation, kept as the oracle the shared/cached path is tested against."""
        if cell_type == "tetra":
            faces = np.sort(
                np.vstack(
                    [
                        cells[:, [0, 1, 2]],
                        cells[:, [0, 1, 3]],
                        cells[:, [0, 2, 3]],
                        cells[:, [1, 2, 3]],
                    ]
                ),
                axis=1,
            )
        else:  # triangle
            faces = np.sort(
                np.vstack([cells[:, [0, 1]], cells[:, [1, 2]], cells[:, [2, 0]]]),
                axis=1,
            )

        unique_elements, counts = np.unique(faces, axis=0, return_counts=True)
        return unique_elements[counts == 1]

    @staticmethod
    def _points_in_polygon_2d(pts, edges, all_points, block=1 << 22):
        """Ray-casting point-in-polygon test, every point against every edge at once.

        Crossing-number rule (Shimrat, "Algorithm 112: Position of point relative to polygon",
        Comm. ACM 5(8), 1962): a point is inside when a ray cast along +x crosses the boundary an
        odd number of times.

        Args:
            pts ((m, 2) array of query points.)
            edges ((n_edges, 2) array of indices into `all_points`, or None.)
            all_points ((n, >=2) array holding the edge endpoints.)
            block (int, cap on the (points x edges) temporary, processed in chunks of this many pairs.)

        Returns:
            (m,) bool array, True where the point is inside. All-True when `edges` is None, matching
            the caller's "no boundary information, assume inside" fallback.
        """
        pts = np.atleast_2d(pts)
        if edges is None or len(edges) == 0:
            return np.ones(len(pts), dtype=bool)

        edges = np.asarray(edges)
        x0, y0 = all_points[edges[:, 0], 0], all_points[edges[:, 0], 1]
        x1, y1 = all_points[edges[:, 1], 0], all_points[edges[:, 1], 1]
        dy = y1 - y0
        # a horizontal edge can never be crossed; keep it out of the divisor rather than
        # dividing by zero and masking the nan afterwards
        safe_dy = np.where(dy == 0.0, 1.0, dy)
        crossable = dy != 0.0

        rows = max(1, block // max(len(edges), 1))
        inside = np.empty(len(pts), dtype=bool)
        for lo in range(0, len(pts), rows):
            x = pts[lo : lo + rows, 0:1]
            y = pts[lo : lo + rows, 1:2]
            straddles = (y0 > y) != (y1 > y)
            x_int = x0 + (x1 - x0) * (y - y0) / safe_dy
            crossings = np.count_nonzero(straddles & crossable & (x < x_int), axis=1)
            inside[lo : lo + rows] = crossings % 2 == 1
        return inside

    @staticmethod
    def _compute_normals_pca(points, boundary_indices, dim, k=8, mesh=None):
        """
        Compute outward-pointing normals for boundary points using PCA.

        Handles both outer boundaries and inner boundaries (holes) correctly.
        Normals always point OUT of the domain material.
        """
        coords = points[boundary_indices, :dim]

        tree = KDTree(coords)
        _, neighbors = tree.query(coords, k=min(k, len(coords)))
        neighbors = neighbors.reshape(len(coords), -1)  # k=1 drops the neighbour axis

        mesh_centroid = np.mean(points[:, :dim], axis=0)

        # Get boundary edges for point-in-polygon test
        boundary_edges = None
        if dim == 2 and mesh is not None and "triangle" in mesh.cells_dict:
            boundary_edges = MeshUtils._get_boundary_elements(mesh.cells_dict["triangle"], "triangle")

        # --- normals: one batched SVD over every neighbourhood patch ---------------------------
        # KDTree returns a fixed k, so the patches stack into a single (n_boundary, k, dim) array
        # and the decomposition batches. The last right-singular vector is the direction of least
        # variance, i.e. the surface normal.
        patches = coords[neighbors]
        _, _, vh = np.linalg.svd(patches - patches.mean(axis=1, keepdims=True))
        v_normals = vh[:, -1, :]
        v_normals = v_normals / (np.linalg.norm(v_normals, axis=1, keepdims=True) + 1e-12)

        # --- orientation: a normal points OUT, i.e. away from the material ---------------------
        # Step a short way along each normal and against it, and keep the direction that lands
        # outside the domain.
        step_size = 1e-4 * np.max(np.abs(coords.max(axis=0) - coords.min(axis=0)))
        if dim == 2:
            inside_positive = MeshUtils._points_in_polygon_2d(
                coords + step_size * v_normals, boundary_edges, points[:, :dim]
            )
            inside_negative = MeshUtils._points_in_polygon_2d(
                coords - step_size * v_normals, boundary_edges, points[:, :dim]
            )
            flip = inside_positive & ~inside_negative
            # both sides inside, or both outside -- the test is inconclusive here
            undecided = inside_positive == inside_negative
        else:
            flip = np.zeros(len(coords), dtype=bool)
            undecided = np.ones(len(coords), dtype=bool)

        # 3D, no boundary edges, and inconclusive 2D points fall back to the centroid heuristic
        outward = np.einsum("ij,ij->i", v_normals, coords - mesh_centroid) < 0
        flip = np.where(undecided, outward, flip)

        return np.where(flip[:, None], -v_normals, v_normals), boundary_indices

    @staticmethod
    @jax.jit
    def get_visibility_matrix_ordered(P_bnd: jnp.ndarray, P_int: jnp.ndarray) -> jnp.ndarray:
        """Compute visibility matrix for boundary points considering interior points.

        Args:
            P_bnd (jnp.ndarray): (n_bnd, 2) boundary points of the mesh (simple polygon).
            P_int (jnp.ndarray): (n_int, 2) interior points of the mesh.

        Returns:
            jnp.ndarray: (n_bnd, n_bnd) boolean visibility matrix. VM[i,j] = 1 if boundary point i can "see"
                boundary point j.
            Two boundary points are visible if
            1. The line segment between them does not intersect any boundary edge
            (except at the endpoints themselves).
            2. The ray passes through the interior (midpoint inside polygon).
            3. No other boundary point lies on the segment between them.
        """

        def order_boundary_points(P):
            """Order boundary points counter-clockwise by angle from centroid."""
            center = jnp.mean(P, axis=0)
            angles = jnp.arctan2(P[:, 1] - center[1], P[:, 0] - center[0])
            return jnp.argsort(angles)

        # Order boundary points
        order = order_boundary_points(P_bnd)
        P = P_bnd[order]

        @jax.jit
        def _compute(P, P_interior):
            n_bnd = P.shape[0]
            ks = jnp.arange(n_bnd)

            # Polygon edges: edge k connects point k to point (k+1) mod n
            C = P  # Start points of edges (n_bnd, 2)
            D = jnp.roll(P, -1, axis=0)  # End points of edges (n_bnd, 2)

            def orient(p, q, r):
                """
                Compute orientation of triplet (p, q, r).
                Returns positive if counter-clockwise, negative if clockwise, 0 if collinear.
                """
                return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

            def point_in_polygon(pt):
                """
                Ray-casting point-in-polygon test for a single point pt (2,).
                Returns True if pt is inside (or on) the polygon defined by C-D.
                """
                x = pt[0]
                y = pt[1]

                x0 = C[:, 0]
                y0 = C[:, 1]
                x1 = D[:, 0]
                y1 = D[:, 1]

                # Edges that straddle the horizontal ray at y
                cond = ((y0 > y) != (y1 > y)) & (y1 != y0)

                # x-coordinate where the ray at height y intersects the edge
                x_int = x0 + (x1 - x0) * (y - y0) / (y1 - y0 + 1e-12)

                crossings = cond & (x < x_int)

                # Inside if number of crossings is odd
                inside = jnp.mod(jnp.sum(crossings.astype(jnp.int32)), 2) == 1
                return inside

            def segments_intersect_strict(A, B, C_pt, D_pt):
                """
                Check if segment AB strictly intersects segment CD.
                Returns True only if they cross each other (not just touch at endpoints).
                """
                o1 = orient(A, B, C_pt)
                o2 = orient(A, B, D_pt)
                o3 = orient(C_pt, D_pt, A)
                o4 = orient(C_pt, D_pt, B)

                # Strict intersection: both segments must straddle each other
                return (o1 * o2 < 0.0) & (o3 * o4 < 0.0)

            def point_on_segment(A, B, P_test, tol=1e-8):
                """Check if point P_test lies on segment AB (excluding endpoints).

                Args:
                    A, B (points defining the segment)
                    P_test (point to test)
                    tol (tolerance for collinearity and bounds checking)

                Returns:
                    True if P_test is strictly on segment AB (not at endpoints): bool
                """
                # Vector from A to B
                AB = B - A
                # Vector from A to P
                AP = P_test - A

                # Length squared of AB
                AB_len_sq = jnp.dot(AB, AB)

                # Parameter t where P = A + t * AB
                # t = dot(AP, AB) / dot(AB, AB)
                t = jnp.dot(AP, AB) / (AB_len_sq + 1e-12)

                # Point on line closest to P_test
                closest = A + t * AB

                # Distance from P_test to the line
                dist_sq = jnp.sum((P_test - closest) ** 2)

                # Check if:
                # 1. Point is close to the line (collinear)
                # 2. t is strictly between 0 and 1 (not at endpoints)
                is_collinear = dist_sq < tol**2
                is_between = (t > tol) & (t < 1.0 - tol)

                return is_collinear & is_between

            def boundary_point_blocks_segment(A, B, i, j):
                """
                Check if any OTHER boundary point (not i or j) lies on segment AB.

                This ensures the ray terminates at the first boundary point it hits.
                """

                def check_single_point(k):
                    # Skip the endpoints themselves
                    is_endpoint = (k == i) | (k == j)
                    P_k = P[k]
                    on_segment = point_on_segment(A, B, P_k)
                    return (~is_endpoint) & on_segment

                # Check all boundary points
                blocked_by = jax.vmap(check_single_point)(ks)
                return jnp.any(blocked_by)

            def seg_visible(i, j):
                """
                Check if the segment from boundary point i to boundary point j is visible.

                Visible means:
                1. The segment does not intersect any polygon edge (except adjacent ones)
                2. The midpoint lies inside the polygon
                3. No other boundary point lies on the segment

                """
                A = P[i]
                B = P[j]

                # === Check 1: No intersection with polygon edges ===
                k2 = (ks + 1) % n_bnd

                # Skip edges that share an endpoint with the query segment
                is_adjacent = (ks == i) | (ks == j) | (k2 == i) | (k2 == j)

                # Broadcast A and B for vectorized computation
                A_b = jnp.broadcast_to(A, (n_bnd, 2))
                B_b = jnp.broadcast_to(B, (n_bnd, 2))

                # Check intersection with each edge
                intersects = segments_intersect_strict(A_b, B_b, C, D)

                # Mask out adjacent edges
                intersects = intersects & (~is_adjacent)

                # No edge intersection
                no_edge_intersection = ~jnp.any(intersects)

                # === Check 2: Midpoint inside polygon ===
                mid = 0.5 * (A + B)
                midpoint_inside = point_in_polygon(mid)

                # === Check 3: No other boundary point on the segment ===
                no_blocking_point = ~boundary_point_blocks_segment(A, B, i, j)

                # All conditions must be satisfied
                return no_edge_intersection & midpoint_inside & no_blocking_point

            def outer_body(i, VM):
                def inner_body(j, row):
                    is_same = i == j

                    # Adjacent boundary points are always visible (they share an edge)
                    is_adjacent_point = (j == (i + 1) % n_bnd) | (j == (i - 1 + n_bnd) % n_bnd)

                    visible_ij = jax.lax.cond(
                        is_same,
                        lambda: False,
                        lambda: jax.lax.cond(is_adjacent_point, lambda: True, lambda: seg_visible(i, j)),
                    )  # Diagonal is always 0 (can't see itself)  # Adjacent boundary points are always visible
                    row = row.at[j].set(visible_ij)
                    return row

                row = VM[i]
                row = jax.lax.fori_loop(0, n_bnd, inner_body, row)
                VM = VM.at[i].set(row)
                return VM

            VM0 = jnp.zeros((n_bnd, n_bnd), dtype=jnp.float32)
            VM = jax.lax.fori_loop(0, n_bnd, outer_body, VM0)

            return VM

        # Compute visibility in ordered space
        visible_ord = _compute(P, P_int)

        # Reorder back to original point ordering
        inv_order = jnp.argsort(order)
        visible = visible_ord[jnp.ix_(inv_order, inv_order)]

        # Ensure diagonal is zero (point can't see itself)
        n = visible.shape[0]
        VM_jax = visible.at[jnp.diag_indices(n)].set(0.0)

        return VM_jax

    @staticmethod
    def get_visibility_matrix_raytrace(
        boundary_points, boundary_edges, interior_point=None, n_ray_samples: int = 3
    ) -> jnp.ndarray:
        """Compute visibility matrix via segment–edge intersection tests.

        Two boundary points see each other if and only if the straight line
        between them does **not** cross any boundary edge (excluding the
        edges adjacent to the two endpoints).  This is exact for any closed
        2-D enclosure and avoids the fragile point-in-polygon sampling that
        the previous implementation relied on.

        The computation is fully vectorized over target points for each
        source point, giving O(N · E) work per source row.

        Args:
            boundary_points (array-like, shape (N, 2)): Coordinates of the boundary discretisation points.
            boundary_edges (array-like, shape (E, 2)): Index pairs into *boundary_points* defining the
                boundary segments.
            interior_point (ignored (kept for API compatibility))
            n_ray_samples (ignored (kept for API compatibility))

        Returns:
            jnp.ndarray, shape (N, N): Binary visibility matrix (float32).  ``VM[i, j] = 1`` means point *i*
                can see point *j*.
        """

        import numpy as np

        P = np.asarray(boundary_points, dtype=np.float64)
        edges = np.asarray(boundary_edges, dtype=np.int32)

        from jno.utils.solver._warp_geom import visibility_raytrace_2d_warp, warp_available

        if warp_available():
            return jnp.array(visibility_raytrace_2d_warp(P, edges))

        n_bnd = P.shape[0]
        n_edges = edges.shape[0]

        E0 = P[edges[:, 0]]  # (n_edges, 2)
        E1 = P[edges[:, 1]]  # (n_edges, 2)

        # ==================================================================
        # Build adjacency: adj_mask[j, k] = True if edge k touches point j
        # ==================================================================
        adj_mask = np.zeros((n_bnd, n_edges), dtype=bool)
        for k in range(n_edges):
            adj_mask[edges[k, 0], k] = True
            adj_mask[edges[k, 1], k] = True

        # ==================================================================
        # Precompute edge directions and 2-D cross-product helper
        # ==================================================================
        edge_dir = E1 - E0  # (n_edges, 2)

        def cross2d(a, b):
            return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

        # ==================================================================
        # For each source point, test all target segments against all edges
        # ==================================================================
        VM = np.zeros((n_bnd, n_bnd), dtype=np.float32)

        for i in range(n_bnd):
            A = P[i]  # (2,)

            AB = P - A  # (n_bnd, 2)  — direction vectors to every target
            AB_exp = AB[:, None, :]  # (n_bnd, 1, 2)
            edge_exp = edge_dir[None, :, :]  # (1, n_edges, 2)
            diff_row = (E0 - A)[None, :, :]  # (1, n_edges, 2)

            denom = cross2d(AB_exp, edge_exp)  # (n_bnd, n_edges)
            parallel = np.abs(denom) < 1e-12
            denom_safe = np.where(parallel, 1.0, denom)

            t_seg = cross2d(diff_row, edge_exp) / denom_safe  # param on A→B
            t_edge = cross2d(diff_row, AB_exp) / denom_safe  # param on edge

            eps = 1e-10
            crossings = (~parallel) & (t_seg > eps) & (t_seg < 1 - eps) & (t_edge > eps) & (t_edge < 1 - eps)

            # Ignore edges that share an endpoint with source or target
            crossings[:, adj_mask[i]] = False  # edges touching source i
            crossings &= ~adj_mask  # edges touching each target j

            any_crossing = np.any(crossings, axis=1)  # (n_bnd,)

            visible = ~any_crossing
            visible[i] = False  # no self-visibility

            VM[i, :] = visible.astype(np.float32)

        return jnp.array(VM)

    @staticmethod
    def extract_boundary_edges(triangles: jnp.ndarray, n_points: int) -> jnp.ndarray:
        """Extract boundary edges from triangle connectivity.
        Boundary edges appear in exactly one triangle.

        Args:
            triangles (jnp.ndarray): (n_tri, 3) triangle connectivity.
            n_points (int): Unused; kept because callers pass it positionally.

        Returns:
            jnp.ndarray: (n_boundary_edges, 2) boundary edge indices, each sorted low-to-high. The edges
                come back in lexicographic order rather than first-encountered order -- they describe an
                unordered edge set, and the callers either re-index or chain them into loops.
        """
        return jnp.array(MeshUtils._get_boundary_elements(np.asarray(triangles), "triangle"))

    @staticmethod
    @jax.jit
    def get_view_factor_3d(P, VM, Nrm, ds):
        """Point-to-point diffuse view-factor matrix of a 3-D enclosure surface, ``F_ij = cosθ_i cosθ_j ds_j / (π r²)``
        with occlusion from ``VM`` and the self-pair removed.

        Args:
            P: boundary points, ``(n, d)``.
            VM: the visibility matrix, ``(n, n)`` (0/1, occlusion).
            Nrm: unit normals pointing into the enclosure, ``(n, d)``.
            ds: per-point boundary measure (length or area).

        Returns:
            The view-factor matrix ``F``, ``(n, n)``.
        """
        n_pts = P.shape[0]

        v = P[None, :, :] - P[:, None, :]  # (N,N,3), x_j - x_i
        r = jnp.linalg.norm(v, axis=-1)  # (N,N)

        # avoid divide by zero only on diagonal
        r_safe = r + jnp.eye(n_pts)
        r_hat = v / r_safe[..., None]  # (N,N,3)

        # cosines
        cos_i = jnp.sum(Nrm[:, None, :] * r_hat, axis=-1)  # (N,N)
        cos_j = -jnp.sum(Nrm[None, :, :] * r_hat, axis=-1)  # (N,N)

        # physical clipping
        cos_i = jnp.maximum(0.0, cos_i)
        cos_j = jnp.maximum(0.0, cos_j)

        # kernel
        F_ij = (cos_i * cos_j) / (jnp.pi * r_safe**2)  # 3D Formula

        # apply visibility
        F_ij = F_ij * VM

        # total view factor from i
        F = jnp.sum(F_ij * ds[None, :], axis=1)

        return F

    @staticmethod
    @jax.jit
    def get_view_factor_2d(P, VM, Nrm, ds):
        """Point-to-point diffuse view-factor matrix of a 2-D enclosure, ``F_ij = cosθ_i cosθ_j ds_j / (2 r)``
        with occlusion from ``VM`` and the self-pair removed.

        Args:
            P: boundary points, ``(n, d)``.
            VM: the visibility matrix, ``(n, n)`` (0/1, occlusion).
            Nrm: unit normals pointing into the enclosure, ``(n, d)``.
            ds: per-point boundary measure (length or area).

        Returns:
            The view-factor matrix ``F``, ``(n, n)``.
        """
        n_pts = P.shape[0]

        v = P[None, :, :] - P[:, None, :]
        r = jnp.linalg.norm(v, axis=-1)

        r_safe = r + jnp.eye(n_pts)
        r_hat = v / r_safe[..., None]

        cos_i = jnp.sum(Nrm[:, None, :] * r_hat, axis=-1)
        cos_j = -jnp.sum(Nrm[None, :, :] * r_hat, axis=-1)

        cos_i = jnp.maximum(0.0, cos_i)
        cos_j = jnp.maximum(0.0, cos_j)

        F_ij = (cos_i * cos_j) / (2.0 * r_safe)
        F_ij = F_ij * VM
        F_ij = F_ij * (1 - jnp.eye(n_pts))

        # include quadrature weights
        F_op = F_ij * ds[None, :]

        # enforce row sum = 1
        # row_sum = jnp.sum(F_op, axis=1, keepdims=True)
        F_op = F_op  # / row_sum

        return F_op

    @staticmethod
    def get_view_factor_axisymmetric(P, VM, Nrm, ds, n_phi: int = 16):
        r"""Axisymmetric (cylindrical) point-to-point view-factor matrix ``F_op[i, j]``.

        For a body of revolution the enclosure is described in the meridional ``(r, z)`` half-plane
        (``P[:, 0] = r``, ``P[:, 1] = z``); by rotational symmetry the receiver ``i`` is fixed at
        azimuth ``phi = 0`` and the source ``j`` is a full ring, integrated over the azimuthal angle:

        .. math::
            F_{ij} \approx r_j \, \mathrm{ds}_j \, \frac{1}{n_\phi}
                \sum_{m} \frac{\cos\theta_i(\phi_m)\,\cos\theta_j(\phi_m)}{\pi R(\phi_m)^2}

        a midpoint quadrature (``n_phi`` uniform samples) of the diffuse point-to-ring kernel. The
        factor ``r_j`` is the cylindrical Jacobian of the ring. Only the self-pair (diagonal) is
        removed; same-surface concave self-view is left to the visibility matrix ``VM``.

        Args:
            P: boundary points in the meridional plane, ``(n, 2)`` as ``(r, z)``.
            VM: the visibility matrix, ``(n, n)``.
            Nrm: unit normals pointing into the enclosure, ``(n, 2)``.
            ds: per-point boundary measure.
            n_phi: azimuthal samples.

        Returns:
            The view-factor matrix, ``(n, n)``.

        Reference: M. F. Modest, *Radiative Heat Transfer*, 3rd ed., Ch. 4 (view factors;
        bodies of revolution / the crossed-strings and ring-integration constructions).
        """
        n = P.shape[0]
        r = P[:, 0]
        z = P[:, 1]
        nr = Nrm[:, 0]
        nz = Nrm[:, 1]

        phi = jnp.linspace(0.0, 2.0 * jnp.pi, n_phi, endpoint=False)  # (M,)

        # Shape expansions: (N_i, N_j, M)
        r_i, z_i, nr_i, nz_i = (a[:, None, None] for a in (r, z, nr, nz))
        r_j, z_j, nr_j, nz_j = (a[None, :, None] for a in (r, z, nr, nz))
        phi_m = phi[None, None, :]

        # Displacement from receiver i (at phi=0) to source j (at angle phi_m)
        dx = r_j * jnp.cos(phi_m) - r_i  # (N_i, N_j, M)
        dy = r_j * jnp.sin(phi_m)
        dz = z_j - z_i

        R2 = dx**2 + dy**2 + dz**2
        R = jnp.sqrt(R2 + 1e-30)

        # cos theta_i: n_i (2D, in the r-z plane at phi=0) dotted with the 3D direction
        cos_i = (nr_i * dx + nz_i * dz) / R
        # cos theta_j: n_j rotated into 3D = (nr_j cos phi, nr_j sin phi, nz_j); take negative dot
        dot_j = nr_j * jnp.cos(phi_m) * dx + nr_j * jnp.sin(phi_m) * dy + nz_j * dz
        cos_j = -dot_j / R

        cos_i = jnp.maximum(0.0, cos_i)
        cos_j = jnp.maximum(0.0, cos_j)

        # Azimuthal integral of the diffuse kernel: int_0^2pi (...) dphi ~= (2pi/n_phi) * sum_m (...).
        # (A plain mean would compute the ring AVERAGE and underestimate the view factor by 2*pi.)
        dphi = 2.0 * jnp.pi / n_phi
        kernel = dphi * jnp.sum(cos_i * cos_j / (jnp.pi * R2 + 1e-30), axis=-1)  # (N_i, N_j)
        F_op = kernel * r[None, :] * VM * ds[None, :]
        F_op = F_op * (1 - jnp.eye(n))
        return F_op

    @staticmethod
    def get_view_factor_1d(P, VM, Nrm, ds):
        """View factors in 1-D: every point sees the other end fully, so all ones.

        Args:
            P: boundary points.
            VM: unused.
            Nrm: unused.
            ds: unused.

        Returns:
            ``jnp.ones(n)``.
        """
        n_pts = P.shape[0]
        return jnp.ones(n_pts)

    @staticmethod
    def get_view_factor_2d_element(E0, E1, Nrm, VM, n_quad: int = 3):
        r"""Element-based 2D view-factor matrix ``F[i, j]`` by double-area Gauss quadrature.

        Each radiating boundary element is a straight segment ``[E0_k, E1_k]`` with constant outward
        normal ``Nrm_k`` (pointing into the enclosure). The diffuse exchange factor between elements is

        .. math::
            F_{ij} = \frac{1}{L_i} \int_{e_i}\!\int_{e_j}
                      \frac{\cos\theta_i\,\cos\theta_j}{2\,r}\; \mathrm{d}s_j\,\mathrm{d}s_i ,

        evaluated with ``n_quad`` Gauss-Legendre points per element (``n_quad=1`` reduces to the
        midpoint/point kernel). Integrating over the element extent (rather than a single point) is what
        makes the near-field self-view of concave surfaces accurate. ``VM`` is the element-to-element
        visibility (0/1) carrying occlusion; only the self-pair (diagonal) is otherwise removed.

        Args:
            E0: element start points, ``(m, 2)``.
            E1: element end points, ``(m, 2)``.
            Nrm: unit element normals pointing into the enclosure, ``(m, 2)``.
            VM: element-to-element visibility (0/1), ``(m, m)``.
            n_quad: Gauss points per element.

        Returns:
            The view-factor matrix, ``(m, m)``.

        Reference: M. F. Modest, *Radiative Heat Transfer*, 3rd ed., Ch. 4 (diffuse view factors).
        """
        E0 = jnp.asarray(E0)
        E1 = jnp.asarray(E1)
        Nrm = jnp.asarray(Nrm)
        m = E0.shape[0]

        gx, gw = np.polynomial.legendre.leggauss(int(n_quad))  # nodes/weights on [-1, 1]
        s = jnp.asarray((gx + 1.0) * 0.5)  # -> [0, 1]   (n_quad,)
        wq = jnp.asarray(gw * 0.5)  # weights sum to 1 on [0, 1]

        length = jnp.linalg.norm(E1 - E0, axis=-1)  # (m,)
        qp = E0[:, None, :] + s[None, :, None] * (E1 - E0)[:, None, :]  # (m, n_quad, 2)
        qw = wq[None, :] * length[:, None]  # (m, n_quad) -> sums to L_i over the element
        qp = qp.reshape(m * int(n_quad), 2)
        qw = qw.reshape(-1)  # (M,)
        qn = jnp.repeat(Nrm, int(n_quad), axis=0)  # (M, 2) element normal per quad point

        mq = qp.shape[0]
        v = qp[None, :, :] - qp[:, None, :]  # (M, M, 2)
        r = jnp.linalg.norm(v, axis=-1)
        r_safe = r + jnp.eye(mq)
        rh = v / r_safe[..., None]
        cos_i = jnp.maximum(0.0, jnp.sum(qn[:, None, :] * rh, axis=-1))
        cos_j = jnp.maximum(0.0, -jnp.sum(qn[None, :, :] * rh, axis=-1))
        kernel = cos_i * cos_j / (2.0 * r_safe)  # (M, M)

        g = qw[:, None] * qw[None, :] * kernel  # (M, M) quad-pair contributions
        # Block-sum quad pairs back to elements (quads are grouped contiguously per element).
        F = g.reshape(m, int(n_quad), m, int(n_quad)).sum(axis=(1, 3)) / length[:, None]  # (m, m)
        F = F * jnp.asarray(VM) * (1.0 - jnp.eye(m))
        return F

    @staticmethod
    def meridional_quad_points(E0, E1, n_quad: int = 3):
        """Gauss-Legendre quadrature points along each meridional element -> ``(m*n_quad, 2)``.

        The exact points :meth:`get_view_factor_axisymmetric_element` integrates on (grouped
        contiguously per element, so ``reshape(m, n_quad, ...)`` recovers the element blocks). Exposed so
        an occlusion test can be evaluated at the SAME points the kernel uses, rather than once per
        element at its midpoint -- element-level visibility makes a partially-shadowed element
        all-or-nothing, which converges only at O(h).

        Args:
            E0: element start points, ``(m, 2)``.
            E1: element end points, ``(m, 2)``.
            n_quad: Gauss points per element.

        Returns:
            The points, ``(m * n_quad, 2)``.
        """
        E0, E1 = np.asarray(E0), np.asarray(E1)
        gx, _ = np.polynomial.legendre.leggauss(int(n_quad))
        s = (gx + 1.0) * 0.5  # -> [0, 1]
        m = E0.shape[0]
        return (E0[:, None, :] + s[None, :, None] * (E1 - E0)[:, None, :]).reshape(m * int(n_quad), 2)

    @staticmethod
    def get_view_factor_axisymmetric_element(E0, E1, Nrm, VM, n_quad: int = 3, n_phi: int = 16, r_min: float = 0.0):
        r"""Element-based axisymmetric view-factor matrix ``F[i, j]`` for a body of revolution.

        ``r_min`` softens the near-field ``1/R^2`` singularity (``R^2 -> R^2 + r_min^2``); set it to a
        fraction of the element size to keep close/coincident element pairs finite (else they blow up).

        Each element is a meridional segment ``[E0_k, E1_k]`` in the ``(r, z)`` half-plane (a frustum
        ring when revolved), with constant normal ``Nrm_k`` pointing into the enclosure. The exchange
        factor combines **meridional element quadrature** (``n_quad`` Gauss points along each element,
        as in :meth:`get_view_factor_2d_element`) with **azimuthal integration** of the diffuse
        point-to-ring kernel (``n_phi`` samples; the integral is ``(2π/n_phi)·Σ``, *not* a mean):

        .. math::
            F_{ij} = \frac{\sum_{q\in e_i} r_q w_q \big[\sum_{p\in e_j} r_p w_p
                      \,(2\pi/n_\phi)\textstyle\sum_\phi \cos\theta_q \cos\theta_p/(\pi R^2)\big]}
                     {\sum_{q\in e_i} r_q w_q}

        i.e. the source-ring view factor (area-weighted by ``r_p w_p``) averaged over the receiver
        element's rings (weighted by ``r_q w_q``). ``n_quad=1`` recovers the single-point-per-ring kernel.

        ``VM`` is the visibility (occlusion) mask and accepts three shapes:

        * ``(m, m)`` — a single azimuth-blind flag per element pair (the historical behaviour): applied
          as one constant mask *after* the azimuthal sum. This is only exact at ``phi = 0``, i.e. it
          silently assumes that whatever occludes (or doesn't) the same-meridian chord occludes (or
          doesn't) the chord at *every* azimuthal offset — not true in general for a solid of revolution,
          since the true 3-D chord's distance from the axis is strictly smaller than the flat
          ``(r, z)``-plane projection for any nonzero azimuth (it "cuts the corner" toward the axis).
        * ``(m, m, n_phi)`` — per-azimuth visibility per element PAIR, applied **inside** the azimuthal
          sum before it is reduced: occlusion is checked at the same azimuth the exchange is integrated
          over. Correct, but decided once per element (at its midpoint), so a partially-shadowed element
          is all-or-nothing and the shadow boundary is only resolved to O(element size).
        * ``(m*n_quad, m*n_quad, n_phi)`` — per-azimuth visibility at the **quadrature points** (see
          :meth:`meridional_quad_points`). Same as above but resolves the shadow boundary within an
          element, so a partially-shadowed element is partially shadowed. Preferred.

        Args:
            E0: element start points, ``(m, 2)``.
            E1: element end points, ``(m, 2)``.
            Nrm: unit element normals pointing into the enclosure, ``(m, 2)``.
            VM: the visibility mask, in one of the three shapes above.
            n_quad: Gauss points per element.
            n_phi: azimuthal samples.
            r_min: softening of the near-field ``1/R^2`` singularity.

        Returns:
            The view-factor matrix, ``(m, m)``.

        Reference: M. F. Modest, *Radiative Heat Transfer*, 3rd ed., Ch. 4 (bodies of revolution).
        """
        E0 = jnp.asarray(E0)
        E1 = jnp.asarray(E1)
        Nrm = jnp.asarray(Nrm)
        VM = jnp.asarray(VM)
        phi_resolved = VM.ndim == 3
        m = E0.shape[0]
        nq = int(n_quad)

        gx, gw = np.polynomial.legendre.leggauss(nq)
        s = jnp.asarray((gx + 1.0) * 0.5)
        wq = jnp.asarray(gw * 0.5)
        length = jnp.linalg.norm(E1 - E0, axis=-1)  # (m,) meridional length
        qp = (E0[:, None, :] + s[None, :, None] * (E1 - E0)[:, None, :]).reshape(m * nq, 2)  # (M, 2)
        w_merid = (wq[None, :] * length[:, None]).reshape(-1)  # (M,) meridional ds per quad
        qn = jnp.repeat(Nrm, nq, axis=0)  # (M, 2)

        r = qp[:, 0]
        z = qp[:, 1]
        nr = qn[:, 0]
        nz = qn[:, 1]
        phi = jnp.linspace(0.0, 2.0 * jnp.pi, n_phi, endpoint=False)
        dphi = 2.0 * jnp.pi / n_phi

        r_j, z_j, nr_j, nz_j = (a[None, :, None] for a in (r, z, nr, nz))
        phi_m = phi[None, None, :]
        cos_phi, sin_phi = jnp.cos(phi_m), jnp.sin(phi_m)
        if phi_resolved:
            # Occlusion checked AT the azimuth being integrated, not just phi=0. Quadrature-resolved
            # visibility is used as-is; element-level visibility is broadcast up to the quad points.
            vm_full = VM if VM.shape[0] == m * nq else jnp.repeat(jnp.repeat(VM, nq, axis=0), nq, axis=1)

        # The point-to-point kernel is (M, M, n_phi) -- 816 MB at M = 1785, n_phi = 32, which OOMs an
        # 8 GB GPU before the azimuthal sum ever reduces it away. It is only ever needed one receiver
        # row-block at a time (the reduction is over the azimuth and the source), so build it in
        # blocks: same arithmetic per element, memory bounded by `chunk` instead of M. Not bit-identical
        # to the unblocked build -- the azimuthal reduction runs over a differently-shaped array and XLA
        # reassociates it, measured at 3 ULP (see the row-chunking test), which is rounding, not drift.
        M = r.shape[0]
        budget = int(getattr(MeshUtils, "_kernel_block_doubles", 2**24))  # ~16M doubles = 128 MB
        chunk = max(1, min(M, budget // max(M * n_phi, 1)))
        blocks = []
        for a0 in range(0, M, chunk):
            b0 = min(a0 + chunk, M)
            r_i, z_i, nr_i, nz_i = (a[a0:b0, None, None] for a in (r, z, nr, nz))
            dx = r_j * cos_phi - r_i
            dy = r_j * sin_phi
            dz = z_j - z_i
            R2 = dx**2 + dy**2 + dz**2 + r_min**2
            R = jnp.sqrt(R2 + 1e-30)
            cos_i = jnp.maximum(0.0, (nr_i * dx + nz_i * dz) / R)
            cos_j = jnp.maximum(0.0, -(nr_j * cos_phi * dx + nr_j * sin_phi * dy + nz_j * dz) / R)
            kern = cos_i * cos_j / (jnp.pi * R2 + 1e-30)
            if phi_resolved:
                kern = kern * vm_full[a0:b0]
            blocks.append(dphi * jnp.sum(kern, axis=-1))
        ring = blocks[0] if len(blocks) == 1 else jnp.concatenate(blocks, axis=0)  # (M, M)

        # Differential view factor ring_q -> ring_p (source weighted by its ring area r_p * w_p):
        fqq = ring * (r[None, :] * w_merid[None, :])  # (M, M)
        # Aggregate quads -> elements: area-weighted over receiver rings (r_q w_q), summed over source.
        a_q = r * w_merid  # (M,) ring-area weight (2*pi cancels in the ratio)
        num = (a_q[:, None] * fqq).reshape(m, nq, m, nq).sum(axis=(1, 3))  # (m, m)
        a_elem = a_q.reshape(m, nq).sum(axis=1)  # (m,)
        F = num / a_elem[:, None]
        if phi_resolved:
            # Occlusion already applied per-azimuth above. The diagonal is KEPT: unlike a flat 2-D
            # segment (which cannot see itself), a RING sees itself around the azimuth, and on a concave
            # surface that is real exchange -- zeroing it discards energy and is precisely what makes the
            # raw row sums fall short of 1 (confirmed against a 3-D Monte-Carlo ray trace). Its phi = 0
            # term is harmless: the chord degenerates and the cosines vanish.
            pass
        else:
            F = F * VM * (1.0 - jnp.eye(m))
        return F

    @staticmethod
    def precompute_p1_line_geometry(points, elements):
        """Precompute P1 line element geometry (lengths and shape function gradients).

        Args:
            points (ndarray of shape (n_points, 1)): Node coordinates
            elements (ndarray of shape (n_elements, 2)): Line element connectivity (node indices)

        Returns:
            ndarray of shape (n_elements,): length: Length of each line element
            ndarray of shape (n_elements, 2): grad_phi: Gradient of each shape function on each element
                grad_phi[e, i] = d(phi_i)/dx on element e
        """
        n_elements = elements.shape[0]

        # Get coordinates of element vertices
        x0 = points[elements[:, 0], 0]  # First node x-coordinate
        x1 = points[elements[:, 1], 0]  # Second node x-coordinate

        # Compute element lengths
        length = np.abs(x1 - x0)

        # For P1 elements in 1D:
        # phi_0(x) = (x1 - x) / L  =>  d(phi_0)/dx = -1/L
        # phi_1(x) = (x - x0) / L  =>  d(phi_1)/dx = +1/L
        # Note: Sign depends on orientation (x1 > x0 or x1 < x0)

        grad_phi = np.zeros((n_elements, 2))

        # Handle orientation: gradient sign depends on element direction
        dx = x1 - x0
        grad_phi[:, 0] = -1.0 / dx  # d(phi_0)/dx
        grad_phi[:, 1] = 1.0 / dx  # d(phi_1)/dx

        return length, grad_phi

    @staticmethod
    @jax.jit
    def precompute_p1_triangle_geometry(points: jnp.ndarray, triangles: jnp.ndarray):
        """
        points: (N,2)
        triangles: (T,3) int
        Returns:
        area: (T,)
        grad_phi: (T,3,2) where grad_phi[t,a,:] = ∇φ_a on triangle t
        """
        tri = triangles.astype(jnp.int32)
        p0 = points[tri[:, 0], :]  # (T,2)
        p1 = points[tri[:, 1], :]
        p2 = points[tri[:, 2], :]

        x0, y0 = p0[:, 0], p0[:, 1]
        x1, y1 = p1[:, 0], p1[:, 1]
        x2, y2 = p2[:, 0], p2[:, 1]

        # Twice signed area (Jacobian determinant)
        det = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)  # (T,)
        area = 0.5 * jnp.abs(det)  # (T,)
        det_safe = jnp.where(jnp.abs(det) < 1e-12, 1e-12, det)

        # Gradients of barycentric basis functions on a triangle:
        # ∇φ0 = [ (y1 - y2), (x2 - x1) ] / det
        # ∇φ1 = [ (y2 - y0), (x0 - x2) ] / det
        # ∇φ2 = [ (y0 - y1), (x1 - x0) ] / det
        g0 = jnp.stack([(y1 - y2) / det_safe, (x2 - x1) / det_safe], axis=-1)  # (T,2)
        g1 = jnp.stack([(y2 - y0) / det_safe, (x0 - x2) / det_safe], axis=-1)
        g2 = jnp.stack([(y0 - y1) / det_safe, (x1 - x0) / det_safe], axis=-1)

        grad_phi = jnp.stack([g0, g1, g2], axis=1)  # (T,3,2)
        return area, grad_phi
