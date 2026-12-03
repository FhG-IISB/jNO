"""NVIDIA Warp BVH acceleration for jNO's spatial and geometric queries.

Device selection is controlled by ``JNO_WARP_DEVICE`` (``auto`` | ``cpu`` | ``cuda``), defaulting
to the active JAX backend.
"""

from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("WARP_ENABLE_MEMPOOLS_AT_INIT", "0")


def _resolve_device() -> str:
    """Choose Warp device: honour ``JNO_WARP_DEVICE``, else match active JAX backend."""
    pref = os.environ.get("JNO_WARP_DEVICE", "auto").strip().lower()
    if pref in ("cpu", "cuda", "cuda:0"):
        return "cuda:0" if pref == "cuda" else pref
    import warp as wp

    if os.environ.get("JAX_PLATFORMS", "").strip().lower() == "cpu":
        return "cpu"
    try:
        import jax

        if jax.default_backend() == "gpu" and wp.is_cuda_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def _load_kernels():
    """Lazily import Warp kernels once per process."""
    from . import _warp_kernels

    return _warp_kernels


def _pack_exclude(exclude_nodes: Optional[Sequence], n_q: int) -> Tuple[np.ndarray, np.ndarray]:
    if exclude_nodes is None:
        return np.zeros(n_q + 1, dtype=np.int32), np.zeros(0, dtype=np.int32)
    off = np.zeros(n_q + 1, dtype=np.int32)
    chunks = []
    pos = 0
    for i, item in enumerate(exclude_nodes):
        arr = np.asarray(list(item), dtype=np.int32).reshape(-1) if item is not None else np.zeros(0, dtype=np.int32)
        chunks.append(arr)
        pos += arr.size
        off[i + 1] = pos
    ids = np.concatenate(chunks) if pos else np.zeros(0, dtype=np.int32)
    return off, ids


def _build_aabb_bvh(verts_f64: np.ndarray, pad: float, device: str):
    """Build a ``wp.Bvh`` from per-primitive vertex coords ``(N, nv, dim)``."""
    import warp as wp

    dim = verts_f64.shape[2]
    lo = verts_f64.min(axis=1)
    hi = verts_f64.max(axis=1)
    if dim == 2:
        lo = np.column_stack([lo, np.full(len(lo), -1.0)])
        hi = np.column_stack([hi, np.full(len(hi), 1.0)])
    lo32 = (lo - pad).astype(np.float32)
    hi32 = (hi + pad).astype(np.float32)
    lo_wp = wp.array(lo32, dtype=wp.vec3, device=device)
    hi_wp = wp.array(hi32, dtype=wp.vec3, device=device)
    return wp.Bvh(lo_wp, hi_wp)


def project_points_warp(
    query: np.ndarray,
    m_facets: np.ndarray,
    points: np.ndarray,
    secondary_normals: np.ndarray,
    *,
    capture: Optional[float] = None,
    exclude_nodes: Optional[Sequence] = None,
    main_normals: Optional[np.ndarray] = None,
):
    """Drop-in Warp BVH implementation of :func:`jno.utils.solver.contact_search.project_points`."""
    import warp as wp

    from .contact_search import OPEN_GAP
    from .fem_utils import _edge_shape, _tri_shape

    pts = np.asarray(points, dtype=np.float64)
    facets = np.asarray(m_facets, dtype=np.int32)
    dim = int(pts.shape[1])
    if dim not in (2, 3):
        return None
    q = np.asarray(query, dtype=np.float64).reshape(-1, dim)
    n_q = q.shape[0]
    k = int(facets.shape[1])
    if n_q == 0 or facets.shape[0] == 0:
        return (np.zeros((0, k), int), np.zeros((0, k)), np.zeros(0), np.zeros(0, bool))

    nrm_q = np.asarray(secondary_normals, dtype=np.float64).reshape(-1, dim)
    mn = None if main_normals is None else np.asarray(main_normals, dtype=np.float64).reshape(-1, dim)
    if mn is not None and len(mn) != len(facets):
        raise ValueError(f"project_points: main_normals has {len(mn)} rows for {len(facets)} main facets.")

    kernels = _load_kernels()
    device = _resolve_device()

    nv = 2 if dim == 2 else 3
    V = pts[facets[:, :nv]]
    span = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 1.0)
    # Also include query extent for unbounded search so max_r always reaches the mesh
    all_lo = np.minimum(pts.min(axis=0), q.min(axis=0))
    all_hi = np.maximum(pts.max(axis=0), q.max(axis=0))
    full_span = max(float(np.linalg.norm(all_hi - all_lo)), span)
    pad = 1e-5 * full_span + 1e-6
    pad_f32 = float(pad)

    cent = V.mean(axis=1)
    rad = np.linalg.norm(V - cent[:, None, :], axis=2).max(axis=1)
    r0 = max(2.0 * float(rad.mean()), 1e-3 * full_span)
    max_r = 2.0 * full_span + float(rad.max())

    bvh = _build_aabb_bvh(V, pad, device)

    vec_t = wp.vec2d if dim == 2 else wp.vec3d
    q_wp = wp.array(q, dtype=vec_t, device=device)
    nq_wp = wp.array(nrm_q, dtype=vec_t, device=device)
    pts_wp = wp.array(pts, dtype=vec_t, device=device)
    fac_wp = wp.array(facets, dtype=wp.int32, device=device)

    has_mn = 1 if mn is not None else 0
    mn_wp = wp.array(mn if mn is not None else np.zeros((1, dim), dtype=np.float64), dtype=vec_t, device=device)

    has_excl = 1 if exclude_nodes is not None else 0
    excl_off, excl_ids = _pack_exclude(exclude_nodes, n_q)
    excl_off_wp = wp.array(excl_off, dtype=wp.int32, device=device)
    excl_ids_wp = wp.array(excl_ids if excl_ids.size else np.zeros(1, dtype=np.int32), dtype=wp.int32, device=device)

    cap_val = -1.0 if capture is None else float(capture)
    out_idx = wp.zeros(n_q, dtype=wp.int32, device=device)
    out_dist = wp.zeros(n_q, dtype=wp.float64, device=device)
    out_p = wp.zeros(n_q, dtype=vec_t, device=device)
    out_loc = wp.zeros(n_q, dtype=wp.float64 if dim == 2 else wp.vec3d, device=device)
    out_found = wp.zeros(n_q, dtype=wp.int32, device=device)

    kern = kernels.project_2d_kernel if dim == 2 else kernels.project_3d_kernel
    wp.launch(
        kern,
        dim=n_q,
        inputs=[
            bvh.id,
            q_wp,
            nq_wp,
            pts_wp,
            fac_wp,
            k,
            has_mn,
            mn_wp,
            has_excl,
            excl_off_wp,
            excl_ids_wp,
            cap_val,
            r0,
            max_r,
            pad_f32,
            out_idx,
            out_dist,
            out_p,
            out_loc,
            out_found,
        ],
        device=device,
    )

    best_i = out_idx.numpy()
    best_d = out_dist.numpy()
    best_p = out_p.numpy()
    best_loc = out_loc.numpy()
    found = out_found.numpy() > 0

    active = found & (best_d <= (np.inf if capture is None else float(capture)))
    best_i = np.where(active, best_i, 0)
    ids = facets[best_i].astype(int)
    w = _edge_shape(best_loc, k) if dim == 2 else _tri_shape(best_loc, k)
    g0 = np.einsum("qd,qd->q", nrm_q, best_p - q)
    w = np.where(active[:, None], w, 0.0)
    g0 = np.where(active, g0, OPEN_GAP)
    return ids, w, g0, active


def locate_in_cells_warp(
    src_pts: np.ndarray,
    src_cells: np.ndarray,
    qpts: np.ndarray,
    *,
    tol: float,
):
    """Warp BVH point-in-cell locator for 2-D triangles and 3-D tetrahedra.

    Returns ``(cell_idx, weights, ref, inside)`` matching :func:`fem_adapt._locate_in_cells`,
    or ``None`` if the cell family is not simplicial 2-D/3-D.
    """
    import warp as wp

    pts = np.asarray(src_pts, dtype=np.float64)
    cells = np.asarray(src_cells, dtype=np.int32)
    q = np.asarray(qpts, dtype=np.float64)
    dim = int(pts.shape[1])
    n_local = int(cells.shape[1])
    if (dim == 2 and n_local != 3) or (dim == 3 and n_local != 4) or dim not in (2, 3):
        return None
    if len(q) == 0 or len(cells) == 0:
        return None

    kernels = _load_kernels()
    device = _resolve_device()

    V = pts[cells]  # (C, dim+1, dim)
    lo = V.min(axis=1)
    hi = V.max(axis=1)
    max_cell_diam = float(np.linalg.norm(hi - lo, axis=1).max())
    span = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 1.0)
    pad = float(tol) * max_cell_diam + 1e-5 * span + 1e-6

    bvh = _build_aabb_bvh(V, pad, device)

    vec_t = wp.vec2d if dim == 2 else wp.vec3d
    w_t = wp.vec3d if dim == 2 else wp.vec4d
    pts_wp = wp.array(pts, dtype=vec_t, device=device)
    cells_wp = wp.array(cells, dtype=wp.int32, device=device)
    q_wp = wp.array(q, dtype=vec_t, device=device)

    n_q = len(q)
    out_cell = wp.zeros(n_q, dtype=wp.int32, device=device)
    out_w = wp.zeros(n_q, dtype=w_t, device=device)
    out_in = wp.zeros(n_q, dtype=wp.int32, device=device)

    kern = kernels.locate_tri_2d_kernel if dim == 2 else kernels.locate_tet_3d_kernel
    wp.launch(
        kern,
        dim=n_q,
        inputs=[bvh.id, pts_wp, cells_wp, q_wp, float(tol), float(pad), out_cell, out_w, out_in],
        device=device,
    )

    chosen = out_cell.numpy().astype(np.int64)
    lam = out_w.numpy()
    inside = out_in.numpy() > 0

    # For exterior points (missed all AABBs or fell outside every hit), return raw inside=False
    # so caller can resolve only the exterior subset via its nearest-cell fallback.
    return chosen, lam, lam[:, 1:], inside


def visibility_raytrace_2d_warp(boundary_points: np.ndarray, boundary_edges: np.ndarray) -> np.ndarray:
    """Warp BVH-accelerated exact 2-D segment-edge visibility matrix."""
    import warp as wp

    P = np.asarray(boundary_points, dtype=np.float64)
    edges = np.asarray(boundary_edges, dtype=np.int32)
    n_bnd = P.shape[0]
    n_edges = edges.shape[0]
    if n_bnd == 0:
        return np.zeros((0, 0), dtype=np.float32)
    if n_edges == 0:
        vm = np.ones((n_bnd, n_bnd), dtype=np.float32)
        np.fill_diagonal(vm, 0.0)
        return vm

    kernels = _load_kernels()
    device = _resolve_device()

    E_verts = P[edges]  # (E, 2, 2)
    span = max(float(np.linalg.norm(P.max(axis=0) - P.min(axis=0))), 1.0)
    pad = 1e-5 * span + 1e-6

    bvh = _build_aabb_bvh(E_verts, pad, device)
    pts_wp = wp.array(P, dtype=wp.vec2d, device=device)
    edges_wp = wp.array(edges, dtype=wp.int32, device=device)
    vm_wp = wp.zeros((n_bnd, n_bnd), dtype=wp.float32, device=device)

    wp.launch(
        kernels.visibility_2d_kernel,
        dim=(n_bnd, n_bnd),
        inputs=[bvh.id, pts_wp, edges_wp, float(pad), vm_wp],
        device=device,
    )
    return vm_wp.numpy()


def closest_facets_warp(query: np.ndarray, simp_facets: np.ndarray, points: np.ndarray):
    """Unbounded closest-point projection onto 2-D segments or 3-D triangles.

    Returns ``(facet_idx, lam, t_param)`` matching :func:`jno._coupling.transfer._stencil`,
    or ``None`` if unsupported dimension/facet shape.
    """
    import warp as wp

    pts = np.asarray(points, dtype=np.float64)
    facets = np.asarray(simp_facets, dtype=np.int32)
    q = np.asarray(query, dtype=np.float64)
    if pts.ndim != 2 or facets.ndim != 2 or q.ndim != 2:
        return None
    dim = int(pts.shape[1])
    nv = int(facets.shape[1])
    if dim not in (2, 3) or nv != dim:
        return None
    n_q = q.shape[0]
    if n_q == 0 or facets.shape[0] == 0:
        return None

    kernels = _load_kernels()
    device = _resolve_device()

    V = pts[facets]
    all_lo = np.minimum(pts.min(axis=0), q.min(axis=0))
    all_hi = np.maximum(pts.max(axis=0), q.max(axis=0))
    full_span = max(float(np.linalg.norm(all_hi - all_lo)), 1.0)
    pad = 1e-5 * full_span + 1e-6

    cent = V.mean(axis=1)
    rad = np.linalg.norm(V - cent[:, None, :], axis=2).max(axis=1)
    r0 = max(2.0 * float(rad.mean()), 1e-3 * full_span)
    max_r = 2.0 * full_span + float(rad.max())

    bvh = _build_aabb_bvh(V, pad, device)

    vec_t = wp.vec2d if dim == 2 else wp.vec3d
    q_wp = wp.array(q, dtype=vec_t, device=device)
    nq_wp = wp.zeros(n_q, dtype=vec_t, device=device)
    pts_wp = wp.array(pts, dtype=vec_t, device=device)
    fac_wp = wp.array(facets, dtype=wp.int32, device=device)
    mn_wp = wp.zeros(1, dtype=vec_t, device=device)
    excl_off_wp = wp.zeros(n_q + 1, dtype=wp.int32, device=device)
    excl_ids_wp = wp.zeros(1, dtype=wp.int32, device=device)

    out_idx = wp.zeros(n_q, dtype=wp.int32, device=device)
    out_dist = wp.zeros(n_q, dtype=wp.float64, device=device)
    out_p = wp.zeros(n_q, dtype=vec_t, device=device)
    out_loc = wp.zeros(n_q, dtype=wp.float64 if dim == 2 else wp.vec3d, device=device)
    out_found = wp.zeros(n_q, dtype=wp.int32, device=device)

    kern = kernels.project_2d_kernel if dim == 2 else kernels.project_3d_kernel
    wp.launch(
        kern,
        dim=n_q,
        inputs=[
            bvh.id,
            q_wp,
            nq_wp,
            pts_wp,
            fac_wp,
            nv,
            0,
            mn_wp,
            0,
            excl_off_wp,
            excl_ids_wp,
            -1.0,
            r0,
            max_r,
            float(pad),
            out_idx,
            out_dist,
            out_p,
            out_loc,
            out_found,
        ],
        device=device,
    )
    facet = out_idx.numpy().astype(np.int64)
    loc = out_loc.numpy()
    if dim == 2:
        lam = np.stack([1.0 - loc, loc], axis=-1)
        return facet, lam, loc
    return facet, loc, None


def locate_in_tensor_cells_warp(
    src_pts: np.ndarray,
    cells_b: np.ndarray,
    qpts: np.ndarray,
    *,
    tol: float,
    cell: str,
    iters: int = 12,
):
    """Warp BVH + in-register Newton locator for quadrilateral (2-D) and hexahedral (3-D) meshes."""
    import warp as wp

    pts = np.asarray(src_pts, dtype=np.float64)
    cb = np.asarray(cells_b, dtype=np.int32)
    q = np.asarray(qpts, dtype=np.float64)
    dim = int(pts.shape[1])
    if (cell == "quadrilateral" and (dim != 2 or cb.shape[1] != 4)) or (
        cell == "hexahedron" and (dim != 3 or cb.shape[1] != 8)
    ):
        return None
    if cell not in ("quadrilateral", "hexahedron") or len(q) == 0 or len(cb) == 0:
        return None

    kernels = _load_kernels()
    device = _resolve_device()

    V = pts[cb]
    lo = V.min(axis=1)
    hi = V.max(axis=1)
    max_cell_diam = float(np.linalg.norm(hi - lo, axis=1).max())
    span = max(float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))), 1.0)
    pad = float(tol) * max_cell_diam + 1e-5 * span + 1e-6

    bvh = _build_aabb_bvh(V, pad, device)

    vec_t = wp.vec2d if dim == 2 else wp.vec3d
    n_local = 4 if dim == 2 else 8
    n_q = len(q)

    pts_wp = wp.array(pts, dtype=vec_t, device=device)
    cb_wp = wp.array(cb, dtype=wp.int32, device=device)
    q_wp = wp.array(q, dtype=vec_t, device=device)

    out_cell = wp.zeros(n_q, dtype=wp.int32, device=device)
    out_w = wp.zeros((n_q, n_local), dtype=wp.float64, device=device)
    out_xi = wp.zeros(n_q, dtype=vec_t, device=device)
    out_in = wp.zeros(n_q, dtype=wp.int32, device=device)

    kern = kernels.locate_quad_2d_kernel if dim == 2 else kernels.locate_hex_3d_kernel
    wp.launch(
        kern,
        dim=n_q,
        inputs=[bvh.id, pts_wp, cb_wp, q_wp, float(tol), float(pad), int(iters), out_cell, out_w, out_xi, out_in],
        device=device,
    )
    chosen = out_cell.numpy().astype(np.int64)
    weights = out_w.numpy()
    ref = out_xi.numpy()
    inside = out_in.numpy() > 0
    return chosen, weights, ref, inside


def variable_radius_pairs_2d_warp(pts: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """All pairs ``(i, j)`` with ``i < j`` and ``||pts[i] - pts[j]|| <= radii[i] + radii[j]``."""
    import warp as wp

    X = np.asarray(pts, dtype=np.float64)
    R = np.broadcast_to(np.asarray(radii, dtype=np.float64).reshape(-1), (len(X),)).copy()
    n = len(X)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)

    kernels = _load_kernels()
    device = _resolve_device()

    span = max(float(np.linalg.norm(X.max(axis=0) - X.min(axis=0))), 1.0)
    pad = 1e-5 * span + 1e-6

    lo = np.column_stack([X[:, 0] - R - pad, X[:, 1] - R - pad, np.full(n, -1.0)]).astype(np.float32)
    hi = np.column_stack([X[:, 0] + R + pad, X[:, 1] + R + pad, np.full(n, 1.0)]).astype(np.float32)
    bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=device), wp.array(hi, dtype=wp.vec3, device=device))

    pts_wp = wp.array(X, dtype=wp.vec2d, device=device)
    rad_wp = wp.array(R, dtype=wp.float64, device=device)
    counts_wp = wp.zeros(n, dtype=wp.int32, device=device)

    wp.launch(
        kernels.close_pairs_2d_count_kernel,
        dim=n,
        inputs=[bvh.id, pts_wp, rad_wp, float(pad), counts_wp],
        device=device,
    )
    counts = counts_wp.numpy()
    total = int(counts.sum())
    if total == 0:
        return np.zeros((0, 2), dtype=np.int64)

    offsets = np.zeros(n, dtype=np.int32)
    offsets[1:] = np.cumsum(counts[:-1])
    off_wp = wp.array(offsets, dtype=wp.int32, device=device)
    pairs_wp = wp.zeros((total, 2), dtype=wp.int32, device=device)

    wp.launch(
        kernels.close_pairs_2d_fill_kernel,
        dim=n,
        inputs=[bvh.id, pts_wp, rad_wp, float(pad), off_wp, pairs_wp],
        device=device,
    )
    pairs = pairs_wp.numpy().astype(np.int64)
    if len(pairs) > 1:
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return pairs


def variable_radius_pairs_3d_warp(pts: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """All 3-D pairs ``(i, j)`` with ``i < j`` and ``||pts[i] - pts[j]|| <= radii[i] + radii[j]``.

    Uses padded ``float32`` BVH AABBs strictly for broad-phase pruning; the distance cutoff is
    evaluated in exact ``float64``.
    """
    import warp as wp

    X = np.asarray(pts, dtype=np.float64)
    R = np.broadcast_to(np.asarray(radii, dtype=np.float64).reshape(-1), (len(X),)).copy()
    n = len(X)
    if n < 2:
        return np.zeros((0, 2), dtype=np.int64)

    kernels = _load_kernels()
    device = _resolve_device()

    span = max(float(np.linalg.norm(X.max(axis=0) - X.min(axis=0))), 1.0)
    pad = 1e-5 * span + 1e-6

    lo = (X - R[:, None] - pad).astype(np.float32)
    hi = (X + R[:, None] + pad).astype(np.float32)
    bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=device), wp.array(hi, dtype=wp.vec3, device=device))

    pts_wp = wp.array(X, dtype=wp.vec3d, device=device)
    rad_wp = wp.array(R, dtype=wp.float64, device=device)
    counts_wp = wp.zeros(n, dtype=wp.int32, device=device)

    wp.launch(
        kernels.close_pairs_3d_count_kernel,
        dim=n,
        inputs=[bvh.id, pts_wp, rad_wp, float(pad), counts_wp],
        device=device,
    )
    counts = counts_wp.numpy()
    total = int(counts.sum())
    if total == 0:
        return np.zeros((0, 2), dtype=np.int64)

    offsets = np.zeros(n, dtype=np.int32)
    offsets[1:] = np.cumsum(counts[:-1])
    off_wp = wp.array(offsets, dtype=wp.int32, device=device)
    pairs_wp = wp.zeros((total, 2), dtype=wp.int32, device=device)

    wp.launch(
        kernels.close_pairs_3d_fill_kernel,
        dim=n,
        inputs=[bvh.id, pts_wp, rad_wp, float(pad), off_wp, pairs_wp],
        device=device,
    )
    pairs = pairs_wp.numpy().astype(np.int64)
    if len(pairs) > 1:
        pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    return pairs


def peec_near_block_warp(
    cen: np.ndarray,
    rad: float,
    P3: np.ndarray,
    M3: np.ndarray,
    g,
    mu_scale,
):
    """Warp pair discovery + fused ``q x q`` filament quadrature for :func:`peec.near_block`.

    Returns ``(rows, cols, vals)`` where ``vals`` may be ``None`` if ``g`` is a non-standard
    callable (in which case the caller still gets Warp's fast ``(rows, cols)`` pair list).
    """
    import warp as wp

    ne = int(cen.shape[0])
    if ne < 2:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    pairs = variable_radius_pairs_3d_warp(cen, np.full(ne, 0.5 * float(rad), dtype=np.float64))
    if len(pairs) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    kernels = _load_kernels()
    device = _resolve_device()
    q_pts = int(P3.shape[1])
    mu_arr = np.asarray(mu_scale)

    def _run_inv_r(c_est: float):
        p3_wp = wp.array(np.ascontiguousarray(P3, dtype=np.float64), dtype=wp.vec3d, device=device)
        m3_wp = wp.array(np.ascontiguousarray(M3, dtype=np.float64), dtype=wp.vec3d, device=device)
        pairs_wp = wp.array(np.ascontiguousarray(pairs, dtype=np.int32), dtype=wp.int32, device=device)
        out_wp = wp.zeros(len(pairs), dtype=wp.float64, device=device)
        wp.launch(
            kernels.peec_near_1_over_r_kernel,
            dim=len(pairs),
            inputs=[p3_wp, m3_wp, pairs_wp, q_pts, float(mu_arr) * c_est, out_wp],
            device=device,
        )
        return pairs[:, 0], pairs[:, 1], out_wp.numpy()

    def _run_helmholtz(c_est: complex, alpha: complex):
        tot_scale = complex(mu_arr) * complex(c_est)
        p3_wp = wp.array(np.ascontiguousarray(P3, dtype=np.float64), dtype=wp.vec3d, device=device)
        m3_wp = wp.array(np.ascontiguousarray(M3, dtype=np.float64), dtype=wp.vec3d, device=device)
        pairs_wp = wp.array(np.ascontiguousarray(pairs, dtype=np.int32), dtype=wp.int32, device=device)
        out_re = wp.zeros(len(pairs), dtype=wp.float64, device=device)
        out_im = wp.zeros(len(pairs), dtype=wp.float64, device=device)
        wp.launch(
            kernels.peec_near_helmholtz_kernel,
            dim=len(pairs),
            inputs=[
                p3_wp,
                m3_wp,
                pairs_wp,
                q_pts,
                float(alpha.real),
                float(alpha.imag),
                float(tot_scale.real),
                float(tot_scale.imag),
                out_re,
                out_im,
            ],
            device=device,
        )
        return pairs[:, 0], pairs[:, 1], out_re.numpy() + 1j * out_im.numpy()

    # Prefer an explicit kernel tag when provided (no probing); otherwise probe untagged callables.
    spec = getattr(g, "_warp_kernel", None)
    if spec is not None:
        if spec[0] == "inv_r" and not np.iscomplexobj(mu_arr):
            return _run_inv_r(float(spec[1]))
        if spec[0] == "helmholtz":
            return _run_helmholtz(complex(spec[1]), complex(spec[2]))

    r_probe = np.array([0.37, 0.73, 1.0, 1.61, 2.29], dtype=np.float64) * max(float(rad), 1e-12)
    try:
        vals = np.asarray(g(r_probe))
    except Exception:
        vals = None

    if vals is not None and vals.shape == r_probe.shape and np.all(np.isfinite(vals)):
        is_cplx = np.iscomplexobj(vals) or np.iscomplexobj(mu_arr)
        if not is_cplx:
            c_est = float(vals[2] * r_probe[2])
            if np.isfinite(c_est) and np.allclose(vals, c_est / r_probe, rtol=1e-13, atol=0.0):
                return _run_inv_r(c_est)
        else:
            prod = vals.astype(np.complex128) * r_probe
            if np.all(np.abs(prod) > 0.0):
                alpha = np.log(prod[3] / prod[1]) / (r_probe[3] - r_probe[1])
                c_est = prod[2] * np.exp(-alpha * r_probe[2])
                if np.allclose(vals, c_est * np.exp(alpha * r_probe) / r_probe, rtol=1e-12, atol=0.0):
                    return _run_helmholtz(c_est, alpha)

    from ..logger import get_logger

    get_logger(__name__).debug("peec.near_block: custom kernel g(r) uses Warp BVH pairs with chunked NumPy quadrature.")
    return pairs[:, 0], pairs[:, 1], None


def _get_sdf_warp_array(sdf_obj, device: str):
    import warp as wp

    cached = getattr(sdf_obj, "_warp_sdf_cache", None)
    if cached is not None and cached[0] == device:
        return cached[1]
    arr = wp.array(np.ascontiguousarray(sdf_obj.sdf, dtype=np.float64), dtype=wp.float64, device=device)
    sdf_obj._warp_sdf_cache = (device, arr)
    return arr


def chord_blocked_warp(sdf_obj, ri, zi, rj, zj, cphi, sphi, depth: float, max_iter: int = 160) -> np.ndarray:
    """Fused Warp sphere-trace + grazing dense scan for :func:`enclosure._chord_blocked`."""
    import warp as wp

    ri_b, zi_b, rj_b, zj_b, cp_b, sp_b = np.broadcast_arrays(ri, zi, rj, zj, cphi, sphi)
    orig_shape = ri_b.shape
    n = ri_b.size
    if n == 0:
        return np.zeros(orig_shape, dtype=bool)

    kernels = _load_kernels()
    device = _resolve_device()
    sdf_wp = _get_sdf_warp_array(sdf_obj, device)

    def _flat(a):
        return wp.array(np.ascontiguousarray(a, dtype=np.float64).reshape(-1), dtype=wp.float64, device=device)

    out_wp = wp.zeros(n, dtype=wp.uint8, device=device)
    wp.launch(
        kernels.chord_blocked_1d_kernel,
        dim=n,
        inputs=[
            sdf_wp,
            int(sdf_obj.nr),
            int(sdf_obj.nz),
            float(sdf_obj.r0),
            float(sdf_obj.z0),
            float(sdf_obj.cell),
            float(depth),
            int(max_iter),
            _flat(ri_b),
            _flat(zi_b),
            _flat(rj_b),
            _flat(zj_b),
            _flat(cp_b),
            _flat(sp_b),
            out_wp,
        ],
        device=device,
    )
    return (out_wp.numpy() > 0).reshape(orig_shape)


def solid_polygon_visibility_3d_warp(sdf_obj, r: np.ndarray, z: np.ndarray, phi: np.ndarray, depth: float) -> np.ndarray:
    """3-D axisymmetric visibility tensor ``(M, M, n_phi)`` in one Warp grid launch."""
    import warp as wp

    M = len(r)
    n_phi = len(phi)
    vis = np.ones((M, M, n_phi), dtype=bool)
    if M == 0 or n_phi == 0:
        return vis

    half = [k for k in range(n_phi) if phi[k] <= np.pi + 1e-12]
    if not half:
        return vis

    kernels = _load_kernels()
    device = _resolve_device()
    sdf_wp = _get_sdf_warp_array(sdf_obj, device)

    r_wp = wp.array(np.ascontiguousarray(r, dtype=np.float64), dtype=wp.float64, device=device)
    z_wp = wp.array(np.ascontiguousarray(z, dtype=np.float64), dtype=wp.float64, device=device)
    half_phi = phi[np.asarray(half, dtype=int)]
    cp_wp = wp.array(np.ascontiguousarray(np.cos(half_phi), dtype=np.float64), dtype=wp.float64, device=device)
    sp_wp = wp.array(np.ascontiguousarray(np.sin(half_phi), dtype=np.float64), dtype=wp.float64, device=device)

    # Chunk azimuths if M*M*len(half) > 64M entries to keep device allocation small
    max_k_chunk = max(1, (64 * 1024 * 1024) // max(M * M, 1))
    for k0 in range(0, len(half), max_k_chunk):
        sub_half = half[k0 : k0 + max_k_chunk]
        nk = len(sub_half)
        cp_sub = (
            wp.array(
                np.ascontiguousarray(np.cos(phi[np.asarray(sub_half, dtype=int)]), dtype=np.float64),
                dtype=wp.float64,
                device=device,
            )
            if nk != len(half)
            else cp_wp
        )
        sp_sub = (
            wp.array(
                np.ascontiguousarray(np.sin(phi[np.asarray(sub_half, dtype=int)]), dtype=np.float64),
                dtype=wp.float64,
                device=device,
            )
            if nk != len(half)
            else sp_wp
        )
        out_wp = wp.zeros((M, M, nk), dtype=wp.uint8, device=device)
        wp.launch(
            kernels.visibility_3d_grid_kernel,
            dim=(M, M, nk),
            inputs=[
                sdf_wp,
                int(sdf_obj.nr),
                int(sdf_obj.nz),
                float(sdf_obj.r0),
                float(sdf_obj.z0),
                float(sdf_obj.cell),
                float(depth),
                160,
                r_wp,
                z_wp,
                cp_sub,
                sp_sub,
                out_wp,
            ],
            device=device,
        )
        v_sub = out_wp.numpy() > 0
        for idx_local, k in enumerate(sub_half):
            vk = v_sub[:, :, idx_local]
            vis[:, :, k] = vk
            vis[:, :, (n_phi - k) % n_phi] = vk

    return vis


def _extract_polygon_rings(geom):
    """Return ``(seg_a, seg_b)`` ``(E, 2)`` of all boundary rings of a polygonal Shapely geometry,
    or ``None`` if non-polygonal components are present."""
    if geom is None or geom.is_empty:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    gtype = geom.geom_type
    if gtype == "Polygon":
        chunks_a, chunks_b = [], []
        ext = np.asarray(geom.exterior.coords, dtype=np.float64)[:, :2]
        if len(ext) >= 2:
            chunks_a.append(ext[:-1])
            chunks_b.append(ext[1:])
        for ring in geom.interiors:
            rc = np.asarray(ring.coords, dtype=np.float64)[:, :2]
            if len(rc) >= 2:
                chunks_a.append(rc[:-1])
                chunks_b.append(rc[1:])
        if not chunks_a:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
        return np.vstack(chunks_a), np.vstack(chunks_b)
    if hasattr(geom, "geoms"):
        chunks_a, chunks_b = [], []
        for sub in geom.geoms:
            if sub.is_empty:
                continue
            got = _extract_polygon_rings(sub)
            if got is None:
                return None
            if len(got[0]):
                chunks_a.append(got[0])
                chunks_b.append(got[1])
        if not chunks_a:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
        return np.vstack(chunks_a), np.vstack(chunks_b)
    return None


def solid_polygon_visibility_2d_warp(union, P: np.ndarray, tol: float):
    """Warp BVH 2-D solid-polygon visibility matrix matching :func:`enclosure._solid_polygon_visibility`."""
    import warp as wp

    pts = np.asarray(P, dtype=np.float64)
    m = len(pts)
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64)
    rings = _extract_polygon_rings(union)
    if rings is None:
        return None
    seg_a, seg_b = rings
    if len(seg_a) == 0:
        return 1.0 - np.eye(m, dtype=np.float64)

    seg_len = np.linalg.norm(seg_b - seg_a, axis=1)
    keep = seg_len > 1e-15
    seg_a = np.ascontiguousarray(seg_a[keep], dtype=np.float64)
    seg_b = np.ascontiguousarray(seg_b[keep], dtype=np.float64)
    if len(seg_a) == 0:
        return 1.0 - np.eye(m, dtype=np.float64)

    kernels = _load_kernels()
    device = _resolve_device()

    all_pts = np.vstack([pts, seg_a, seg_b])
    lo_all = all_pts.min(axis=0)
    hi_all = all_pts.max(axis=0)
    span = max(float(np.linalg.norm(hi_all - lo_all)), 1.0)
    pad = 1e-5 * span + 1e-6
    on_tol = 1e-11 * span
    max_x_dir_f32 = float((hi_all[0] - lo_all[0]) + 2.0 * span)

    verts = np.stack([seg_a, seg_b], axis=1)
    bvh = _build_aabb_bvh(verts, pad, device)

    sa_wp = wp.array(seg_a, dtype=wp.vec2d, device=device)
    sb_wp = wp.array(seg_b, dtype=wp.vec2d, device=device)
    pts_wp = wp.array(np.ascontiguousarray(pts, dtype=np.float64), dtype=wp.vec2d, device=device)
    pin_wp = wp.zeros(m, dtype=wp.int32, device=device)

    wp.launch(
        kernels.points_in_closed_poly_kernel,
        dim=m,
        inputs=[bvh.id, sa_wp, sb_wp, pts_wp, max_x_dir_f32, float(pad), float(on_tol), pin_wp],
        device=device,
    )

    vm_wp = wp.zeros((m, m), dtype=wp.float64, device=device)
    wp.launch(
        kernels.solid_poly_vis_2d_kernel,
        dim=(m, m),
        inputs=[
            bvh.id,
            sa_wp,
            sb_wp,
            pts_wp,
            pin_wp,
            float(tol),
            max_x_dir_f32,
            float(pad),
            float(on_tol),
            vm_wp,
        ],
        device=device,
    )
    vm = vm_wp.numpy()

    # Rare overflow fallback (>30 boundary crossings on a single chord)
    if np.any(vm < 0.0):
        from shapely.geometry import LineString
        from shapely.prepared import prep

        prepared = prep(union)
        ii, jj = np.where(np.triu(vm < 0.0, k=1))
        for i, j in zip(ii, jj):
            seg = LineString((pts[i], pts[j]))
            vis = 1.0
            if prepared.intersects(seg) and float(getattr(seg.intersection(union), "length", 0.0)) > tol:
                vis = 0.0
            vm[i, j] = vm[j, i] = vis

    return vm


def mortar_rows_3d_warp(
    s_facets: np.ndarray,
    m_facets: np.ndarray,
    xy: np.ndarray,
    s_local: np.ndarray,
    m_local: np.ndarray,
    n_s_nodes: int,
    n_m_nodes: int,
    bary_q: np.ndarray,
    w_q: np.ndarray,
    dual: np.ndarray,
    *,
    span: float,
    area_tol: float,
    P3: Optional[np.ndarray] = None,
):
    """Warp BVH + Sutherland-Hodgman surface clipping & quadrature for :func:`fem_utils._mortar_rows_3d`.

    Returns ``(diag, cross)`` or ``None`` if ``ks``/``km`` are outside ``(3, 6)``.
    """
    import warp as wp

    ks = int(s_facets.shape[1])
    km = int(m_facets.shape[1])
    if ks not in (3, 6) or km not in (3, 6):
        return None
    n_s_fac = int(s_facets.shape[0])
    n_m_fac = int(m_facets.shape[0])
    if n_s_fac == 0 or n_m_fac == 0:
        return np.zeros(n_s_nodes, dtype=np.float64), np.zeros((n_s_nodes, n_m_nodes), dtype=np.float64)

    kernels = _load_kernels()
    device = _resolve_device()
    pad = 1e-5 * max(float(span), 1.0) + 1e-6

    counts_wp = wp.zeros(n_s_fac, dtype=wp.int32, device=device)
    covered_wp = wp.zeros(n_s_fac, dtype=wp.float64, device=device)

    if P3 is None:
        sv_all = np.ascontiguousarray(xy[s_facets[:, :3]], dtype=np.float64)
        mv_all = np.ascontiguousarray(xy[m_facets[:, :3]], dtype=np.float64)
        area_e = 0.5 * np.abs(
            (sv_all[:, 0, 0] * sv_all[:, 1, 1] - sv_all[:, 1, 0] * sv_all[:, 0, 1])
            + (sv_all[:, 1, 0] * sv_all[:, 2, 1] - sv_all[:, 2, 0] * sv_all[:, 1, 1])
            + (sv_all[:, 2, 0] * sv_all[:, 0, 1] - sv_all[:, 0, 0] * sv_all[:, 2, 1])
        )
        valid_e = (area_e > area_tol).astype(np.int32)
        m_lo = np.ascontiguousarray(mv_all.min(axis=1), dtype=np.float64)
        m_hi = np.ascontiguousarray(mv_all.max(axis=1), dtype=np.float64)

        bvh = _build_aabb_bvh(mv_all, pad, device)
        sv_wp = wp.array(sv_all, dtype=wp.vec2d, device=device)
        val_wp = wp.array(valid_e, dtype=wp.int32, device=device)
        mv_wp = wp.array(mv_all, dtype=wp.vec2d, device=device)
        mlo_wp = wp.array(m_lo, dtype=wp.vec2d, device=device)
        mhi_wp = wp.array(m_hi, dtype=wp.vec2d, device=device)

        wp.launch(
            kernels.mortar_3d_count_planar_kernel,
            dim=n_s_fac,
            inputs=[bvh.id, sv_wp, val_wp, mv_wp, mlo_wp, mhi_wp, float(area_tol), float(pad), covered_wp, counts_wp],
            device=device,
        )
        covered = covered_wp.numpy()
        counts = counts_wp.numpy()

        bad = np.flatnonzero((valid_e > 0) & (np.abs(covered - area_e) > 1.0e-8 * area_e))
        if bad.size:
            e0 = int(bad[0])
            raise ValueError(
                f"Mortar segmentation covered {covered[e0]:.6g} of a secondary facet of area {area_e[e0]:.6g}. "
                "The main face contains the secondary face's vertices, so this is a HOLE in the main "
                "face -- its triangles do not tile it. Check the main tag selects a connected set "
                "of whole boundary facets."
            )

        total_pairs = int(counts.sum())
        if total_pairs == 0:
            return np.zeros(n_s_nodes, dtype=np.float64), np.zeros((n_s_nodes, n_m_nodes), dtype=np.float64)

        offsets = np.zeros(n_s_fac, dtype=np.int32)
        offsets[1:] = np.cumsum(counts[:-1])
        off_wp = wp.array(offsets, dtype=wp.int32, device=device)
        pairs_wp = wp.zeros((total_pairs, 2), dtype=wp.int32, device=device)

        wp.launch(
            kernels.mortar_3d_fill_planar_kernel,
            dim=n_s_fac,
            inputs=[bvh.id, sv_wp, val_wp, mv_wp, mlo_wp, mhi_wp, float(area_tol), float(pad), off_wp, pairs_wp],
            device=device,
        )
        dummy_3d = wp.zeros(1, dtype=wp.vec3d, device=device)
        dummy_v3 = wp.zeros((1, 3), dtype=wp.vec3d, device=device)
        mode_curved = 0
        s_org_wp = s_t1_wp = s_t2_wp = dummy_3d
        mv3_wp = dummy_v3
    else:
        V3 = np.ascontiguousarray(P3[s_facets[:, :3]], dtype=np.float64)
        e1 = V3[:, 1] - V3[:, 0]
        e2 = V3[:, 2] - V3[:, 0]
        nrm = np.cross(e1, e2)
        n2 = np.linalg.norm(nrm, axis=1)
        valid_mask = (0.5 * n2) > area_tol
        valid_e = valid_mask.astype(np.int32)

        e1_len = np.where(valid_mask, np.linalg.norm(e1, axis=1), 1.0)
        n2_safe = np.where(valid_mask, n2, 1.0)
        t1 = e1 / e1_len[:, None]
        t2 = np.cross(nrm / n2_safe[:, None], t1)
        org = np.ascontiguousarray(V3[:, 0], dtype=np.float64)
        dV = V3 - org[:, None, :]
        sv_all = np.ascontiguousarray(
            np.stack([np.einsum("efd,ed->ef", dV, t1), np.einsum("efd,ed->ef", dV, t2)], axis=-1),
            dtype=np.float64,
        )
        area_e = 0.5 * np.abs(
            (sv_all[:, 0, 0] * sv_all[:, 1, 1] - sv_all[:, 1, 0] * sv_all[:, 0, 1])
            + (sv_all[:, 1, 0] * sv_all[:, 2, 1] - sv_all[:, 2, 0] * sv_all[:, 1, 1])
            + (sv_all[:, 2, 0] * sv_all[:, 0, 1] - sv_all[:, 0, 0] * sv_all[:, 2, 1])
        )

        m_v3 = np.ascontiguousarray(P3[m_facets[:, :3]], dtype=np.float64)
        m_cent = np.ascontiguousarray(m_v3.mean(axis=1), dtype=np.float64)
        m_rad = np.linalg.norm(m_v3 - m_cent[:, None, :], axis=2).max(axis=1)
        m_reach = float(m_rad.max())

        s_cent = np.ascontiguousarray(V3.mean(axis=1), dtype=np.float64)
        s_rad = np.ascontiguousarray(
            np.linalg.norm(V3 - s_cent[:, None, :], axis=2).max(axis=1) + m_reach + 1e-9 * max(float(span), 1.0),
            dtype=np.float64,
        )

        lo_c = (m_cent - pad).astype(np.float32)
        hi_c = (m_cent + pad).astype(np.float32)
        bvh = wp.Bvh(wp.array(lo_c, dtype=wp.vec3, device=device), wp.array(hi_c, dtype=wp.vec3, device=device))

        sv_wp = wp.array(sv_all, dtype=wp.vec2d, device=device)
        val_wp = wp.array(valid_e, dtype=wp.int32, device=device)
        s_org_wp = wp.array(org, dtype=wp.vec3d, device=device)
        s_t1_wp = wp.array(np.ascontiguousarray(t1, dtype=np.float64), dtype=wp.vec3d, device=device)
        s_t2_wp = wp.array(np.ascontiguousarray(t2, dtype=np.float64), dtype=wp.vec3d, device=device)
        s_cent_wp = wp.array(s_cent, dtype=wp.vec3d, device=device)
        s_rad_wp = wp.array(s_rad, dtype=wp.float64, device=device)
        mv3_wp = wp.array(m_v3, dtype=wp.vec3d, device=device)
        m_cent_wp = wp.array(m_cent, dtype=wp.vec3d, device=device)

        wp.launch(
            kernels.mortar_3d_count_curved_kernel,
            dim=n_s_fac,
            inputs=[
                bvh.id,
                sv_wp,
                val_wp,
                s_org_wp,
                s_t1_wp,
                s_t2_wp,
                s_cent_wp,
                s_rad_wp,
                mv3_wp,
                m_cent_wp,
                float(area_tol),
                float(pad),
                covered_wp,
                counts_wp,
            ],
            device=device,
        )
        covered = covered_wp.numpy()
        counts = counts_wp.numpy()

        bad = np.flatnonzero((valid_e > 0) & (np.abs(covered - area_e) > 1.0e-8 * area_e))
        if bad.size:
            e0 = int(bad[0])
            raise ValueError(
                f"Mortar segmentation covered {covered[e0]:.6g} of a secondary facet of area {area_e[e0]:.6g}. "
                "The main face contains the secondary face's vertices, so this is a HOLE in the main "
                "face -- its triangles do not tile it. Check the main tag selects a connected set "
                "of whole boundary facets."
            )

        total_pairs = int(counts.sum())
        if total_pairs == 0:
            return np.zeros(n_s_nodes, dtype=np.float64), np.zeros((n_s_nodes, n_m_nodes), dtype=np.float64)

        offsets = np.zeros(n_s_fac, dtype=np.int32)
        offsets[1:] = np.cumsum(counts[:-1])
        off_wp = wp.array(offsets, dtype=wp.int32, device=device)
        pairs_wp = wp.zeros((total_pairs, 2), dtype=wp.int32, device=device)

        wp.launch(
            kernels.mortar_3d_fill_curved_kernel,
            dim=n_s_fac,
            inputs=[
                bvh.id,
                sv_wp,
                val_wp,
                s_org_wp,
                s_t1_wp,
                s_t2_wp,
                s_cent_wp,
                s_rad_wp,
                mv3_wp,
                m_cent_wp,
                float(area_tol),
                float(pad),
                off_wp,
                pairs_wp,
            ],
            device=device,
        )
        mv_wp = wp.zeros((1, 3), dtype=wp.vec2d, device=device)
        mode_curved = 1

    bq_wp = wp.array(np.ascontiguousarray(bary_q, dtype=np.float64), dtype=wp.vec3d, device=device)
    wq_wp = wp.array(np.ascontiguousarray(w_q, dtype=np.float64), dtype=wp.float64, device=device)
    dual_wp = wp.array(np.ascontiguousarray(dual, dtype=np.float64), dtype=wp.float64, device=device)

    out_diag_wp = wp.zeros((total_pairs, ks), dtype=wp.float64, device=device)
    out_cross_wp = wp.zeros((total_pairs, ks, km), dtype=wp.float64, device=device)

    wp.launch(
        kernels.mortar_3d_quad_pair_kernel,
        dim=total_pairs,
        inputs=[
            pairs_wp,
            mode_curved,
            sv_wp,
            mv_wp,
            s_org_wp,
            s_t1_wp,
            s_t2_wp,
            mv3_wp,
            bq_wp,
            wq_wp,
            dual_wp,
            int(len(w_q)),
            ks,
            km,
            float(area_tol),
            out_diag_wp,
            out_cross_wp,
        ],
        device=device,
    )

    pairs = pairs_wp.numpy()
    out_diag = out_diag_wp.numpy()
    out_cross = out_cross_wp.numpy()

    s_idx = s_local[pairs[:, 0]]  # (total_pairs, ks)
    m_idx = m_local[pairs[:, 1]]  # (total_pairs, km)
    diag = np.bincount(s_idx.ravel(), weights=out_diag.ravel(), minlength=n_s_nodes).astype(np.float64)
    flat_cm = (s_idx[:, :, None] * n_m_nodes + m_idx[:, None, :]).ravel()
    cross = np.bincount(flat_cm, weights=out_cross.ravel(), minlength=n_s_nodes * n_m_nodes).reshape(n_s_nodes, n_m_nodes)
    return diag, cross


def project_points_jax(
    query,
    m_facets,
    points,
    secondary_normals,
    *,
    capture=None,
    exclude_nodes: Optional[Sequence] = None,
    main_normals=None,
    excl_packed: Optional[Tuple] = None,
):
    """Zero-copy JAX FFI contact projection via ``warp.jax_callable``.

    Callable directly inside ``@jax.jit``, ``jax.lax.while_loop``, and ``jax.lax.scan`` without
    host round-trips or ``pure_callback`` cache invalidation.
    """
    import jax.numpy as jnp

    from .contact_search import OPEN_GAP

    pts = jnp.asarray(points, dtype=jnp.float64)
    facets = jnp.asarray(m_facets, dtype=jnp.int32)
    dim = int(pts.shape[1])
    if dim not in (2, 3):
        raise ValueError(f"project_points_jax supports dim 2 or 3, got {dim}")
    q = jnp.asarray(query, dtype=jnp.float64).reshape(-1, dim)
    n_q = int(q.shape[0])
    k = int(facets.shape[1])
    if n_q == 0 or int(facets.shape[0]) == 0:
        return (
            jnp.zeros((0, k), dtype=jnp.int32),
            jnp.zeros((0, k), dtype=jnp.float64),
            jnp.zeros((0,), dtype=jnp.float64),
            jnp.zeros((0,), dtype=bool),
        )

    nrm_q = jnp.asarray(secondary_normals, dtype=jnp.float64).reshape(n_q, dim)
    has_mn = 1 if main_normals is not None else 0
    mn = (
        jnp.asarray(main_normals, dtype=jnp.float64).reshape(-1, dim)
        if main_normals is not None
        else jnp.zeros((1, dim), dtype=jnp.float64)
    )

    if excl_packed is not None:
        has_excl, excl_off, excl_ids = excl_packed
    elif exclude_nodes is not None:
        has_excl = 1
        off_np, ids_np = _pack_exclude(exclude_nodes, n_q)
        excl_off = jnp.asarray(off_np, dtype=jnp.int32)
        excl_ids = jnp.asarray(ids_np if ids_np.size else np.zeros(1, dtype=np.int32), dtype=jnp.int32)
    else:
        has_excl = 0
        excl_off = jnp.zeros((n_q + 1,), dtype=jnp.int32)
        excl_ids = jnp.zeros((1,), dtype=jnp.int32)

    nv = 2 if dim == 2 else 3
    V = pts[facets[:, :nv]]
    pts_lo, pts_hi = pts.min(axis=0), pts.max(axis=0)
    span = jnp.maximum(jnp.linalg.norm(pts_hi - pts_lo), 1.0)
    all_lo = jnp.minimum(pts_lo, q.min(axis=0))
    all_hi = jnp.maximum(pts_hi, q.max(axis=0))
    full_span = jnp.maximum(jnp.linalg.norm(all_hi - all_lo), span)
    pad = 1e-5 * full_span + 1e-6

    cent = V.mean(axis=1)
    rad = jnp.linalg.norm(V - cent[:, None, :], axis=2).max(axis=1)
    r0 = jnp.maximum(2.0 * rad.mean(), 1e-3 * full_span)
    max_r = 2.0 * full_span + rad.max()
    cap_val = jnp.asarray(-1.0, dtype=jnp.float64) if capture is None else jnp.asarray(capture, dtype=jnp.float64)
    bounds = jnp.stack([r0, max_r, pad, cap_val])

    lo = V.min(axis=1) - pad
    hi = V.max(axis=1) + pad
    if dim == 2:
        n_m = int(facets.shape[0])
        lo = jnp.column_stack([lo, jnp.full((n_m,), -1.0, dtype=jnp.float64)])
        hi = jnp.column_stack([hi, jnp.full((n_m,), 1.0, dtype=jnp.float64)])
    lo32 = lo.astype(jnp.float32)
    hi32 = hi.astype(jnp.float32)

    kernels = _load_kernels()
    ffi_2d, ffi_3d = kernels.get_jax_project_callables()
    ffi_fn = ffi_2d if dim == 2 else ffi_3d
    out_dims = {
        "out_idx": (n_q,),
        "out_dist": (n_q,),
        "out_p": (n_q, dim),
        "out_loc": (n_q,) if dim == 2 else (n_q, 3),
        "out_found": (n_q,),
    }
    best_i, best_d, best_p, best_loc, found = ffi_fn(
        lo32,
        hi32,
        q,
        nrm_q,
        pts,
        facets,
        mn,
        excl_off,
        excl_ids,
        bounds,
        k,
        has_mn,
        has_excl,
        output_dims=out_dims,
    )

    active = (found > 0) & jnp.where(cap_val >= 0.0, best_d <= cap_val, True)
    best_i_safe = jnp.where(active, best_i, 0)
    ids = facets[best_i_safe]

    if dim == 2:
        xi = best_loc
        if k == 2:
            w = jnp.stack([1.0 - xi, xi], axis=-1)
        elif k == 3:
            w = jnp.stack([2.0 * (xi - 0.5) * (xi - 1.0), 2.0 * xi * (xi - 0.5), -4.0 * xi * (xi - 1.0)], axis=-1)
        else:
            raise ValueError(f"edge facets carry 2 (P1) or 3 (P2) nodes, got {k}")
    else:
        l0, l1, l2 = best_loc[:, 0], best_loc[:, 1], best_loc[:, 2]
        if k == 3:
            w = best_loc
        elif k == 6:
            w = jnp.stack(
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
        else:
            raise ValueError(f"triangle facets carry 3 (P1) or 6 (P2) nodes, got {k}")

    g0 = jnp.einsum("qd,qd->q", nrm_q, best_p - q)
    w = jnp.where(active[:, None], w, 0.0)
    g0 = jnp.where(active, g0, OPEN_GAP)
    return ids, w, g0, active


def nearest_node_nd_warp(query: np.ndarray, targets: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Nearest target index and Euclidean distance for each query point (1-D, 2-D, or 3-D).

    Equal distances are broken by the lowest target index, matching dense ``np.argmin``.
    """
    import warp as wp

    q_raw = np.asarray(query, dtype=np.float64)
    t_raw = np.asarray(targets, dtype=np.float64)
    n_q = int(q_raw.shape[0])
    n_t = int(t_raw.shape[0])
    if n_q == 0 or n_t == 0:
        return np.zeros(n_q, dtype=int), np.zeros(n_q, dtype=np.float64)

    dim = int(q_raw.shape[1])
    if dim == 3:
        q3 = np.ascontiguousarray(q_raw, dtype=np.float64)
        t3 = np.ascontiguousarray(t_raw, dtype=np.float64)
    else:
        q3 = np.zeros((n_q, 3), dtype=np.float64)
        t3 = np.zeros((n_t, 3), dtype=np.float64)
        q3[:, :dim] = q_raw
        t3[:, :dim] = t_raw

    kernels = _load_kernels()
    device = _resolve_device()

    all_lo = np.minimum(t3.min(axis=0), q3.min(axis=0))
    all_hi = np.maximum(t3.max(axis=0), q3.max(axis=0))
    span = max(float(np.linalg.norm(all_hi - all_lo)), 1.0)
    pad = 1e-5 * span + 1e-6
    r0 = max(span / max(float(n_t) ** (1.0 / max(dim, 1)), 1.0), 1e-3 * span)
    max_r = 2.0 * span

    lo = (t3 - pad).astype(np.float32)
    hi = (t3 + pad).astype(np.float32)
    bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=device), wp.array(hi, dtype=wp.vec3, device=device))

    q_wp = wp.array(q3, dtype=wp.vec3d, device=device)
    t_wp = wp.array(t3, dtype=wp.vec3d, device=device)
    out_idx = wp.zeros(n_q, dtype=wp.int32, device=device)
    out_dist = wp.zeros(n_q, dtype=wp.float64, device=device)

    wp.launch(
        kernels.nearest_node_3d_kernel,
        dim=n_q,
        inputs=[bvh.id, q_wp, t_wp, float(r0), float(max_r), float(pad), out_idx, out_dist],
        device=device,
    )
    return out_idx.numpy().astype(int), out_dist.numpy()


def count_cross_near_3d_warp(
    ca: np.ndarray,
    ra: np.ndarray,
    cb: np.ndarray,
    rb: np.ndarray,
    reach: float,
) -> int:
    """Maximum number of ``b`` elements within ``reach * (ra[i] + rb[j])`` of any ``a`` element."""
    import warp as wp

    na = int(len(ca))
    nb = int(len(cb))
    if na == 0 or nb == 0:
        return 0

    ca64 = np.ascontiguousarray(ca, dtype=np.float64)
    ra64 = np.ascontiguousarray(ra, dtype=np.float64)
    cb64 = np.ascontiguousarray(cb, dtype=np.float64)
    rb64 = np.ascontiguousarray(rb, dtype=np.float64)

    kernels = _load_kernels()
    device = _resolve_device()

    span = max(float(np.linalg.norm(cb64.max(axis=0) - cb64.min(axis=0))), 1.0)
    pad = 1e-5 * span + 1e-6
    rb_eff = float(reach) * rb64 + pad
    lo = (cb64 - rb_eff[:, None]).astype(np.float32)
    hi = (cb64 + rb_eff[:, None]).astype(np.float32)
    bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device=device), wp.array(hi, dtype=wp.vec3, device=device))

    cnt_wp = wp.zeros(na, dtype=wp.int32, device=device)
    wp.launch(
        kernels.count_cross_near_kernel,
        dim=na,
        inputs=[
            bvh.id,
            wp.array(ca64, dtype=wp.vec3d, device=device),
            wp.array(ra64, dtype=wp.float64, device=device),
            wp.array(cb64, dtype=wp.vec3d, device=device),
            wp.array(rb64, dtype=wp.float64, device=device),
            float(reach),
            float(pad),
            cnt_wp,
        ],
        device=device,
    )
    return int(cnt_wp.numpy().max())


def region_contains_points_warp(
    pts: np.ndarray,
    dim: int,
    tol: float,
    *,
    edges: Optional[np.ndarray] = None,
    triangles: Optional[np.ndarray] = None,
    quads: Optional[np.ndarray] = None,
    fallback_points: Optional[np.ndarray] = None,
    slack_tri: float = 1e-6,
    slack_quad: float = 1e-6,
) -> Optional[np.ndarray]:
    """Warp BVH implementation of :meth:`BoundaryRegion.contains_points`."""
    import warp as wp

    q = np.asarray(pts, dtype=np.float64)[:, :dim]
    n_q = len(q)
    if n_q == 0:
        return np.zeros(0, dtype=bool)

    kernels = _load_kernels()
    device = _resolve_device()

    if dim == 2 and edges is not None and len(edges) > 0:
        E = np.ascontiguousarray(edges[:, :, :2], dtype=np.float64)
        span = max(float(np.linalg.norm(E.reshape(-1, 2).max(axis=0) - E.reshape(-1, 2).min(axis=0))), 1.0)
        pad = float(tol) + 1e-5 * span + 1e-6
        bvh = _build_aabb_bvh(E, pad, device)
        e_wp = wp.array(E, dtype=wp.vec2d, device=device)
        q_wp = wp.array(np.ascontiguousarray(q, dtype=np.float64), dtype=wp.vec2d, device=device)
        out_wp = wp.zeros(n_q, dtype=wp.uint8, device=device)
        wp.launch(
            kernels.region_contains_edges_2d_kernel,
            dim=n_q,
            inputs=[bvh.id, e_wp, q_wp, float(tol), float(pad), out_wp],
            device=device,
        )
        return out_wp.numpy() > 0

    if dim == 3 and quads is not None and len(quads) > 0:
        Q = np.ascontiguousarray(quads[:, :, :3], dtype=np.float64)
        span = max(float(np.linalg.norm(Q.reshape(-1, 3).max(axis=0) - Q.reshape(-1, 3).min(axis=0))), 1.0)
        pad = float(tol) + 1e-5 * span + 1e-6
        bvh = _build_aabb_bvh(Q, pad, device)
        qd_wp = wp.array(Q, dtype=wp.vec3d, device=device)
        q_wp = wp.array(np.ascontiguousarray(q, dtype=np.float64), dtype=wp.vec3d, device=device)
        out_wp = wp.zeros(n_q, dtype=wp.uint8, device=device)
        wp.launch(
            kernels.region_contains_quads_3d_kernel,
            dim=n_q,
            inputs=[bvh.id, qd_wp, q_wp, float(tol), float(slack_quad), float(pad), out_wp],
            device=device,
        )
        return out_wp.numpy() > 0

    if dim == 3 and triangles is not None and len(triangles) > 0:
        T = np.ascontiguousarray(triangles[:, :, :3], dtype=np.float64)
        span = max(float(np.linalg.norm(T.reshape(-1, 3).max(axis=0) - T.reshape(-1, 3).min(axis=0))), 1.0)
        pad = float(tol) + 1e-5 * span + 1e-6
        bvh = _build_aabb_bvh(T, pad, device)
        t_wp = wp.array(T, dtype=wp.vec3d, device=device)
        q_wp = wp.array(np.ascontiguousarray(q, dtype=np.float64), dtype=wp.vec3d, device=device)
        out_wp = wp.zeros(n_q, dtype=wp.uint8, device=device)
        wp.launch(
            kernels.region_contains_tris_3d_kernel,
            dim=n_q,
            inputs=[bvh.id, t_wp, q_wp, float(tol), float(slack_tri), float(pad), out_wp],
            device=device,
        )
        return out_wp.numpy() > 0

    if fallback_points is not None and len(fallback_points) > 0 and dim in (1, 2, 3):
        _idx, dist = nearest_node_nd_warp(q, np.asarray(fallback_points, dtype=np.float64)[:, :dim])
        return dist <= float(tol)

    return None


def closed_vf_visible_gaps_warp(
    mids: np.ndarray,
    sides: np.ndarray,
    *,
    max_gaps: int = 6,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Merged visible azimuth intervals ``(G0, G1, n_over)`` for :func:`view_factor_closed._visible_gaps`."""
    import warp as wp

    mids_arr = np.asarray(mids, dtype=np.float64)
    m = int(len(mids_arr))
    if m == 0:
        z = np.zeros((0, 0, int(max_gaps)), dtype=np.float64)
        return z, z.copy(), 0

    r_ = np.ascontiguousarray(mids_arr[:, 0], dtype=np.float64)
    z_ = np.ascontiguousarray(mids_arr[:, 1], dtype=np.float64)
    if len(sides):
        sides_arr = np.asarray(sides, dtype=np.float64)
        tol = 1e-7 * np.maximum(np.abs(sides_arr).max(1), 1e-7)
        reach = (
            (np.maximum(sides_arr[:, 1], sides_arr[:, 3]) + tol >= z_.min())
            & (np.minimum(sides_arr[:, 1], sides_arr[:, 3]) - tol <= z_.max())
            & (np.minimum(sides_arr[:, 0], sides_arr[:, 2]) - tol <= r_.max())
        )
        sides_arr = np.ascontiguousarray(sides_arr[reach], dtype=np.float64)
    else:
        sides_arr = np.zeros((0, 4), dtype=np.float64)

    kernels = _load_kernels()
    device = _resolve_device()
    n_sides = int(len(sides_arr))
    sides_wp = wp.array(
        sides_arr if n_sides else np.zeros((1, 4), dtype=np.float64),
        dtype=wp.float64,
        device=device,
    )
    r_wp = wp.array(r_, dtype=wp.float64, device=device)
    z_wp = wp.array(z_, dtype=wp.float64, device=device)
    g0_wp = wp.zeros((m, m, int(max_gaps)), dtype=wp.float64, device=device)
    g1_wp = wp.zeros((m, m, int(max_gaps)), dtype=wp.float64, device=device)
    over_wp = wp.zeros((m, m), dtype=wp.int32, device=device)

    wp.launch(
        kernels.closed_vf_visible_gaps_kernel,
        dim=(m, m),
        inputs=[r_wp, z_wp, sides_wp, n_sides, int(max_gaps), g0_wp, g1_wp, over_wp],
        device=device,
    )
    return g0_wp.numpy(), g1_wp.numpy(), int(over_wp.numpy().sum())


def view_factor_axisymmetric_closed_warp(
    E0: np.ndarray,
    E1: np.ndarray,
    Nrm: np.ndarray,
    sides: np.ndarray,
    *,
    n_quad: int = 3,
    max_gaps: int = 6,
) -> Tuple[np.ndarray, int]:
    """Fused Warp kernel for :func:`jno.domain.view_factor_closed.view_factor_axisymmetric_closed`."""
    import warp as wp

    m = int(len(E0))
    if m == 0:
        return np.zeros((0, 0), dtype=np.float64), 0

    gx, gw = np.polynomial.legendre.leggauss(int(n_quad))
    s = 0.5 * (gx + 1.0)
    L = np.linalg.norm(E1 - E0, axis=1)
    qp = np.ascontiguousarray(E0[:, None, :] + s[None, :, None] * (E1 - E0)[:, None, :], dtype=np.float64)
    w = (0.5 * gw)[None, :] * L[:, None]
    aq = np.ascontiguousarray(qp[..., 0] * w, dtype=np.float64)
    aq_sum = np.ascontiguousarray(aq.sum(axis=1), dtype=np.float64)

    mids = 0.5 * (E0 + E1)
    r_ = np.ascontiguousarray(mids[:, 0], dtype=np.float64)
    z_ = np.ascontiguousarray(mids[:, 1], dtype=np.float64)

    if len(sides):
        sides_arr = np.asarray(sides, dtype=np.float64)
        tol = 1e-7 * np.maximum(np.abs(sides_arr).max(1), 1e-7)
        reach = (
            (np.maximum(sides_arr[:, 1], sides_arr[:, 3]) + tol >= z_.min())
            & (np.minimum(sides_arr[:, 1], sides_arr[:, 3]) - tol <= z_.max())
            & (np.minimum(sides_arr[:, 0], sides_arr[:, 2]) - tol <= r_.max())
        )
        sides_arr = np.ascontiguousarray(sides_arr[reach], dtype=np.float64)
    else:
        sides_arr = np.zeros((0, 4), dtype=np.float64)

    kernels = _load_kernels()
    device = _resolve_device()

    n_sides = int(len(sides_arr))
    sides_wp = wp.array(
        sides_arr if n_sides else np.zeros((1, 4), dtype=np.float64),
        dtype=wp.float64,
        device=device,
    )
    r_wp = wp.array(r_, dtype=wp.float64, device=device)
    z_wp = wp.array(z_, dtype=wp.float64, device=device)
    g0_wp = wp.zeros((m, m, int(max_gaps)), dtype=wp.float64, device=device)
    g1_wp = wp.zeros((m, m, int(max_gaps)), dtype=wp.float64, device=device)
    over_wp = wp.zeros((m, m), dtype=wp.int32, device=device)

    wp.launch(
        kernels.closed_vf_visible_gaps_kernel,
        dim=(m, m),
        inputs=[r_wp, z_wp, sides_wp, n_sides, int(max_gaps), g0_wp, g1_wp, over_wp],
        device=device,
    )
    n_over = int(over_wp.numpy().sum())

    qp_wp = wp.array(qp, dtype=wp.vec2d, device=device)
    aq_wp = wp.array(aq, dtype=wp.float64, device=device)
    aq_sum_wp = wp.array(aq_sum, dtype=wp.float64, device=device)
    nrm_wp = wp.array(np.ascontiguousarray(Nrm, dtype=np.float64), dtype=wp.vec2d, device=device)
    out_F_wp = wp.zeros((m, m), dtype=wp.float64, device=device)

    wp.launch(
        kernels.closed_vf_integrate_kernel,
        dim=(m, m),
        inputs=[qp_wp, aq_wp, aq_sum_wp, nrm_wp, g0_wp, g1_wp, int(n_quad), int(max_gaps), out_F_wp],
        device=device,
    )
    return out_F_wp.numpy(), n_over
