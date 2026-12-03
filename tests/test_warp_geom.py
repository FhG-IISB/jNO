"""Tests for jNO's NVIDIA Warp BVH geometric-query kernels."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import Delaunay, cKDTree

from jno.domain.mesh_utils import MeshUtils
from jno.utils.solver.contact_search import OPEN_GAP, project_points
from jno.utils.solver.fem_adapt import _boundary_edges_from_triangles, _locate_in_cells


def _brute_closest_segment(q, a, b):
    ab = b - a
    dd = np.sum(ab * ab, axis=-1)
    t = np.clip(np.sum((q - a) * ab, axis=-1) / np.where(dd < 1e-300, 1.0, dd), 0.0, 1.0)
    p = a + t[..., None] * ab
    return p, t, np.linalg.norm(p - q, axis=-1)


def _brute_closest_triangle(q, V):
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    ab, ac, ap = b - a, c - a, q - a
    nrm = np.cross(ab, ac)
    n2 = np.sum(nrm * nrm, axis=-1)
    n2s = np.where(n2 < 1e-300, 1.0, n2)
    l2 = np.sum(np.cross(ab, ap) * nrm, axis=-1) / n2s
    l1 = np.sum(np.cross(ap, ac) * nrm, axis=-1) / n2s
    bary = np.stack([1.0 - l1 - l2, l1, l2], axis=-1)
    inside = np.all(bary >= -1e-12, axis=-1)
    p = np.einsum("fk,fkd->fd", bary, V)
    d = np.linalg.norm(p - q, axis=-1)
    if not inside.all():
        out = ~inside
        best_d = np.full(int(out.sum()), np.inf)
        best_p = np.zeros((int(out.sum()), 3))
        for i, j in ((0, 1), (1, 2), (2, 0)):
            pe, _t, de = _brute_closest_segment(q[out], V[out, i], V[out, j])
            take = de < best_d
            best_d = np.where(take, de, best_d)
            best_p = np.where(take[:, None], pe, best_p)
        p[out], d[out] = best_p, best_d
    return p, d


def test_project_points_2d():
    rng = np.random.default_rng(1)
    n = 40
    xs = np.linspace(0.0, 2.0, n)
    pts = np.column_stack([xs, 0.1 * np.sin(3.0 * xs)])
    facets = np.column_stack([np.arange(n - 1), np.arange(1, n)])
    q = rng.uniform(-0.2, 2.2, size=(120, 2))
    q[:, 1] += 0.05
    nrm_q = np.tile([0.0, -1.0], (len(q), 1))

    V = pts[facets]
    for cap in (None, 0.25):
        ids, w, g0, act = project_points(q, facets, pts, nrm_q, capture=cap)
        for i in range(len(q)):
            p_all, _t, d_all = _brute_closest_segment(np.repeat(q[i : i + 1], len(facets), axis=0), V[:, 0], V[:, 1])
            j = int(np.argmin(d_all))
            exp_act = True if cap is None else bool(d_all[j] <= cap)
            assert bool(act[i]) == exp_act
            if exp_act:
                p_got = w[i] @ pts[ids[i]]
                assert np.allclose(p_got, p_all[j], atol=1e-13)
                assert np.isclose(w[i].sum(), 1.0, atol=1e-13)
                assert np.isclose(g0[i], float(nrm_q[i] @ (p_all[j] - q[i])), atol=1e-13)
            else:
                assert np.all(w[i] == 0.0)
                assert g0[i] == OPEN_GAP


def test_project_points_3d_and_self_contact():
    xs = np.linspace(0.0, 1.0, 10)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    pts = np.column_stack([X.ravel(), Y.ravel(), 0.05 * np.cos(4.0 * X.ravel())])
    tris = []
    for i in range(9):
        for j in range(9):
            a = i * 10 + j
            b = (i + 1) * 10 + j
            c = (i + 1) * 10 + (j + 1)
            d = i * 10 + (j + 1)
            tris.extend([[a, b, c], [a, c, d]])
    facets = np.asarray(tris, dtype=int)

    rng = np.random.default_rng(2)
    q = rng.uniform(-0.1, 1.1, size=(100, 3))
    q[:, 2] = 0.15 * rng.uniform(-1.0, 1.0, size=100)
    nrm_q = np.tile([0.0, 0.0, -1.0], (len(q), 1))
    mn = np.tile([0.0, 0.0, 1.0], (len(facets), 1))
    mn[: len(facets) // 2, 2] = -1.0
    excl = [facets[i % len(facets)][:2] for i in range(len(q))]

    V = pts[facets]
    for cap in (None, 0.3):
        ids, w, g0, act = project_points(q, facets, pts, nrm_q, capture=cap, exclude_nodes=excl, main_normals=mn)
        for i in range(len(q)):
            ok = (mn @ nrm_q[i] < 0.0) & (~np.isin(facets, excl[i]).any(axis=1))
            cand = np.flatnonzero(ok)
            p_all, d_all = _brute_closest_triangle(np.repeat(q[i : i + 1], len(cand), axis=0), V[cand])
            j = int(np.argmin(d_all))
            exp_act = True if cap is None else bool(d_all[j] <= cap)
            assert bool(act[i]) == exp_act
            if exp_act:
                p_got = w[i] @ pts[ids[i]]
                assert np.allclose(p_got, p_all[j], atol=1e-13)
                assert np.isclose(g0[i], float(nrm_q[i] @ (p_all[j] - q[i])), atol=1e-13)
            else:
                assert np.all(w[i] == 0.0)
                assert g0[i] == OPEN_GAP


def test_locate_in_cells_2d_and_3d():
    rng = np.random.default_rng(3)
    pts2 = rng.uniform(0.0, 1.0, size=(80, 2))
    cells2 = np.asarray(Delaunay(pts2).simplices, dtype=np.int64)
    q2 = np.vstack([rng.uniform(0.05, 0.95, size=(120, 2)), np.array([[-0.2, 0.5], [1.2, 1.1]])])

    c2, w2, r2, in2 = _locate_in_cells(pts2, cells2, q2, tol=1e-9, k=12)
    assert not np.any(in2[-2:])
    assert in2[:-2].sum() >= 100
    p2 = np.einsum("qk,qkd->qd", w2, pts2[cells2[c2]])
    assert np.all(w2[in2] >= -1e-9)
    assert np.allclose(w2[in2].sum(axis=1), 1.0, atol=1e-13)
    assert np.allclose(p2[in2], q2[in2], atol=1e-13)
    assert np.allclose(r2, w2[:, 1:], atol=1e-13)

    pts3 = rng.uniform(0.0, 1.0, size=(70, 3))
    cells3 = np.asarray(Delaunay(pts3).simplices, dtype=np.int64)
    q3 = np.vstack([rng.uniform(0.1, 0.9, size=(100, 3)), np.array([[-0.3, 0.5, 0.5], [1.3, 1.2, 0.5]])])

    c3, w3, r3, in3 = _locate_in_cells(pts3, cells3, q3, tol=1e-9, k=12)
    assert not np.any(in3[-2:])
    assert in3[:-2].sum() >= 90
    p3 = np.einsum("qk,qkd->qd", w3, pts3[cells3[c3]])
    assert np.all(w3[in3] >= -1e-9)
    assert np.allclose(w3[in3].sum(axis=1), 1.0, atol=1e-13)
    assert np.allclose(p3[in3], q3[in3], atol=1e-13)
    assert np.allclose(r3, w3[:, 1:], atol=1e-13)


def test_visibility_raytrace_2d():
    # Convex square: every off-diagonal pair is unobstructed by interior edge crossings
    sq_pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0], [0.0, 0.5]])
    sq_edges = np.column_stack([np.arange(len(sq_pts)), (np.arange(len(sq_pts)) + 1) % len(sq_pts)])
    vm_sq = np.asarray(MeshUtils.get_visibility_matrix_raytrace(sq_pts, sq_edges))
    assert vm_sq.shape == (6, 6)
    assert np.array_equal(vm_sq, vm_sq.T)
    assert not np.any(np.diag(vm_sq))
    assert np.all(vm_sq + np.eye(6) == 1.0)

    # Non-convex 5-point star polygon: symmetric, zero diagonal, some pairs occluded by concave tips
    th = np.linspace(0.0, 2.0 * np.pi, 90, endpoint=False)
    r = 1.0 + 0.35 * np.cos(5.0 * th)
    star_pts = np.column_stack([r * np.cos(th), r * np.sin(th)])
    star_edges = np.column_stack([np.arange(90), (np.arange(90) + 1) % 90])
    vm_star = np.asarray(MeshUtils.get_visibility_matrix_raytrace(star_pts, star_edges))
    assert np.array_equal(vm_star, vm_star.T)
    assert not np.any(np.diag(vm_star))
    assert 0.2 < vm_star.mean() < 0.8


def test_locate_in_quad_and_hex_cells():
    from jno.utils.solver.fem_native import _basix_ordered

    # Perturbed 2-D quad mesh (VTK cyclic vertex order)
    nx = 8
    xs = np.linspace(0.0, 1.0, nx)
    X2, Y2 = np.meshgrid(xs, xs, indexing="ij")
    pts2 = np.column_stack([X2.ravel(), Y2.ravel()])
    rng = np.random.default_rng(10)
    interior2 = (pts2[:, 0] > 0.05) & (pts2[:, 0] < 0.95) & (pts2[:, 1] > 0.05) & (pts2[:, 1] < 0.95)
    pts2[interior2] += 0.02 * rng.standard_normal((int(interior2.sum()), 2))
    quads = []
    for i in range(nx - 1):
        for j in range(nx - 1):
            quads.append([i * nx + j, (i + 1) * nx + j, (i + 1) * nx + (j + 1), i * nx + (j + 1)])
    cells2 = np.asarray(quads, dtype=np.int64)
    q2 = np.vstack([rng.uniform(0.05, 0.95, size=(120, 2)), np.array([[-0.1, 0.5], [1.15, 0.8]])])

    c2, w2, r2, in2 = _locate_in_cells(pts2, cells2, q2, tol=1e-9, k=12)
    assert np.all(in2[:-2]) and not np.any(in2[-2:])
    cells2_b = _basix_ordered(cells2, "quadrilateral")
    p2 = np.einsum("qk,qkd->qd", w2, pts2[cells2_b[c2]])
    assert np.allclose(p2[in2], q2[in2], atol=1e-11)
    assert np.all((r2[in2] >= -1e-9) & (r2[in2] <= 1.0 + 1e-9))

    # Perturbed 3-D hex mesh (VTK order)
    n3 = 5
    xs3 = np.linspace(0.0, 1.0, n3)
    X3, Y3, Z3 = np.meshgrid(xs3, xs3, xs3, indexing="ij")
    pts3 = np.column_stack([X3.ravel(), Y3.ravel(), Z3.ravel()])
    interior3 = np.all((pts3 > 0.05) & (pts3 < 0.95), axis=1)
    pts3[interior3] += 0.02 * rng.standard_normal((int(interior3.sum()), 3))

    def hidx(i, j, k):
        return (i * n3 + j) * n3 + k

    hexes = []
    for i in range(n3 - 1):
        for j in range(n3 - 1):
            for k in range(n3 - 1):
                hexes.append(
                    [
                        hidx(i, j, k),
                        hidx(i + 1, j, k),
                        hidx(i + 1, j + 1, k),
                        hidx(i, j + 1, k),
                        hidx(i, j, k + 1),
                        hidx(i + 1, j, k + 1),
                        hidx(i + 1, j + 1, k + 1),
                        hidx(i, j + 1, k + 1),
                    ]
                )
    cells3 = np.asarray(hexes, dtype=np.int64)
    q3 = np.vstack([rng.uniform(0.05, 0.95, size=(100, 3)), np.array([[-0.2, 0.5, 0.5], [1.2, 0.4, 0.4]])])

    c3, w3, r3, in3 = _locate_in_cells(pts3, cells3, q3, tol=1e-9, k=12)
    assert np.all(in3[:-2]) and not np.any(in3[-2:])
    cells3_b = _basix_ordered(cells3, "hexahedron")
    p3 = np.einsum("qk,qkd->qd", w3, pts3[cells3_b[c3]])
    assert np.allclose(p3[in3], q3[in3], atol=1e-11)
    assert np.all((r3[in3] >= -1e-9) & (r3[in3] <= 1.0 + 1e-9))


def test_coupling_transfer_stencil():
    from jno._coupling.transfer import Interface, consistent, mixed_mass

    xs = np.linspace(0.0, 1.0, 25)
    pts_s = np.column_stack([xs, 0.02 * np.sin(2.0 * np.pi * xs)])
    fac_s = np.column_stack([np.arange(24), np.arange(1, 25)])
    iface_s = Interface(nodes=np.arange(25), points=pts_s, facets=fac_s, weights=np.ones(25) / 25)

    xt = np.linspace(0.0, 1.0, 33)
    pts_t = np.column_stack([xt, 0.02 * np.sin(2.0 * np.pi * xt)])
    fac_t = np.column_stack([np.arange(32), np.arange(1, 33)])
    iface_t = Interface(nodes=np.arange(33), points=pts_t, facets=fac_t, weights=np.ones(33) / 33)

    H = consistent(iface_t, iface_s).toarray()
    M = mixed_mass(iface_t, iface_s).toarray()
    # Partition of unity on consistent transfer; conservative total length on mixed mass
    assert np.allclose(H.sum(axis=1), 1.0, atol=1e-13)
    arc_len = float(np.sum(np.linalg.norm(np.diff(pts_s, axis=0), axis=1)))
    assert np.isclose(M.sum(), arc_len, rtol=1e-12)


def test_nonnodal_field_at_points():
    import jax

    import jno
    from jno.utils.solver.fem_nonnodal import nonnodal_field_at_points

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.25).domain()
        u, v = d.fem_symbols(space="N1E", value_shape=(2,))
        xi, yi, _ = d.variable("interior", split=True)
        ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
        # Constant vector field (1.5, -0.7) is represented exactly in N1E
        fem = jno.fem([jno.np.inner(ui, vi, n_contract=1) - (1.5 * vi[0] - 0.7 * vi[1])])
        sol = fem.solve()

        rng = np.random.default_rng(12)
        qpts = rng.uniform(0.05, 0.95, size=(60, 2))
        topo = d._fem_nonnodal_topology
        pts, cells, dm = np.asarray(d.mesh.points)[:, :2], topo["cells"], topo["dofmap"]

        val = np.asarray(nonnodal_field_at_points(pts, cells, dm, sol, qpts))
        assert np.allclose(val, np.tile([1.5, -0.7], (len(qpts), 1)), atol=1e-12)

        with pytest.raises(ValueError, match="outside the mesh"):
            nonnodal_field_at_points(pts, cells, dm, sol, np.array([[2.5, 0.5]]))
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_reconnect_variable_radius_pairs():
    from jno.utils.solver._warp_geom import variable_radius_pairs_2d_warp
    from jno.utils.solver.reconnect import _manage_nodes

    rng = np.random.default_rng(15)
    pts = rng.uniform(0.0, 1.0, size=(250, 2))
    cells = np.asarray(Delaunay(pts).simplices, dtype=np.int64)
    hv = 0.02 + 0.18 * pts[:, 0]
    r_node = 0.5 * 0.55 * hv

    got_pairs = {tuple(map(int, p)) for p in variable_radius_pairs_2d_warp(pts, r_node)}
    raw_pairs = cKDTree(pts).query_pairs(float(2.0 * r_node.max()), output_type="ndarray")
    ref_pairs = {(int(i), int(j)) for i, j in raw_pairs if np.linalg.norm(pts[i] - pts[j]) <= r_node[i] + r_node[j]}
    assert got_pairs == ref_pairs

    new_pts, n_ins, *_ = _manage_nodes(pts, cells, hv, long_f=1.5, short_f=0.55, max_growth=0.25)
    bnd_idx = np.unique(_boundary_edges_from_triangles(cells))
    assert n_ins >= 0
    for bp in pts[bnd_idx]:
        assert float(np.min(np.linalg.norm(new_pts - bp, axis=1))) < 1e-14


def test_peec_near_block():
    import jno
    from jno.utils.solver.peec import _INV_R, bar_filaments, near_block

    fil = bar_filaments(jno.shape.box(0, 0, 0, 0.040, 0.020, 0.001), size=(0.004, 0.004, 0.001), sigma=5.8e7)
    g_custom_inv_r = lambda r: 1.0 / r  # noqa: E731 (untagged -> exercises custom quadrature path)
    g_screened = lambda r: np.exp(-5.0 * r) / (r + 1e-4)  # noqa: E731

    # Tagged _INV_R Warp kernel must match untagged custom quadrature on identical 1/r kernel
    r_w, c_w, v_w = near_block(fil, _INV_R, mu_scale=1e-7, reach=2.0)
    r_c, c_c, v_c = near_block(fil, g_custom_inv_r, mu_scale=1e-7, reach=2.0)
    ow = np.lexsort((c_w, r_w))
    oc = np.lexsort((c_c, r_c))
    assert np.array_equal(r_w[ow], r_c[oc])
    assert np.array_equal(c_w[ow], c_c[oc])
    assert np.allclose(v_w[ow], v_c[oc], rtol=1e-12, atol=1e-15)

    # Custom screened kernel still works cleanly
    r_s, c_s, v_s = near_block(fil, g_screened, mu_scale=1e-7, reach=2.0)
    assert len(r_s) == len(r_w) and np.all(np.isfinite(v_s))


def test_enclosure_solid_polygon_2d_and_3d():
    import jax
    from shapely.geometry import LineString, Polygon

    from jno.domain.enclosure import (
        _chord_blocked,
        _chord_test_setup,
        _solid_polygon_visibility,
        _solid_polygon_visibility_3d,
    )

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        poly_hole = Polygon(
            [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
            holes=[[(0.35, 0.35), (0.65, 0.35), (0.65, 0.65), (0.35, 0.65)]],
        )
        baffle = Polygon([(1.1, 0.1), (1.2, 0.1), (1.2, 0.9), (1.1, 0.9)])

        class _DummyDom:
            _source_regions = {"hole_solid": poly_hole, "baffle": baffle}

        rng = np.random.default_rng(21)
        th = np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False)
        mids = np.vstack(
            [
                np.column_stack([0.5 + 0.45 * np.cos(th), 0.5 + 0.45 * np.sin(th)]),
                np.column_stack([0.5 + 0.12 * np.cos(th[:12]), 0.5 + 0.12 * np.sin(th[:12])]),
                np.column_stack([1.35 + 0.05 * rng.standard_normal(12), np.linspace(0.1, 0.9, 12)]),
            ]
        )
        normals = np.zeros_like(mids)
        normals[:, 0] = 1.0
        lengths = np.full(len(mids), 0.02)
        tags = np.array(["hole_solid"] * 52 + ["baffle"] * 12)

        vm2 = _solid_polygon_visibility(_DummyDom(), tags, mids, normals, lengths)
        assert np.array_equal(vm2, vm2.T)
        # Spot-check against Shapely segment-intersection length > tol on nudged endpoints
        solid = poly_hole.union(baffle)
        eps = 0.5 * float(np.median(lengths))
        tol = 0.25 * eps
        nudged = mids + eps * normals
        for i in range(0, len(mids), 5):
            for j in range(i + 1, len(mids), 5):
                seg = LineString([nudged[i], nudged[j]])
                exp_vis = not (solid.intersects(seg) and float(getattr(seg.intersection(solid), "length", 0.0)) > tol)
                assert bool(vm2[i, j]) == exp_vis

        # 3-D axisymmetric visibility + direct _chord_blocked near thin seed disc
        thin_seed = Polygon([(0.05, 0.498), (0.55, 0.498), (0.55, 0.502), (0.05, 0.502)])
        dom3 = type("_Dom3", (), {"_source_regions": {"seed": thin_seed}})()
        r_pts = np.linspace(0.08, 0.75, 48)
        z_pts = np.concatenate([np.full(24, 0.495), np.full(24, 0.505)])
        P3 = np.column_stack([r_pts, z_pts])
        phi = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        tags3 = np.array(["seed"] * len(P3))

        vm3 = _solid_polygon_visibility_3d(dom3, tags3, P3, np.full(len(P3), 0.01), phi)
        assert vm3.shape == (len(P3), len(P3), len(phi))
        # Points strictly below vs strictly above the disc (r < 0.5) are blocked at phi = 0
        assert not vm3[2, 26, 0]
        # Points outside the disc radius (r > 0.65, same side) see each other at phi = 0
        assert vm3[44, 47, 0]

        sdf, depth = _chord_test_setup([thin_seed], thin_seed, r_pts, z_pts)
        cp, sp = np.cos(phi[:8])[None, :], np.sin(phi[:8])[None, :]
        cb = _chord_blocked(sdf, r_pts[:20, None], z_pts[:20, None], r_pts[20:40, None], z_pts[20:40, None], cp, sp, depth)
        assert cb.shape == (20, 8)
        assert not cb[2, 0]  # both endpoints below the disc (z = 0.495)
        assert cb[5, 0]  # crosses thin seed (z = 0.495 -> 0.505, r < 0.55)
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_mortar_rows_3d_planar_and_curved():
    from jno.utils.solver.fem_utils import _mortar_rows_3d

    def _grid_tris(n, z_fn):
        xs = np.linspace(0.0, 1.0, n)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), z_fn(X.ravel(), Y.ravel())])
        tris = []
        for i in range(n - 1):
            for j in range(n - 1):
                a, b = i * n + j, (i + 1) * n + j
                c, d = (i + 1) * n + (j + 1), i * n + (j + 1)
                tris.extend([[a, b, c], [a, c, d]])
        return pts, np.asarray(tris, dtype=int)

    # Non-matching planar grids (7x7 vs 10x10): linear patch test (constant + x + y reproduced exactly)
    pts_s, s_fc = _grid_tris(7, lambda x, y: np.zeros_like(x))
    pts_m, m_fc = _grid_tris(10, lambda x, y: np.zeros_like(x))
    m_fc_off = m_fc + len(pts_s)
    pts_all = np.vstack([pts_s, pts_m])
    loc = pts_all[:, :2]

    rows = _mortar_rows_3d(s_fc, m_fc_off, loc, span=1.0)
    assert len(rows) > 0
    u_lin = 1.3 + 2.1 * pts_all[:, 0] - 0.7 * pts_all[:, 1]
    for sid, terms in rows.items():
        assert np.isclose(sum(w for _, w in terms), 1.0, atol=1e-12)
        val = sum(w * u_lin[nid] for nid, w in terms)
        assert np.isclose(val, u_lin[sid], atol=1e-12)

    # Curved 3-D surface (smooth dome): constant field reproduced exactly
    pts_sc, _ = _grid_tris(7, lambda x, y: 0.15 * np.sin(np.pi * x) * np.sin(np.pi * y))
    pts_mc, _ = _grid_tris(10, lambda x, y: 0.15 * np.sin(np.pi * x) * np.sin(np.pi * y))
    pts_curved = np.vstack([pts_sc, pts_mc])

    c_rows = _mortar_rows_3d(s_fc, m_fc_off, loc, span=1.0, pts3=pts_curved)
    assert len(c_rows) == len(rows)
    for terms in c_rows.values():
        assert np.isclose(sum(w for _, w in terms), 1.0, atol=1e-12)

    # Hole detection raises ValueError
    with pytest.raises(ValueError, match="HOLE in the main face"):
        _mortar_rows_3d(s_fc, m_fc_off[:-4], loc, span=1.0)


def test_project_points_jax_jit_and_while_loop():
    import jax
    import jax.numpy as jnp

    from jno.utils.solver.contact_search import project_points_jax

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        xs = np.linspace(0.0, 1.0, 12)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), 0.04 * np.sin(3.0 * X.ravel())])
        tris = []
        for i in range(11):
            for j in range(11):
                a, b = i * 12 + j, (i + 1) * 12 + j
                c, d = (i + 1) * 12 + (j + 1), i * 12 + (j + 1)
                tris.extend([[a, b, c], [a, c, d]])
        facets = np.asarray(tris, dtype=np.int32)

        rng = np.random.default_rng(31)
        q = rng.uniform(-0.05, 1.05, size=(90, 3))
        q[:, 2] = 0.1 * rng.uniform(-1.0, 1.0, size=90)
        nrm_q = np.tile([0.0, 0.0, -1.0], (len(q), 1))

        ref = project_points(q, facets, pts, nrm_q, capture=0.25)

        @jax.jit
        def jitted_proj(q_j, pts_j, nrm_j):
            return project_points_jax(q_j, facets, pts_j, nrm_j, capture=0.25)

        ids_j, w_j, g0_j, act_j = jitted_proj(jnp.asarray(q), jnp.asarray(pts), jnp.asarray(nrm_q))
        assert np.array_equal(np.asarray(act_j), ref[3])
        act = ref[3]
        assert np.array_equal(np.asarray(ids_j)[act], ref[0][act])
        assert np.allclose(np.asarray(w_j)[act], ref[1][act], atol=1e-13)
        assert np.allclose(np.asarray(g0_j), ref[2], atol=1e-13)

        @jax.jit
        def march_loop(q0, pts_j, nrm_j):
            def cond(state):
                k, _q, _g0 = state
                return k < 3

            def body(state):
                k, q_cur, _g0 = state
                _i, _w, g0_cur, _a = project_points_jax(q_cur, facets, pts_j, nrm_j, capture=0.35)
                q_next = q_cur.at[:, 2].add(0.01)
                return k + 1, q_next, g0_cur

            return jax.lax.while_loop(
                cond,
                body,
                (jnp.int32(0), q0, jnp.zeros(len(q), dtype=jnp.float64)),
            )

        k_out, _q_fin, g0_fin = march_loop(jnp.asarray(q), jnp.asarray(pts), jnp.asarray(nrm_q))
        assert int(k_out) == 3
        ref_last = project_points(q + np.array([0.0, 0.0, 0.02]), facets, pts, nrm_q, capture=0.35)
        assert np.allclose(np.asarray(g0_fin), ref_last[2], atol=1e-13)

        import jno

        dom = jno.shape.regions(
            lower=jno.shape.rect(0, 0, 1, 0.5),
            upper=jno.shape.rect(0, 0.5, 1, 1.0),
            conforming=False,
        ).domain(size=0.35)
        _ = dom.built_mesh
        sec_t, main_t = sorted(t for t in dom.built_mesh.cell_sets if "|" in t)
        u, v = dom.fem_symbols(value_shape=(2,))
        ci, bb, sb = (dom.variable(t, split=True) for t in ("interior", "boundary", sec_t))
        nrm_s = dom.variable(sec_t, normals=True)
        gu, gv = jno.np.grad(u, [ci[0], ci[1]]), jno.np.grad(v, [ci[0], ci[1]])
        gap_s = u.gap(sec_t, main_t, domain=dom)
        fem = jno.fem(
            [
                jno.np.inner(gu, gv, n_contract=2) - (-0.1) * v.bind(x=ci[0], y=ci[1])[1],
                (-1e2 * gap_s) * jno.np.inner(nrm_s, v.bind(x=sb[0], y=sb[1]), n_contract=1),
                u(bb[0], bb[1])[0] - 0.0,
                u(bb[0], bb[1])[1] - 0.0,
            ]
        )
        op = fem._op
        u_test = 0.01 * rng.standard_normal(int(op.size))
        tb_host = op.repair_contact(u_test)
        tb_jax = jax.jit(op.repair_contact_jax)(jnp.asarray(u_test))
        for k_pair in tb_host:
            assert np.array_equal(np.asarray(tb_jax[k_pair]["ids"]), np.asarray(tb_host[k_pair]["ids"]))
            assert np.allclose(np.asarray(tb_jax[k_pair]["w"]), np.asarray(tb_host[k_pair]["w"]), atol=1e-13)
            assert np.allclose(np.asarray(tb_jax[k_pair]["g0"]), np.asarray(tb_host[k_pair]["g0"]), atol=1e-13)
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_fem_periodic_preprocessing_and_peec_helpers():
    from scipy import sparse

    from jno.peec import _join_contacts
    from jno.utils.solver.fem_utils import (
        _main_covers_secondary_3d,
        _nearest_in_interface,
        build_periodic_prolongation,
    )
    from jno.utils.solver.peec import _counted_knear

    rng = np.random.default_rng(41)

    # 1. _nearest_in_interface (2-D with exact distance ties -> lowest index)
    m_loc = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
    s_loc = np.vstack([np.array([[0.5, 0.0], [0.0, 0.5], [0.5, 0.5]]), rng.uniform(-0.1, 1.1, size=(60, 2))])
    idx_got, d_got = _nearest_in_interface(s_loc, m_loc)
    d2_dense = np.sum((s_loc[:, None, :] - m_loc[None, :, :]) ** 2, axis=-1)
    idx_ref = np.argmin(d2_dense, axis=1)
    d_ref = np.sqrt(d2_dense[np.arange(len(s_loc)), idx_ref])
    assert np.array_equal(idx_got, idx_ref)
    assert np.allclose(d_got, d_ref, atol=1e-14)

    # 2. _main_covers_secondary_3d + collocated quad periodic weights
    def _quad_grid(n):
        xs = np.linspace(0.0, 1.0, n)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)])
        quads, tris = [], []
        for i in range(n - 1):
            for j in range(n - 1):
                a, b = i * n + j, (i + 1) * n + j
                c, d = (i + 1) * n + (j + 1), i * n + (j + 1)
                quads.append([a, b, c, d])
                tris.extend([[a, b, c], [a, c, d]])
        return pts, np.asarray(quads, dtype=int), np.asarray(tris, dtype=int)

    p_m, q_m, t_m = _quad_grid(6)
    p_s, q_s, t_s = _quad_grid(8)
    off = len(p_m)
    pts_all = np.vstack([p_m, p_s])
    loc2 = pts_all[:, :2]
    q_s_off = q_s + off
    t_s_off = t_s + off

    assert _main_covers_secondary_3d(t_s_off, t_m, loc2) is True
    assert _main_covers_secondary_3d(t_s_off, t_m[:-2], loc2) is False

    m_ids = np.arange(len(p_m))
    s_ids = np.arange(off, len(pts_all))
    pc = build_periodic_prolongation(pts_all, [("m", "s")], {"m": m_ids, "s": s_ids}, facets={"m": q_m, "s": q_s_off})
    assert pc["coupling"] == "collocated"
    P_node = np.asarray(pc["P_node"].todense() if hasattr(pc["P_node"], "todense") else pc["P_node"])
    # Linear field reproduced exactly by prolongation
    u_red = 0.5 + 1.2 * pts_all[pc["kept_nodes"], 0] - 0.4 * pts_all[pc["kept_nodes"], 1]
    u_full = P_node @ u_red
    assert np.allclose(u_full, 0.5 + 1.2 * pts_all[:, 0] - 0.4 * pts_all[:, 1], atol=1e-11)

    # 3. PEEC _join_contacts & _counted_knear
    import jno

    box_a = jno.shape.box(0.0, 0.0, 0.0, 0.02, 0.02, 0.002)
    box_b = jno.shape.box(0.015, 0.0, 0.0, 0.035, 0.02, 0.002)
    na_pts = rng.uniform([0.0, 0.0, 0.0], [0.02, 0.02, 0.002], size=(80, 3))
    nb_pts = rng.uniform([0.015, 0.0, 0.0], [0.035, 0.02, 0.002], size=(90, 3))
    nodes = np.vstack([na_pts, nb_pts])
    inc = sparse.eye(len(nodes), format="csr")
    bounds = np.array([0, len(na_pts), len(nodes)])
    owners = [[box_a], [box_b]]

    inc1, nd1 = _join_contacts(inc, nodes, bounds, owners)
    assert len(nd1) < len(nodes)
    assert inc1.shape[0] == len(nd1)

    pos_all = rng.uniform(0.0, 0.5, size=(300, 3))
    grp_all = np.repeat(np.arange(100), 3)
    ri = np.arange(0, 90)
    rj = np.arange(90, 300)
    kn_got = _counted_knear(pos_all, grp_all, ri, rj, 0.6)
    assert 1 <= kn_got <= 70
    kn_sat = _counted_knear(pos_all, grp_all, ri, rj, 10.0)
    assert kn_sat == 70


def test_boundary_region_and_closed_view_factors():
    import jax
    from shapely.geometry import Polygon

    from jno.domain.boundary_region import BoundaryRegion
    from jno.domain.view_factor_closed import segments_from_polygons, view_factor_axisymmetric_closed

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        rng = np.random.default_rng(51)

        # 1. BoundaryRegion.contains_points matches single-point contains() on 2-D edges, 3-D tris, 3-D quads
        xs = np.linspace(0.0, 1.0, 11)
        edges = np.stack(
            [np.column_stack([xs[:-1], np.zeros(10)]), np.column_stack([xs[1:], np.zeros(10)])],
            axis=1,
        )
        reg2 = BoundaryRegion.from_facets("bot", 2, edges.reshape(-1, 2), edges, tol=1e-8)
        q2 = np.vstack([np.column_stack([rng.uniform(0.0, 1.0, 30), np.zeros(30)]), rng.uniform(-0.1, 1.1, size=(40, 2))])
        assert np.array_equal(reg2.contains_points(q2), np.array([bool(reg2.contains(p)) for p in q2]))

        X, Y = np.meshgrid(np.linspace(0.0, 1.0, 6), np.linspace(0.0, 1.0, 6), indexing="ij")
        P3 = np.column_stack([X.ravel(), Y.ravel(), np.zeros(36)])
        tris, quads = [], []
        for i in range(5):
            for j in range(5):
                a, b, c, d = i * 6 + j, (i + 1) * 6 + j, (i + 1) * 6 + (j + 1), i * 6 + (j + 1)
                quads.append(P3[[a, b, c, d]])
                tris.extend([P3[[a, b, c]], P3[[a, c, d]]])
        q3 = np.vstack(
            [
                np.column_stack([rng.uniform(0.0, 1.0, 40), rng.uniform(0.0, 1.0, 40), np.zeros(40)]),
                rng.uniform(-0.1, 1.1, size=(40, 3)),
            ]
        )
        for ents in (np.asarray(tris), np.asarray(quads)):
            reg3 = BoundaryRegion.from_facets("face", 3, P3, ents, tol=1e-8)
            assert np.array_equal(reg3.contains_points(q3), np.array([bool(reg3.contains(p)) for p in q3]))

        # 2. view_factor_axisymmetric_closed: reciprocity + closure on cylinder, occlusion by baffle
        R_out, H = 1.0, 1.2
        n_seg = 12
        z_side = np.linspace(0.0, H, n_seg + 1)
        r_cap = np.linspace(0.05, R_out, n_seg + 1)
        e0 = np.vstack(
            [
                np.column_stack([np.full(n_seg, R_out), z_side[:-1]]),
                np.column_stack([r_cap[:-1], np.zeros(n_seg)]),
                np.column_stack([r_cap[:-1], np.full(n_seg, H)]),
            ]
        )
        e1 = np.vstack(
            [
                np.column_stack([np.full(n_seg, R_out), z_side[1:]]),
                np.column_stack([r_cap[1:], np.zeros(n_seg)]),
                np.column_stack([r_cap[1:], np.full(n_seg, H)]),
            ]
        )
        nrm = np.vstack(
            [
                np.tile([-1.0, 0.0], (n_seg, 1)),
                np.tile([0.0, 1.0], (n_seg, 1)),
                np.tile([0.0, -1.0], (n_seg, 1)),
            ]
        )
        areas = 2.0 * np.pi * (0.5 * (e0[:, 0] + e1[:, 0])) * np.linalg.norm(e1 - e0, axis=1)

        F_open = view_factor_axisymmetric_closed(e0, e1, nrm, n_quad=3)
        assert np.all(F_open >= -1e-14)
        AF = areas[:, None] * F_open
        assert np.allclose(AF, AF.T, rtol=1e-12, atol=1e-13)
        assert np.allclose(F_open.sum(axis=1), 1.0, atol=0.04)

        baffle = Polygon([(0.15, 0.55), (0.65, 0.55), (0.65, 0.62), (0.15, 0.62)])
        sides = segments_from_polygons([baffle])
        F_occ = view_factor_axisymmetric_closed(e0, e1, nrm, occluders=sides, n_quad=3)
        assert np.all(F_occ >= -1e-14)
        AF_occ = areas[:, None] * F_occ
        assert np.allclose(AF_occ, AF_occ.T, rtol=1e-12, atol=1e-13)
        # Baffle strictly reduces cap-to-cap view factor
        assert F_occ[n_seg : 2 * n_seg, 2 * n_seg :].sum() < F_open[n_seg : 2 * n_seg, 2 * n_seg :].sum()
    finally:
        jax.config.update("jax_enable_x64", prev)
