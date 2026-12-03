"""Parity tests for the optional NVIDIA Warp BVH geometric-query backend."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial import Delaunay

from jno.domain.mesh_utils import MeshUtils
from jno.utils.solver import _warp_geom
from jno.utils.solver.contact_search import project_points
from jno.utils.solver.fem_adapt import _locate_in_cells

pytestmark = pytest.mark.skipif(not _warp_geom.warp_available(), reason="warp-lang not installed")


def _with_mode(monkeypatch, mode: str):
    monkeypatch.setenv("JNO_WARP", mode)


def test_project_points_2d_matches_host(monkeypatch):
    rng = np.random.default_rng(1)
    n = 40
    xs = np.linspace(0.0, 2.0, n)
    pts = np.column_stack([xs, 0.1 * np.sin(3.0 * xs)])
    facets = np.column_stack([np.arange(n - 1), np.arange(1, n)])
    q = rng.uniform(-0.2, 2.2, size=(120, 2))
    q[:, 1] += 0.05
    nrm_q = np.tile([0.0, -1.0], (len(q), 1))

    for cap in (None, 0.25):
        _with_mode(monkeypatch, "0")
        ref = project_points(q, facets, pts, nrm_q, capture=cap)
        _with_mode(monkeypatch, "1")
        got = project_points(q, facets, pts, nrm_q, capture=cap)
        assert np.array_equal(got[3], ref[3])
        act = ref[3]
        assert np.array_equal(got[0][act], ref[0][act])
        assert np.allclose(got[1][act], ref[1][act], atol=1e-13, rtol=1e-13)
        assert np.allclose(got[2], ref[2], atol=1e-13, rtol=1e-13)
        assert np.all(got[1][~act] == 0.0)


def test_project_points_3d_and_self_contact_matches_host(monkeypatch):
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
    q = rng.uniform(-0.1, 1.1, size=(150, 3))
    q[:, 2] = 0.15 * rng.uniform(-1.0, 1.0, size=150)
    nrm_q = np.tile([0.0, 0.0, -1.0], (len(q), 1))
    mn = np.tile([0.0, 0.0, 1.0], (len(facets), 1))
    mn[: len(facets) // 2, 2] = -1.0
    excl = [facets[i % len(facets)][:2] for i in range(len(q))]

    for cap in (None, 0.3):
        _with_mode(monkeypatch, "0")
        ref = project_points(q, facets, pts, nrm_q, capture=cap, exclude_nodes=excl, main_normals=mn)
        _with_mode(monkeypatch, "1")
        got = project_points(q, facets, pts, nrm_q, capture=cap, exclude_nodes=excl, main_normals=mn)
        assert np.array_equal(got[3], ref[3])
        act = ref[3]
        assert np.allclose(got[2], ref[2], atol=1e-13, rtol=1e-13)
        # On active points, interpolated surface points match even if tied on a shared edge
        p_ref = np.einsum("qk,qkd->qd", ref[1][act], pts[ref[0][act]])
        p_got = np.einsum("qk,qkd->qd", got[1][act], pts[got[0][act]])
        assert np.allclose(p_got, p_ref, atol=1e-13)
        assert np.all(got[1][~act] == 0.0)


def test_locate_in_cells_2d_and_3d_matches_host(monkeypatch):
    rng = np.random.default_rng(3)
    pts2 = rng.uniform(0.0, 1.0, size=(80, 2))
    cells2 = np.asarray(Delaunay(pts2).simplices, dtype=np.int64)
    q2 = np.vstack([rng.uniform(0.05, 0.95, size=(120, 2)), np.array([[-0.2, 0.5], [1.2, 1.1]])])

    _with_mode(monkeypatch, "0")
    c_ref, w_ref, r_ref, in_ref = _locate_in_cells(pts2, cells2, q2, tol=1e-9, k=12)
    _with_mode(monkeypatch, "1")
    c_got, w_got, r_got, in_got = _locate_in_cells(pts2, cells2, q2, tol=1e-9, k=12)
    assert np.array_equal(in_got, in_ref)
    # Reconstructed coordinates agree to machine precision even on shared edges
    p_ref = np.einsum("qk,qkd->qd", w_ref, pts2[cells2[c_ref]])
    p_got = np.einsum("qk,qkd->qd", w_got, pts2[cells2[c_got]])
    assert np.allclose(p_got[in_got], p_ref[in_got], atol=1e-13)
    assert np.allclose(w_got[~in_got], w_ref[~in_got], atol=1e-13)

    pts3 = rng.uniform(0.0, 1.0, size=(70, 3))
    cells3 = np.asarray(Delaunay(pts3).simplices, dtype=np.int64)
    q3 = np.vstack([rng.uniform(0.1, 0.9, size=(100, 3)), np.array([[-0.3, 0.5, 0.5], [1.3, 1.2, 0.5]])])

    _with_mode(monkeypatch, "0")
    c3_ref, w3_ref, r3_ref, in3_ref = _locate_in_cells(pts3, cells3, q3, tol=1e-9, k=12)
    _with_mode(monkeypatch, "1")
    c3_got, w3_got, r3_got, in3_got = _locate_in_cells(pts3, cells3, q3, tol=1e-9, k=12)
    # BVH finds all interior points (including skinny tets where centroid cKDTree k=12 can miss)
    assert np.all(in3_got >= in3_ref)
    assert in3_got[:-2].sum() >= 90
    assert not np.any(in3_got[-2:])
    p3_ref = np.einsum("qk,qkd->qd", w3_ref, pts3[cells3[c3_ref]])
    p3_got = np.einsum("qk,qkd->qd", w3_got, pts3[cells3[c3_got]])
    both = in3_got & in3_ref
    assert np.allclose(p3_got[both], p3_ref[both], atol=1e-13)
    # Points found by BVH truly lie inside their reported cell and reconstruct q3
    assert np.all(w3_got[in3_got] >= -1e-9)
    assert np.allclose(p3_got[in3_got], q3[in3_got], atol=1e-13)
    assert np.allclose(w3_got[~in3_got], w3_ref[~in3_got], atol=1e-13)


def test_visibility_raytrace_2d_matches_host(monkeypatch):
    # Include both axis-aligned segments (square) and non-convex star polygon
    sq_pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0], [0.0, 0.5]])
    sq_edges = np.column_stack([np.arange(len(sq_pts)), (np.arange(len(sq_pts)) + 1) % len(sq_pts)])

    th = np.linspace(0.0, 2.0 * np.pi, 90, endpoint=False)
    r = 1.0 + 0.35 * np.cos(5.0 * th)
    star_pts = np.column_stack([r * np.cos(th), r * np.sin(th)])
    star_edges = np.column_stack([np.arange(90), (np.arange(90) + 1) % 90])

    for pts, edges in ((sq_pts, sq_edges), (star_pts, star_edges)):
        _with_mode(monkeypatch, "0")
        vm_ref = np.asarray(MeshUtils.get_visibility_matrix_raytrace(pts, edges))
        _with_mode(monkeypatch, "1")
        vm_got = np.asarray(MeshUtils.get_visibility_matrix_raytrace(pts, edges))
        assert np.array_equal(vm_got, vm_ref)


def test_locate_in_quad_and_hex_cells_matches_host(monkeypatch):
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
            # VTK cyclic order: (0,0), (1,0), (1,1), (0,1)
            quads.append([i * nx + j, (i + 1) * nx + j, (i + 1) * nx + (j + 1), i * nx + (j + 1)])
    cells2 = np.asarray(quads, dtype=np.int64)
    q2 = np.vstack([rng.uniform(0.05, 0.95, size=(120, 2)), np.array([[-0.1, 0.5], [1.15, 0.8]])])

    _with_mode(monkeypatch, "0")
    c_ref, w_ref, r_ref, in_ref = _locate_in_cells(pts2, cells2, q2, tol=1e-9, k=12)
    _with_mode(monkeypatch, "1")
    c_got, w_got, r_got, in_got = _locate_in_cells(pts2, cells2, q2, tol=1e-9, k=12)
    assert np.array_equal(in_got, in_ref)
    assert np.allclose(r_got[in_got], r_ref[in_got], atol=1e-11)
    assert np.allclose(w_got, w_ref, atol=1e-11)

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

    _with_mode(monkeypatch, "0")
    c3_ref, w3_ref, r3_ref, in3_ref = _locate_in_cells(pts3, cells3, q3, tol=1e-9, k=12)
    _with_mode(monkeypatch, "1")
    c3_got, w3_got, r3_got, in3_got = _locate_in_cells(pts3, cells3, q3, tol=1e-9, k=12)
    assert np.array_equal(in3_got, in3_ref)
    assert np.allclose(r3_got[in3_got], r3_ref[in3_got], atol=1e-11)
    assert np.allclose(w3_got, w3_ref, atol=1e-11)


def test_coupling_transfer_stencil_matches_host(monkeypatch):
    from jno._coupling.transfer import Interface, consistent, mixed_mass

    xs = np.linspace(0.0, 1.0, 25)
    pts_s = np.column_stack([xs, 0.02 * np.sin(2.0 * np.pi * xs)])
    fac_s = np.column_stack([np.arange(24), np.arange(1, 25)])
    iface_s = Interface(nodes=np.arange(25), points=pts_s, facets=fac_s, weights=np.ones(25) / 25)

    xt = np.linspace(0.0, 1.0, 33)
    pts_t = np.column_stack([xt, 0.02 * np.sin(2.0 * np.pi * xt)])
    fac_t = np.column_stack([np.arange(32), np.arange(1, 33)])
    iface_t = Interface(nodes=np.arange(33), points=pts_t, facets=fac_t, weights=np.ones(33) / 33)

    _with_mode(monkeypatch, "0")
    H_ref = consistent(iface_t, iface_s).toarray()
    M_ref = mixed_mass(iface_t, iface_s).toarray()
    _with_mode(monkeypatch, "1")
    H_got = consistent(iface_t, iface_s).toarray()
    M_got = mixed_mass(iface_t, iface_s).toarray()
    assert np.allclose(H_got, H_ref, atol=1e-13)
    assert np.allclose(M_got, M_ref, atol=1e-13)


def test_nonnodal_field_at_points_matches_host(monkeypatch):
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
        fem = jno.fem([jno.np.inner(ui, vi, n_contract=1) - (xi * vi[0] + yi * vi[1])])
        sol = fem.solve()

        rng = np.random.default_rng(12)
        qpts = rng.uniform(0.05, 0.95, size=(60, 2))
        topo = d._fem_nonnodal_topology
        pts, cells, dm = np.asarray(d.mesh.points)[:, :2], topo["cells"], topo["dofmap"]

        _with_mode(monkeypatch, "0")
        val_ref = np.asarray(nonnodal_field_at_points(pts, cells, dm, sol, qpts))
        _with_mode(monkeypatch, "1")
        val_got = np.asarray(nonnodal_field_at_points(pts, cells, dm, sol, qpts))
        assert np.allclose(val_got, val_ref, atol=1e-13)

        with pytest.raises(ValueError, match="outside the mesh"):
            nonnodal_field_at_points(pts, cells, dm, sol, np.array([[2.5, 0.5]]))
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_reconnect_variable_radius_pairs_matches_host(monkeypatch):
    from scipy.spatial import cKDTree

    from jno.utils.solver._warp_geom import variable_radius_pairs_2d_warp
    from jno.utils.solver.fem_adapt import _boundary_edges_from_triangles
    from jno.utils.solver.reconnect import _manage_nodes

    rng = np.random.default_rng(15)
    pts = rng.uniform(0.0, 1.0, size=(250, 2))
    cells = np.asarray(Delaunay(pts).simplices, dtype=np.int64)
    # Graded target size across the domain (10x variation)
    hv = 0.02 + 0.18 * pts[:, 0]
    r_node = 0.5 * 0.55 * hv

    got_pairs = {tuple(map(int, p)) for p in variable_radius_pairs_2d_warp(pts, r_node)}
    raw_pairs = cKDTree(pts).query_pairs(float(2.0 * r_node.max()), output_type="ndarray")
    ref_pairs = {(int(i), int(j)) for i, j in raw_pairs if np.linalg.norm(pts[i] - pts[j]) <= r_node[i] + r_node[j]}
    assert got_pairs == ref_pairs

    _with_mode(monkeypatch, "0")
    ref = _manage_nodes(pts, cells, hv, long_f=1.5, short_f=0.55, max_growth=0.25)
    _with_mode(monkeypatch, "1")
    got = _manage_nodes(pts, cells, hv, long_f=1.5, short_f=0.55, max_growth=0.25)
    assert got[1] == ref[1]  # identical midpoint insertions
    # Boundary vertices preserved identically
    bnd_idx = np.unique(_boundary_edges_from_triangles(cells))
    assert np.allclose(got[0][: len(bnd_idx)], ref[0][: len(bnd_idx)])


def test_peec_near_block_matches_host(monkeypatch):
    import jno
    from jno.utils.solver.peec import bar_filaments, near_block

    fil = bar_filaments(jno.shape.box(0, 0, 0, 0.040, 0.020, 0.001), size=(0.004, 0.004, 0.001), sigma=5.8e7)
    g_static = lambda r: 1.0 / r  # noqa: E731
    g_custom = lambda r: np.exp(-5.0 * r) / (r + 1e-4)  # noqa: E731

    for g_fn in (g_static, g_custom):
        _with_mode(monkeypatch, "0")
        r0, c0, v0 = near_block(fil, g_fn, mu_scale=1e-7, reach=2.0)
        _with_mode(monkeypatch, "1")
        r1, c1, v1 = near_block(fil, g_fn, mu_scale=1e-7, reach=2.0)

        # cKDTree.query_pairs returns a Python set (unordered); compare sorted canonical (r, c) entries
        ord0 = np.lexsort((c0, r0))
        ord1 = np.lexsort((c1, r1))
        assert np.array_equal(r1[ord1], r0[ord0])
        assert np.array_equal(c1[ord1], c0[ord0])
        assert np.allclose(v1[ord1], v0[ord0], rtol=1e-12, atol=1e-15)


def test_enclosure_solid_polygon_2d_and_3d_matches_host(monkeypatch):
    import jax
    from shapely.geometry import Polygon

    from jno.domain.enclosure import (
        _chord_blocked,
        _chord_test_setup,
        _solid_polygon_visibility,
        _solid_polygon_visibility_3d,
    )

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        # 2-D solid MultiPolygon including an interior hole and concave baffle
        poly_hole = Polygon(
            [(0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8)],
            holes=[[(0.35, 0.35), (0.65, 0.35), (0.65, 0.65), (0.35, 0.65)]],
        )
        baffle = Polygon([(1.1, 0.1), (1.2, 0.1), (1.2, 0.9), (1.1, 0.9)])

        class _DummyDom:
            _source_regions = {"hole_solid": poly_hole, "baffle": baffle}

        rng = np.random.default_rng(21)
        th = np.linspace(0.0, 2.0 * np.pi, 70, endpoint=False)
        mids = np.vstack(
            [
                np.column_stack([0.5 + 0.45 * np.cos(th), 0.5 + 0.45 * np.sin(th)]),
                np.column_stack([0.5 + 0.12 * np.cos(th[:20]), 0.5 + 0.12 * np.sin(th[:20])]),
                np.column_stack([1.35 + 0.05 * rng.standard_normal(20), np.linspace(0.1, 0.9, 20)]),
            ]
        )
        normals = np.zeros_like(mids)
        normals[:, 0] = 1.0
        lengths = np.full(len(mids), 0.02)
        tags = np.array(["hole_solid"] * 90 + ["baffle"] * 20)

        _with_mode(monkeypatch, "0")
        vm2_ref = _solid_polygon_visibility(_DummyDom(), tags, mids, normals, lengths)
        _with_mode(monkeypatch, "1")
        vm2_got = _solid_polygon_visibility(_DummyDom(), tags, mids, normals, lengths)
        assert np.array_equal(vm2_got, vm2_ref)

        # 3-D axisymmetric visibility + direct _chord_blocked including grazing rays near thin seed disc
        thin_seed = Polygon([(0.05, 0.498), (0.55, 0.498), (0.55, 0.502), (0.05, 0.502)])
        dom3 = type("_Dom3", (), {"_source_regions": {"seed": thin_seed}})()
        r_pts = np.linspace(0.08, 0.75, 48)
        z_pts = np.concatenate([np.full(24, 0.495), np.full(24, 0.505)])  # skimming / crossing thin disc
        P3 = np.column_stack([r_pts, z_pts])
        phi = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        tags3 = np.array(["seed"] * len(P3))

        _with_mode(monkeypatch, "0")
        vm3_ref = _solid_polygon_visibility_3d(dom3, tags3, P3, np.full(len(P3), 0.01), phi)
        _with_mode(monkeypatch, "1")
        vm3_got = _solid_polygon_visibility_3d(dom3, tags3, P3, np.full(len(P3), 0.01), phi)
        assert np.array_equal(vm3_got, vm3_ref)

        sdf, depth = _chord_test_setup([thin_seed], thin_seed, r_pts, z_pts)
        cp, sp = np.cos(phi[:8])[None, :], np.sin(phi[:8])[None, :]
        _with_mode(monkeypatch, "0")
        cb_ref = _chord_blocked(
            sdf, r_pts[:20, None], z_pts[:20, None], r_pts[20:40, None], z_pts[20:40, None], cp, sp, depth
        )
        _with_mode(monkeypatch, "1")
        cb_got = _chord_blocked(
            sdf, r_pts[:20, None], z_pts[:20, None], r_pts[20:40, None], z_pts[20:40, None], cp, sp, depth
        )
        assert np.array_equal(cb_got, cb_ref)
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_mortar_rows_3d_planar_and_curved_matches_host(monkeypatch):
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

    # Non-matching planar grids (7x7 vs 10x10) concatenated into one node table
    pts_s, s_fc = _grid_tris(7, lambda x, y: np.zeros_like(x))
    pts_m, m_fc = _grid_tris(10, lambda x, y: np.zeros_like(x))
    m_fc_off = m_fc + len(pts_s)
    pts_all = np.vstack([pts_s, pts_m])
    loc = pts_all[:, :2]

    _with_mode(monkeypatch, "0")
    rows_ref = _mortar_rows_3d(s_fc, m_fc_off, loc, span=1.0)
    _with_mode(monkeypatch, "1")
    rows_got = _mortar_rows_3d(s_fc, m_fc_off, loc, span=1.0)
    assert set(rows_got.keys()) == set(rows_ref.keys())
    for k in rows_ref:
        d_ref = dict(rows_ref[k])
        d_got = dict(rows_got[k])
        assert set(d_got.keys()) == set(d_ref.keys())
        for nid in d_ref:
            assert np.isclose(d_got[nid], d_ref[nid], rtol=1e-12, atol=1e-13)

    # Curved 3-D surface (smooth dome z = 0.15 * sin(pi*x) * sin(pi*y))
    pts_sc, _ = _grid_tris(7, lambda x, y: 0.15 * np.sin(np.pi * x) * np.sin(np.pi * y))
    pts_mc, _ = _grid_tris(10, lambda x, y: 0.15 * np.sin(np.pi * x) * np.sin(np.pi * y))
    pts_curved = np.vstack([pts_sc, pts_mc])

    _with_mode(monkeypatch, "0")
    c_ref = _mortar_rows_3d(s_fc, m_fc_off, loc, span=1.0, pts3=pts_curved)
    _with_mode(monkeypatch, "1")
    c_got = _mortar_rows_3d(s_fc, m_fc_off, loc, span=1.0, pts3=pts_curved)
    assert set(c_got.keys()) == set(c_ref.keys())
    for k in c_ref:
        d_ref = dict(c_ref[k])
        d_got = dict(c_got[k])
        assert set(d_got.keys()) == set(d_ref.keys())
        for nid in d_ref:
            assert np.isclose(d_got[nid], d_ref[nid], rtol=1e-12, atol=1e-13)

    # Hole detection raises identical ValueError
    with pytest.raises(ValueError, match="HOLE in the main face"):
        _mortar_rows_3d(s_fc, m_fc_off[:-4], loc, span=1.0)


def test_project_points_jax_jit_and_while_loop_matches_host(monkeypatch):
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

        _with_mode(monkeypatch, "1")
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

        # Also verify execution inside jax.lax.while_loop (compiled contact round pattern)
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

        k_out, q_fin, g0_fin = march_loop(jnp.asarray(q), jnp.asarray(pts), jnp.asarray(nrm_q))
        assert int(k_out) == 3
        ref_last = project_points(q + np.array([0.0, 0.0, 0.02]), facets, pts, nrm_q, capture=0.35)
        assert np.allclose(np.asarray(g0_fin), ref_last[2], atol=1e-13)

        # Verify op.repair_contact_jax inside @jax.jit matches op.repair_contact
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


def test_fem_periodic_preprocessing_and_peec_helpers_match_host(monkeypatch):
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
    _with_mode(monkeypatch, "0")
    idx_ref, d_ref = _nearest_in_interface(s_loc, m_loc)
    _with_mode(monkeypatch, "1")
    idx_got, d_got = _nearest_in_interface(s_loc, m_loc)
    assert np.array_equal(idx_got, idx_ref)
    assert np.allclose(d_got, d_ref, atol=1e-14)

    # 2. _main_covers_secondary_3d + collocated quad periodic weights
    def _quad_grid(n):
        xs = np.linspace(0.0, 1.0, n)
        X, Y = np.meshgrid(xs, xs, indexing="ij")
        pts = np.column_stack([X.ravel(), Y.ravel(), np.zeros(n * n)])
        quads = []
        tris = []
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

    _with_mode(monkeypatch, "0")
    cov_ref = _main_covers_secondary_3d(t_s_off, t_m, loc2)
    cov_hole_ref = _main_covers_secondary_3d(t_s_off, t_m[:-2], loc2)
    _with_mode(monkeypatch, "1")
    assert _main_covers_secondary_3d(t_s_off, t_m, loc2) == cov_ref
    assert _main_covers_secondary_3d(t_s_off, t_m[:-2], loc2) == cov_hole_ref

    # Collocated quad interface through build_periodic_prolongation
    m_ids = np.arange(len(p_m))
    s_ids = np.arange(off, len(pts_all))
    bmap = {"m": m_ids, "s": s_ids}
    fmap = {"m": q_m, "s": q_s_off}
    _with_mode(monkeypatch, "0")
    pc_ref = build_periodic_prolongation(pts_all, [("m", "s")], bmap, facets=fmap)
    _with_mode(monkeypatch, "1")
    pc_got = build_periodic_prolongation(pts_all, [("m", "s")], bmap, facets=fmap)
    assert pc_got["coupling"] == pc_ref["coupling"]
    p_ref_d = np.asarray(pc_ref["P_node"].todense() if hasattr(pc_ref["P_node"], "todense") else pc_ref["P_node"])
    p_got_d = np.asarray(pc_got["P_node"].todense() if hasattr(pc_got["P_node"], "todense") else pc_got["P_node"])
    assert np.allclose(p_got_d, p_ref_d, atol=1e-11)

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

    _with_mode(monkeypatch, "0")
    inc0, nd0 = _join_contacts(inc, nodes, bounds, owners)
    _with_mode(monkeypatch, "1")
    inc1, nd1 = _join_contacts(inc, nodes, bounds, owners)
    assert np.array_equal(inc1.toarray(), inc0.toarray())
    assert np.allclose(nd1, nd0, atol=1e-15)

    pos_all = rng.uniform(0.0, 0.05, size=(300, 3))
    grp_all = np.repeat(np.arange(100), 3)
    ri = np.arange(0, 90)
    rj = np.arange(90, 300)
    _with_mode(monkeypatch, "0")
    kn0 = _counted_knear(pos_all, grp_all, ri, rj, 3.0)
    _with_mode(monkeypatch, "1")
    kn1 = _counted_knear(pos_all, grp_all, ri, rj, 3.0)
    assert kn1 == kn0


def test_boundary_region_and_closed_view_factors_match_host(monkeypatch):
    import jax
    from shapely.geometry import Polygon

    from jno.domain.boundary_region import BoundaryRegion
    from jno.domain.view_factor_closed import segments_from_polygons, view_factor_axisymmetric_closed

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        rng = np.random.default_rng(51)

        # 1. BoundaryRegion.contains_points: 2-D edges, 3-D triangles, 3-D quads
        xs = np.linspace(0.0, 1.0, 11)
        edges = np.stack(
            [np.column_stack([xs[:-1], np.zeros(10)]), np.column_stack([xs[1:], np.zeros(10)])],
            axis=1,
        )
        reg2 = BoundaryRegion.from_facets("bot", 2, edges.reshape(-1, 2), edges, tol=1e-8)
        q2 = np.vstack([np.column_stack([rng.uniform(0.0, 1.0, 30), np.zeros(30)]), rng.uniform(-0.1, 1.1, size=(40, 2))])
        _with_mode(monkeypatch, "0")
        h2_ref = reg2.contains_points(q2)
        _with_mode(monkeypatch, "1")
        h2_got = reg2.contains_points(q2)
        assert np.array_equal(h2_got, h2_ref)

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
            _with_mode(monkeypatch, "0")
            h3_ref = reg3.contains_points(q3)
            _with_mode(monkeypatch, "1")
            h3_got = reg3.contains_points(q3)
            assert np.array_equal(h3_got, h3_ref)

        # 2. view_factor_axisymmetric_closed (cylindrical cavity with inner ring occluder)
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
        baffle = Polygon([(0.15, 0.55), (0.65, 0.55), (0.65, 0.62), (0.15, 0.62)])
        sides = segments_from_polygons([baffle])

        _with_mode(monkeypatch, "0")
        F_ref = view_factor_axisymmetric_closed(e0, e1, nrm, occluders=sides, n_quad=3)
        _with_mode(monkeypatch, "1")
        F_got = view_factor_axisymmetric_closed(e0, e1, nrm, occluders=sides, n_quad=3)
        assert np.allclose(F_got, F_ref, rtol=1e-11, atol=1e-12)
    finally:
        jax.config.update("jax_enable_x64", prev)
