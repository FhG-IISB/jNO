"""Warp CUDA/CPU kernels for :mod:`jno.utils.solver._warp_geom` (imported lazily)."""

import os
from typing import Tuple

os.environ.setdefault("WARP_ENABLE_MEMPOOLS_AT_INIT", "0")

import warp as wp  # noqa: E402

wp.config.enable_mempools_at_init = False
wp.config.log_level = wp.LOG_WARNING
wp.init()
wp.set_module_options({"enable_backward": False})

vec6d = wp.types.vector(length=6, dtype=wp.float64)
vec8d = wp.types.vector(length=8, dtype=wp.float64)
vec16d = wp.types.vector(length=16, dtype=wp.float64)
vec32d = wp.types.vector(length=32, dtype=wp.float64)
mat6x6d = wp.types.matrix(shape=(6, 6), dtype=wp.float64)
mat12x2d = wp.types.matrix(shape=(12, 2), dtype=wp.float64)


@wp.func
def _closest_segment_2d(
    x: wp.vec2d,
    a: wp.vec2d,
    b: wp.vec2d,
) -> Tuple[wp.vec2d, wp.float64, wp.float64]:
    ab = b - a
    dd = wp.dot(ab, ab)
    denom = wp.where(dd < wp.float64(1e-300), wp.float64(1.0), dd)
    t = wp.clamp(wp.dot(x - a, ab) / denom, wp.float64(0.0), wp.float64(1.0))
    p = a + t * ab
    d = wp.length(p - x)
    return p, t, d


@wp.func
def _closest_segment_3d(
    x: wp.vec3d,
    a: wp.vec3d,
    b: wp.vec3d,
) -> Tuple[wp.vec3d, wp.float64, wp.float64]:
    ab = b - a
    dd = wp.dot(ab, ab)
    denom = wp.where(dd < wp.float64(1e-300), wp.float64(1.0), dd)
    t = wp.clamp(wp.dot(x - a, ab) / denom, wp.float64(0.0), wp.float64(1.0))
    p = a + t * ab
    d = wp.length(p - x)
    return p, t, d


@wp.func
def _closest_triangle_3d(
    x: wp.vec3d,
    a: wp.vec3d,
    b: wp.vec3d,
    c: wp.vec3d,
) -> Tuple[wp.vec3d, wp.vec3d, wp.float64]:
    ab = b - a
    ac = c - a
    nrm = wp.cross(ab, ac)
    n2 = wp.dot(nrm, nrm)
    n2s = wp.where(n2 < wp.float64(1e-300), wp.float64(1.0), n2)
    ap = x - a
    l2 = wp.dot(wp.cross(ab, ap), nrm) / n2s
    l1 = wp.dot(wp.cross(ap, ac), nrm) / n2s
    l0 = wp.float64(1.0) - l1 - l2
    if l0 >= wp.float64(-1e-12) and l1 >= wp.float64(-1e-12) and l2 >= wp.float64(-1e-12):
        p = l0 * a + l1 * b + l2 * c
        return p, wp.vec3d(l0, l1, l2), wp.length(p - x)

    p0, t0, d0 = _closest_segment_3d(x, a, b)
    best_d = d0
    best_p = p0
    best_b = wp.vec3d(wp.float64(1.0) - t0, t0, wp.float64(0.0))

    p1, t1, d1 = _closest_segment_3d(x, b, c)
    if d1 < best_d:
        best_d = d1
        best_p = p1
        best_b = wp.vec3d(wp.float64(0.0), wp.float64(1.0) - t1, t1)

    p2, t2, d2 = _closest_segment_3d(x, c, a)
    if d2 < best_d:
        best_d = d2
        best_p = p2
        best_b = wp.vec3d(t2, wp.float64(0.0), wp.float64(1.0) - t2)

    return best_p, best_b, best_d


@wp.func
def _is_excluded(
    q_idx: int,
    f_idx: int,
    facets: wp.array2d[wp.int32],
    k_cols: int,
    excl_off: wp.array[wp.int32],
    excl_ids: wp.array[wp.int32],
) -> bool:
    lo = excl_off[q_idx]
    hi = excl_off[q_idx + 1]
    if lo >= hi:
        return False
    for c in range(k_cols):
        nid = facets[f_idx, c]
        for pos in range(lo, hi):
            if excl_ids[pos] == nid:
                return True
    return False


@wp.kernel(enable_backward=False)
def project_2d_kernel(
    bvh_id: wp.uint64,
    query: wp.array[wp.vec2d],
    q_nrm: wp.array[wp.vec2d],
    pts: wp.array[wp.vec2d],
    facets: wp.array2d[wp.int32],
    k_cols: int,
    has_mn: int,
    m_nrm: wp.array[wp.vec2d],
    has_excl: int,
    excl_off: wp.array[wp.int32],
    excl_ids: wp.array[wp.int32],
    capture: wp.float64,
    r0: wp.float64,
    max_r: wp.float64,
    pad_f32: wp.float32,
    out_idx: wp.array[wp.int32],
    out_dist: wp.array[wp.float64],
    out_p: wp.array[wp.vec2d],
    out_loc: wp.array[wp.float64],
    out_found: wp.array[wp.int32],
):
    qid = wp.tid()
    x = query[qid]
    nq = q_nrm[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(0.0))

    best_d = wp.float64(1e300)
    best_f = int(0)
    best_p = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    best_t = wp.float64(0.0)
    found = int(0)

    if capture >= wp.float64(0.0):
        rad = wp.float32(capture) + pad_f32
        q = wp.bvh_query_sphere(bvh_id, x32, rad)
        f = int(0)
        while wp.bvh_query_next(q, f):
            if has_mn != 0:
                if wp.dot(m_nrm[f], nq) >= wp.float64(0.0):
                    continue
            if has_excl != 0:
                if _is_excluded(qid, f, facets, k_cols, excl_off, excl_ids):
                    continue
            a = pts[facets[f, 0]]
            b = pts[facets[f, 1]]
            p, t, d = _closest_segment_2d(x, a, b)
            if found == 0 or d < best_d or (d == best_d and f < best_f):
                best_d = d
                best_f = f
                best_p = p
                best_t = t
                found = 1
    else:
        r = r0
        while True:
            q = wp.bvh_query_sphere(bvh_id, x32, wp.float32(r) + pad_f32)
            f = int(0)
            while wp.bvh_query_next(q, f):
                if has_mn != 0:
                    if wp.dot(m_nrm[f], nq) >= wp.float64(0.0):
                        continue
                if has_excl != 0:
                    if _is_excluded(qid, f, facets, k_cols, excl_off, excl_ids):
                        continue
                a = pts[facets[f, 0]]
                b = pts[facets[f, 1]]
                p, t, d = _closest_segment_2d(x, a, b)
                if found == 0 or d < best_d or (d == best_d and f < best_f):
                    best_d = d
                    best_f = f
                    best_p = p
                    best_t = t
                    found = 1
            if (found != 0 and best_d <= r) or r >= max_r:
                break
            r = wp.min(r * wp.float64(2.0), max_r)

    out_idx[qid] = best_f
    out_dist[qid] = best_d
    out_p[qid] = best_p
    out_loc[qid] = best_t
    out_found[qid] = found


@wp.kernel(enable_backward=False)
def project_3d_kernel(
    bvh_id: wp.uint64,
    query: wp.array[wp.vec3d],
    q_nrm: wp.array[wp.vec3d],
    pts: wp.array[wp.vec3d],
    facets: wp.array2d[wp.int32],
    k_cols: int,
    has_mn: int,
    m_nrm: wp.array[wp.vec3d],
    has_excl: int,
    excl_off: wp.array[wp.int32],
    excl_ids: wp.array[wp.int32],
    capture: wp.float64,
    r0: wp.float64,
    max_r: wp.float64,
    pad_f32: wp.float32,
    out_idx: wp.array[wp.int32],
    out_dist: wp.array[wp.float64],
    out_p: wp.array[wp.vec3d],
    out_loc: wp.array[wp.vec3d],
    out_found: wp.array[wp.int32],
):
    qid = wp.tid()
    x = query[qid]
    nq = q_nrm[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(x[2]))

    best_d = wp.float64(1e300)
    best_f = int(0)
    best_p = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    best_b = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    found = int(0)

    if capture >= wp.float64(0.0):
        rad = wp.float32(capture) + pad_f32
        q = wp.bvh_query_sphere(bvh_id, x32, rad)
        f = int(0)
        while wp.bvh_query_next(q, f):
            if has_mn != 0:
                if wp.dot(m_nrm[f], nq) >= wp.float64(0.0):
                    continue
            if has_excl != 0:
                if _is_excluded(qid, f, facets, k_cols, excl_off, excl_ids):
                    continue
            a = pts[facets[f, 0]]
            b = pts[facets[f, 1]]
            c = pts[facets[f, 2]]
            p, bary, d = _closest_triangle_3d(x, a, b, c)
            if found == 0 or d < best_d or (d == best_d and f < best_f):
                best_d = d
                best_f = f
                best_p = p
                best_b = bary
                found = 1
    else:
        r = r0
        while True:
            q = wp.bvh_query_sphere(bvh_id, x32, wp.float32(r) + pad_f32)
            f = int(0)
            while wp.bvh_query_next(q, f):
                if has_mn != 0:
                    if wp.dot(m_nrm[f], nq) >= wp.float64(0.0):
                        continue
                if has_excl != 0:
                    if _is_excluded(qid, f, facets, k_cols, excl_off, excl_ids):
                        continue
                a = pts[facets[f, 0]]
                b = pts[facets[f, 1]]
                c = pts[facets[f, 2]]
                p, bary, d = _closest_triangle_3d(x, a, b, c)
                if found == 0 or d < best_d or (d == best_d and f < best_f):
                    best_d = d
                    best_f = f
                    best_p = p
                    best_b = bary
                    found = 1
            if (found != 0 and best_d <= r) or r >= max_r:
                break
            r = wp.min(r * wp.float64(2.0), max_r)

    out_idx[qid] = best_f
    out_dist[qid] = best_d
    out_p[qid] = best_p
    out_loc[qid] = best_b
    out_found[qid] = found


@wp.kernel(enable_backward=False)
def locate_tri_2d_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec2d],
    cells: wp.array2d[wp.int32],
    qpts: wp.array[wp.vec2d],
    tol: wp.float64,
    pad_f32: wp.float32,
    out_cell: wp.array[wp.int32],
    out_w: wp.array[wp.vec3d],
    out_inside: wp.array[wp.int32],
):
    qid = wp.tid()
    x = qpts[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(0.0))
    pv = wp.vec3(pad_f32, pad_f32, wp.float32(1.0))
    q = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)

    c = int(0)
    best_c = int(0)
    best_w = wp.vec3d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0))
    best_min = wp.float64(-1e300)
    inside = int(0)

    while wp.bvh_query_next(q, c):
        v0 = pts[cells[c, 0]]
        e1 = pts[cells[c, 1]] - v0
        e2 = pts[cells[c, 2]] - v0
        rhs = x - v0
        det = e1[0] * e2[1] - e1[1] * e2[0]
        if wp.abs(det) <= wp.float64(1e-300):
            continue
        l1 = (rhs[0] * e2[1] - rhs[1] * e2[0]) / det
        l2 = (e1[0] * rhs[1] - e1[1] * rhs[0]) / det
        l0 = wp.float64(1.0) - l1 - l2
        m = wp.min(l0, wp.min(l1, l2))
        if m >= -tol:
            best_c = c
            best_w = wp.vec3d(l0, l1, l2)
            inside = 1
            break
        if m > best_min:
            best_min = m
            best_c = c
            best_w = wp.vec3d(l0, l1, l2)

    out_cell[qid] = best_c
    out_w[qid] = best_w
    out_inside[qid] = inside


@wp.kernel(enable_backward=False)
def locate_tet_3d_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec3d],
    cells: wp.array2d[wp.int32],
    qpts: wp.array[wp.vec3d],
    tol: wp.float64,
    pad_f32: wp.float32,
    out_cell: wp.array[wp.int32],
    out_w: wp.array[wp.vec4d],
    out_inside: wp.array[wp.int32],
):
    qid = wp.tid()
    x = qpts[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(x[2]))
    pv = wp.vec3(pad_f32, pad_f32, pad_f32)
    q = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)

    c = int(0)
    best_c = int(0)
    best_w = wp.vec4d(wp.float64(1.0), wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    best_min = wp.float64(-1e300)
    inside = int(0)

    while wp.bvh_query_next(q, c):
        v0 = pts[cells[c, 0]]
        e1 = pts[cells[c, 1]] - v0
        e2 = pts[cells[c, 2]] - v0
        e3 = pts[cells[c, 3]] - v0
        rhs = x - v0
        c23 = wp.cross(e2, e3)
        det = wp.dot(e1, c23)
        if wp.abs(det) <= wp.float64(1e-300):
            continue
        l1 = wp.dot(rhs, c23) / det
        l2 = wp.dot(e1, wp.cross(rhs, e3)) / det
        l3 = wp.dot(e1, wp.cross(e2, rhs)) / det
        l0 = wp.float64(1.0) - l1 - l2 - l3
        m = wp.min(wp.min(l0, l1), wp.min(l2, l3))
        if m >= -tol:
            best_c = c
            best_w = wp.vec4d(l0, l1, l2, l3)
            inside = 1
            break
        if m > best_min:
            best_min = m
            best_c = c
            best_w = wp.vec4d(l0, l1, l2, l3)

    out_cell[qid] = best_c
    out_w[qid] = best_w
    out_inside[qid] = inside


@wp.kernel(enable_backward=False)
def visibility_2d_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec2d],
    edges: wp.array2d[wp.int32],
    pad_f32: wp.float32,
    out_vm: wp.array2d[wp.float32],
):
    i, j = wp.tid()
    if i >= j:
        return
    A = pts[i]
    B = pts[j]
    AB = B - A
    a32 = wp.vec3(wp.float32(A[0]), wp.float32(A[1]), wp.float32(0.0))
    d32 = wp.vec3(wp.float32(AB[0]), wp.float32(AB[1]), wp.float32(0.0))
    q = wp.bvh_query_capsule(bvh_id, a32, d32, pad_f32)

    e = int(0)
    vis = wp.float32(1.0)
    eps = wp.float64(1e-10)
    one_m_eps = wp.float64(1.0) - eps
    while wp.bvh_query_next(q, e, wp.float32(1.0 + 1e-4)):
        e0 = edges[e, 0]
        e1 = edges[e, 1]
        if e0 == i or e1 == i or e0 == j or e1 == j:
            continue
        P0 = pts[e0]
        P1 = pts[e1]
        ed = P1 - P0
        denom = AB[0] * ed[1] - AB[1] * ed[0]
        if wp.abs(denom) < wp.float64(1e-12):
            continue
        diff = P0 - A
        t_seg = (diff[0] * ed[1] - diff[1] * ed[0]) / denom
        if t_seg <= eps or t_seg >= one_m_eps:
            continue
        t_edge = (diff[0] * AB[1] - diff[1] * AB[0]) / denom
        if t_edge > eps and t_edge < one_m_eps:
            vis = wp.float32(0.0)
            break

    out_vm[i, j] = vis
    out_vm[j, i] = vis


@wp.kernel(enable_backward=False)
def locate_quad_2d_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec2d],
    cells_b: wp.array2d[wp.int32],
    qpts: wp.array[wp.vec2d],
    tol: wp.float64,
    pad_f32: wp.float32,
    iters: int,
    out_cell: wp.array[wp.int32],
    out_w: wp.array2d[wp.float64],
    out_xi: wp.array[wp.vec2d],
    out_inside: wp.array[wp.int32],
):
    qid = wp.tid()
    x = qpts[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(0.0))
    pv = wp.vec3(pad_f32, pad_f32, wp.float32(1.0))
    q = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)

    c = int(0)
    best_c = int(0)
    best_u = wp.float64(0.5)
    best_v = wp.float64(0.5)
    inside = int(0)

    while wp.bvh_query_next(q, c):
        p0 = pts[cells_b[c, 0]]
        p1 = pts[cells_b[c, 1]]
        p2 = pts[cells_b[c, 2]]
        p3 = pts[cells_b[c, 3]]
        u = wp.float64(0.5)
        v = wp.float64(0.5)
        for _it in range(iters):
            omu = wp.float64(1.0) - u
            omv = wp.float64(1.0) - v
            a0 = omv * p0 + v * p2
            a1 = omv * p1 + v * p3
            r = (omu * a0 + u * a1) - x
            ju = a1 - a0
            jv = (omu * p2 + u * p3) - (omu * p0 + u * p1)
            det = ju[0] * jv[1] - ju[1] * jv[0]
            if wp.abs(det) > wp.float64(1e-300):
                du = (r[0] * jv[1] - r[1] * jv[0]) / det
                dv = (ju[0] * r[1] - ju[1] * r[0]) / det
                u = wp.clamp(u - du, wp.float64(-1.0), wp.float64(2.0))
                v = wp.clamp(v - dv, wp.float64(-1.0), wp.float64(2.0))
        su = wp.min(wp.min(u, wp.float64(1.0) - u), wp.float64(0.0))
        sv = wp.min(wp.min(v, wp.float64(1.0) - v), wp.float64(0.0))
        if su + sv >= -tol:
            best_c = c
            best_u = u
            best_v = v
            inside = 1
            break

    omu = wp.float64(1.0) - best_u
    omv = wp.float64(1.0) - best_v
    out_cell[qid] = best_c
    out_xi[qid] = wp.vec2d(best_u, best_v)
    out_w[qid, 0] = omu * omv
    out_w[qid, 1] = best_u * omv
    out_w[qid, 2] = omu * best_v
    out_w[qid, 3] = best_u * best_v
    out_inside[qid] = inside


@wp.kernel(enable_backward=False)
def locate_hex_3d_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec3d],
    cells_b: wp.array2d[wp.int32],
    qpts: wp.array[wp.vec3d],
    tol: wp.float64,
    pad_f32: wp.float32,
    iters: int,
    out_cell: wp.array[wp.int32],
    out_w: wp.array2d[wp.float64],
    out_xi: wp.array[wp.vec3d],
    out_inside: wp.array[wp.int32],
):
    qid = wp.tid()
    x = qpts[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(x[2]))
    pv = wp.vec3(pad_f32, pad_f32, pad_f32)
    q = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)

    c = int(0)
    best_c = int(0)
    best_u = wp.float64(0.5)
    best_v = wp.float64(0.5)
    best_w_c = wp.float64(0.5)
    inside = int(0)

    while wp.bvh_query_next(q, c):
        p0 = pts[cells_b[c, 0]]
        p1 = pts[cells_b[c, 1]]
        p2 = pts[cells_b[c, 2]]
        p3 = pts[cells_b[c, 3]]
        p4 = pts[cells_b[c, 4]]
        p5 = pts[cells_b[c, 5]]
        p6 = pts[cells_b[c, 6]]
        p7 = pts[cells_b[c, 7]]
        u = wp.float64(0.5)
        v = wp.float64(0.5)
        w = wp.float64(0.5)
        for _it in range(iters):
            omu = wp.float64(1.0) - u
            omv = wp.float64(1.0) - v
            omw = wp.float64(1.0) - w
            q00 = omw * p0 + w * p4
            q10 = omw * p1 + w * p5
            q01 = omw * p2 + w * p6
            q11 = omw * p3 + w * p7
            c0 = omv * q00 + v * q01
            c1 = omv * q10 + v * q11
            r = (omu * c0 + u * c1) - x
            ju = c1 - c0
            jv = omu * (q01 - q00) + u * (q11 - q10)
            z0 = omv * (omu * p0 + u * p1) + v * (omu * p2 + u * p3)
            z1 = omv * (omu * p4 + u * p5) + v * (omu * p6 + u * p7)
            jw = z1 - z0
            cvw = wp.cross(jv, jw)
            det = wp.dot(ju, cvw)
            if wp.abs(det) > wp.float64(1e-300):
                du = wp.dot(r, cvw) / det
                dv = wp.dot(ju, wp.cross(r, jw)) / det
                dw = wp.dot(ju, wp.cross(jv, r)) / det
                u = wp.clamp(u - du, wp.float64(-1.0), wp.float64(2.0))
                v = wp.clamp(v - dv, wp.float64(-1.0), wp.float64(2.0))
                w = wp.clamp(w - dw, wp.float64(-1.0), wp.float64(2.0))
        su = wp.min(wp.min(u, wp.float64(1.0) - u), wp.float64(0.0))
        sv = wp.min(wp.min(v, wp.float64(1.0) - v), wp.float64(0.0))
        sw = wp.min(wp.min(w, wp.float64(1.0) - w), wp.float64(0.0))
        if su + sv + sw >= -tol:
            best_c = c
            best_u = u
            best_v = v
            best_w_c = w
            inside = 1
            break

    omu = wp.float64(1.0) - best_u
    omv = wp.float64(1.0) - best_v
    omw = wp.float64(1.0) - best_w_c
    out_cell[qid] = best_c
    out_xi[qid] = wp.vec3d(best_u, best_v, best_w_c)
    out_w[qid, 0] = omu * omv * omw
    out_w[qid, 1] = best_u * omv * omw
    out_w[qid, 2] = omu * best_v * omw
    out_w[qid, 3] = best_u * best_v * omw
    out_w[qid, 4] = omu * omv * best_w_c
    out_w[qid, 5] = best_u * omv * best_w_c
    out_w[qid, 6] = omu * best_v * best_w_c
    out_w[qid, 7] = best_u * best_v * best_w_c
    out_inside[qid] = inside


@wp.kernel(enable_backward=False)
def close_pairs_2d_count_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec2d],
    radii: wp.array[wp.float64],
    pad_f32: wp.float32,
    counts: wp.array[wp.int32],
):
    i = wp.tid()
    xi = pts[i]
    ri = radii[i]
    r32 = wp.float32(ri) + pad_f32
    x32 = wp.vec3(wp.float32(xi[0]), wp.float32(xi[1]), wp.float32(0.0))
    pv = wp.vec3(r32, r32, wp.float32(1.0))
    q = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)
    j = int(0)
    cnt = int(0)
    while wp.bvh_query_next(q, j):
        if j <= i:
            continue
        if wp.length(xi - pts[j]) <= ri + radii[j]:
            cnt += 1
    counts[i] = cnt


@wp.kernel(enable_backward=False)
def close_pairs_2d_fill_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec2d],
    radii: wp.array[wp.float64],
    pad_f32: wp.float32,
    offsets: wp.array[wp.int32],
    out_pairs: wp.array2d[wp.int32],
):
    i = wp.tid()
    xi = pts[i]
    ri = radii[i]
    r32 = wp.float32(ri) + pad_f32
    x32 = wp.vec3(wp.float32(xi[0]), wp.float32(xi[1]), wp.float32(0.0))
    pv = wp.vec3(r32, r32, wp.float32(1.0))
    q = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)
    j = int(0)
    pos = offsets[i]
    while wp.bvh_query_next(q, j):
        if j <= i:
            continue
        if wp.length(xi - pts[j]) <= ri + radii[j]:
            out_pairs[pos, 0] = i
            out_pairs[pos, 1] = j
            pos += 1


# ---------------------------------------------------------------------------
# Item 5: 3-D close pairs & PEEC fused q x q filament quadrature
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def close_pairs_3d_count_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec3d],
    radii: wp.array[wp.float64],
    pad_f32: wp.float32,
    counts: wp.array[wp.int32],
):
    i = wp.tid()
    xi = pts[i]
    ri = radii[i]
    r32 = wp.float32(ri) + pad_f32
    x32 = wp.vec3(wp.float32(xi[0]), wp.float32(xi[1]), wp.float32(xi[2]))
    pv = wp.vec3(r32, r32, r32)
    q = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)
    j = int(0)
    cnt = int(0)
    while wp.bvh_query_next(q, j):
        if j <= i:
            continue
        if wp.length(xi - pts[j]) <= ri + radii[j]:
            cnt += 1
    counts[i] = cnt


@wp.kernel(enable_backward=False)
def close_pairs_3d_fill_kernel(
    bvh_id: wp.uint64,
    pts: wp.array[wp.vec3d],
    radii: wp.array[wp.float64],
    pad_f32: wp.float32,
    offsets: wp.array[wp.int32],
    out_pairs: wp.array2d[wp.int32],
):
    i = wp.tid()
    xi = pts[i]
    ri = radii[i]
    r32 = wp.float32(ri) + pad_f32
    x32 = wp.vec3(wp.float32(xi[0]), wp.float32(xi[1]), wp.float32(xi[2]))
    pv = wp.vec3(r32, r32, r32)
    q = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)
    j = int(0)
    pos = offsets[i]
    while wp.bvh_query_next(q, j):
        if j <= i:
            continue
        if wp.length(xi - pts[j]) <= ri + radii[j]:
            out_pairs[pos, 0] = i
            out_pairs[pos, 1] = j
            pos += 1


@wp.kernel(enable_backward=False)
def peec_near_1_over_r_kernel(
    P3: wp.array2d[wp.vec3d],
    M3: wp.array2d[wp.vec3d],
    pairs: wp.array2d[wp.int32],
    q_pts: int,
    scale: wp.float64,
    out: wp.array[wp.float64],
):
    p = wp.tid()
    a = pairs[p, 0]
    b = pairs[p, 1]
    acc = wp.float64(0.0)
    for i in range(q_pts):
        pa_i = P3[a, i]
        ma_i = M3[a, i]
        row_sum = wp.float64(0.0)
        for j in range(q_pts):
            r = wp.length(pa_i - P3[b, j])
            row_sum += wp.dot(ma_i, M3[b, j]) / r
        acc += row_sum
    out[p] = scale * acc


@wp.kernel(enable_backward=False)
def peec_near_helmholtz_kernel(
    P3: wp.array2d[wp.vec3d],
    M3: wp.array2d[wp.vec3d],
    pairs: wp.array2d[wp.int32],
    q_pts: int,
    alpha_re: wp.float64,
    alpha_im: wp.float64,
    scale_re: wp.float64,
    scale_im: wp.float64,
    out_re: wp.array[wp.float64],
    out_im: wp.array[wp.float64],
):
    p = wp.tid()
    a = pairs[p, 0]
    b = pairs[p, 1]
    acc_re = wp.float64(0.0)
    acc_im = wp.float64(0.0)
    for i in range(q_pts):
        pa_i = P3[a, i]
        ma_i = M3[a, i]
        row_re = wp.float64(0.0)
        row_im = wp.float64(0.0)
        for j in range(q_pts):
            r = wp.length(pa_i - P3[b, j])
            w = wp.dot(ma_i, M3[b, j]) * wp.exp(alpha_re * r) / r
            ang = alpha_im * r
            row_re += w * wp.cos(ang)
            row_im += w * wp.sin(ang)
        acc_re += row_re
        acc_im += row_im
    out_re[p] = scale_re * acc_re - scale_im * acc_im
    out_im[p] = scale_re * acc_im + scale_im * acc_re


# ---------------------------------------------------------------------------
# Item 6: Enclosure 2-D solid-polygon visibility & 3-D axisymmetric SDF trace
# ---------------------------------------------------------------------------


@wp.func
def _sdf_probe(
    sdf: wp.array2d[wp.float64],
    nr: int,
    nz: int,
    r0: wp.float64,
    z0: wp.float64,
    cell: wp.float64,
    depth: wp.float64,
    r: wp.float64,
    z: wp.float64,
) -> wp.float64:
    fr = (r - r0) / cell
    fz = (z - z0) / cell
    ir = wp.int32(fr)
    iz = wp.int32(fz)
    if ir >= 0 and ir < nr and iz >= 0 and iz < nz:
        return sdf[ir, iz] + depth
    return wp.float64(1e300)


@wp.func
def _trace_chord_3d(
    sdf: wp.array2d[wp.float64],
    nr: int,
    nz: int,
    r0: wp.float64,
    z0: wp.float64,
    cell: wp.float64,
    depth: wp.float64,
    max_iter: int,
    ri: wp.float64,
    zi: wp.float64,
    rj: wp.float64,
    zj: wp.float64,
    cphi: wp.float64,
    sphi: wp.float64,
) -> int:
    dx = rj * cphi - ri
    dy = rj * sphi
    dz = zj - zi
    L = wp.sqrt(dx * dx + dy * dy + dz * dz)
    Lsafe = wp.max(L, wp.float64(1e-300))
    if Lsafe <= wp.float64(1e-12):
        return 0
    min_step = wp.float64(0.5) * cell / Lsafe
    t = wp.float64(0.0)
    k = int(0)
    while k < max_iter:
        x = ri + t * dx
        y = t * dy
        z = zi + t * dz
        g = _sdf_probe(sdf, nr, nz, r0, z0, cell, depth, wp.sqrt(x * x + y * y), z)
        if g <= wp.float64(0.0):
            return 1
        t = t + wp.max(g / Lsafe, min_step)
        if t >= wp.float64(1.0):
            return 0
        k += 1

    # Grazing fallback: dense 1-cell scan of remaining chord (capped at 20000 steps)
    step = cell / Lsafe
    for s in range(1, 20001):
        tt = wp.min(t + wp.float64(s) * step, wp.float64(1.0))
        x = ri + tt * dx
        y = tt * dy
        z = zi + tt * dz
        if _sdf_probe(sdf, nr, nz, r0, z0, cell, depth, wp.sqrt(x * x + y * y), z) <= wp.float64(0.0):
            return 1
        if tt >= wp.float64(1.0):
            break
    return 0


@wp.kernel(enable_backward=False)
def chord_blocked_1d_kernel(
    sdf: wp.array2d[wp.float64],
    nr: int,
    nz: int,
    r0: wp.float64,
    z0: wp.float64,
    cell: wp.float64,
    depth: wp.float64,
    max_iter: int,
    ri: wp.array[wp.float64],
    zi: wp.array[wp.float64],
    rj: wp.array[wp.float64],
    zj: wp.array[wp.float64],
    cphi: wp.array[wp.float64],
    sphi: wp.array[wp.float64],
    out_blocked: wp.array[wp.uint8],
):
    tid = wp.tid()
    hit = _trace_chord_3d(
        sdf,
        nr,
        nz,
        r0,
        z0,
        cell,
        depth,
        max_iter,
        ri[tid],
        zi[tid],
        rj[tid],
        zj[tid],
        cphi[tid],
        sphi[tid],
    )
    out_blocked[tid] = wp.uint8(hit)


@wp.kernel(enable_backward=False)
def visibility_3d_grid_kernel(
    sdf: wp.array2d[wp.float64],
    nr: int,
    nz: int,
    r0: wp.float64,
    z0: wp.float64,
    cell: wp.float64,
    depth: wp.float64,
    max_iter: int,
    r: wp.array[wp.float64],
    z: wp.array[wp.float64],
    cphi: wp.array[wp.float64],
    sphi: wp.array[wp.float64],
    out_vis: wp.array3d[wp.uint8],
):
    i, j, k = wp.tid()
    hit = _trace_chord_3d(
        sdf,
        nr,
        nz,
        r0,
        z0,
        cell,
        depth,
        max_iter,
        r[i],
        z[i],
        r[j],
        z[j],
        cphi[k],
        sphi[k],
    )
    out_vis[i, j, k] = wp.uint8(1 - hit)


@wp.func
def _point_in_closed_poly(
    bvh_id: wp.uint64,
    seg_a: wp.array[wp.vec2d],
    seg_b: wp.array[wp.vec2d],
    x: wp.vec2d,
    max_x_dir_f32: wp.float32,
    pad_f32: wp.float32,
    on_tol: wp.float64,
) -> int:
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(0.0))
    pv = wp.vec3(pad_f32, pad_f32, wp.float32(1.0))
    qa = wp.bvh_query_aabb(bvh_id, x32 - pv, x32 + pv)
    e = int(0)
    while wp.bvh_query_next(qa, e):
        _p, _t, d = _closest_segment_2d(x, seg_a[e], seg_b[e])
        if d <= on_tol:
            return 1

    qr = wp.bvh_query_capsule(bvh_id, x32, wp.vec3(max_x_dir_f32, wp.float32(0.0), wp.float32(0.0)), pad_f32)
    crossings = int(0)
    e = int(0)
    while wp.bvh_query_next(qr, e, wp.float32(1.0 + 1e-4)):
        a = seg_a[e]
        b = seg_b[e]
        ca = a[1] > x[1]
        cb = b[1] > x[1]
        if ca != cb:
            x_int = a[0] + (x[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if x_int > x[0]:
                crossings += 1
    return crossings & 1


@wp.kernel(enable_backward=False)
def points_in_closed_poly_kernel(
    bvh_id: wp.uint64,
    seg_a: wp.array[wp.vec2d],
    seg_b: wp.array[wp.vec2d],
    pts: wp.array[wp.vec2d],
    max_x_dir_f32: wp.float32,
    pad_f32: wp.float32,
    on_tol: wp.float64,
    out_in: wp.array[wp.int32],
):
    i = wp.tid()
    out_in[i] = _point_in_closed_poly(bvh_id, seg_a, seg_b, pts[i], max_x_dir_f32, pad_f32, on_tol)


@wp.kernel(enable_backward=False)
def solid_poly_vis_2d_kernel(
    bvh_id: wp.uint64,
    seg_a: wp.array[wp.vec2d],
    seg_b: wp.array[wp.vec2d],
    pts: wp.array[wp.vec2d],
    p_inside: wp.array[wp.int32],
    tol: wp.float64,
    max_x_dir_f32: wp.float32,
    pad_f32: wp.float32,
    on_tol: wp.float64,
    out_vm: wp.array2d[wp.float64],
):
    i, j = wp.tid()
    if i == j:
        out_vm[i, i] = wp.float64(0.0)
        return
    if i > j:
        return

    A = pts[i]
    B = pts[j]
    AB = B - A
    L = wp.length(AB)
    if L <= tol:
        out_vm[i, j] = wp.float64(1.0)
        out_vm[j, i] = wp.float64(1.0)
        return

    a32 = wp.vec3(wp.float32(A[0]), wp.float32(A[1]), wp.float32(0.0))
    d32 = wp.vec3(wp.float32(AB[0]), wp.float32(AB[1]), wp.float32(0.0))
    q = wp.bvh_query_capsule(bvh_id, a32, d32, pad_f32)

    ts = vec32d()
    ts[0] = wp.float64(0.0)
    n_ev = int(1)
    overflow = int(0)
    e = int(0)
    L2 = L * L

    while wp.bvh_query_next(q, e, wp.float32(1.0 + 1e-4)):
        Q0 = seg_a[e]
        Q1 = seg_b[e]
        ed = Q1 - Q0
        el = wp.length(ed)
        denom = AB[0] * ed[1] - AB[1] * ed[0]
        diff = Q0 - A
        if wp.abs(denom) > wp.float64(1e-13) * L * el:
            t_seg = (diff[0] * ed[1] - diff[1] * ed[0]) / denom
            t_edge = (diff[0] * AB[1] - diff[1] * AB[0]) / denom
            if (
                t_seg >= wp.float64(-1e-11)
                and t_seg <= wp.float64(1.0 + 1e-11)
                and t_edge >= wp.float64(-1e-11)
                and t_edge <= wp.float64(1.0 + 1e-11)
            ):
                tc = wp.clamp(t_seg, wp.float64(0.0), wp.float64(1.0))
                if n_ev < 31:
                    ts[n_ev] = tc
                    n_ev += 1
                else:
                    overflow = 1
        else:
            perp = wp.abs(diff[0] * AB[1] - diff[1] * AB[0]) / L
            if perp <= on_tol:
                t0 = wp.clamp(wp.dot(Q0 - A, AB) / L2, wp.float64(0.0), wp.float64(1.0))
                t1 = wp.clamp(wp.dot(Q1 - A, AB) / L2, wp.float64(0.0), wp.float64(1.0))
                if n_ev + 1 < 31:
                    ts[n_ev] = t0
                    ts[n_ev + 1] = t1
                    n_ev += 2
                else:
                    overflow = 1

    if overflow != 0:
        out_vm[i, j] = wp.float64(-1.0)
        out_vm[j, i] = wp.float64(-1.0)
        return

    if n_ev == 1:
        vis_fast = wp.where(p_inside[i] != 0, wp.float64(0.0), wp.float64(1.0))
        out_vm[i, j] = vis_fast
        out_vm[j, i] = vis_fast
        return

    ts[n_ev] = wp.float64(1.0)
    n_ev += 1

    # Insertion sort ts[0 .. n_ev - 1]
    for s_idx in range(1, n_ev):
        key = ts[s_idx]
        p_idx = s_idx - 1
        while p_idx >= 0 and ts[p_idx] > key:
            ts[p_idx + 1] = ts[p_idx]
            p_idx -= 1
        ts[p_idx + 1] = key

    inside_len = wp.float64(0.0)
    min_seg = wp.float64(1e-11) * tol
    for r in range(n_ev - 1):
        seg_l = (ts[r + 1] - ts[r]) * L
        if seg_l <= min_seg:
            continue
        mid = A + (wp.float64(0.5) * (ts[r] + ts[r + 1])) * AB
        if _point_in_closed_poly(bvh_id, seg_a, seg_b, mid, max_x_dir_f32, pad_f32, on_tol) != 0:
            inside_len += seg_l
            if inside_len > tol:
                break

    vis = wp.where(inside_len > tol, wp.float64(0.0), wp.float64(1.0))
    out_vm[i, j] = vis
    out_vm[j, i] = vis


# ---------------------------------------------------------------------------
# Item 7: 3-D Mortar Sutherland-Hodgman surface clipping & quadrature
# ---------------------------------------------------------------------------


@wp.func
def _tri_signed_area_2d(p0: wp.vec2d, p1: wp.vec2d, p2: wp.vec2d) -> wp.float64:
    return wp.float64(0.5) * (
        (p0[0] * p1[1] - p1[0] * p0[1]) + (p1[0] * p2[1] - p2[0] * p1[1]) + (p2[0] * p0[1] - p0[0] * p2[1])
    )


@wp.func
def _clip_convex_tri_2d(
    s0: wp.vec2d,
    s1: wp.vec2d,
    s2: wp.vec2d,
    m0: wp.vec2d,
    m1: wp.vec2d,
    m2: wp.vec2d,
) -> Tuple[mat12x2d, int]:
    sa_s = _tri_signed_area_2d(s0, s1, s2)
    cs0 = s0
    cs1 = s1
    cs2 = s2
    if sa_s < wp.float64(0.0):
        cs0 = s2
        cs2 = s0

    sa_m = _tri_signed_area_2d(m0, m1, m2)
    cm0 = m0
    cm1 = m1
    cm2 = m2
    if sa_m < wp.float64(0.0):
        cm0 = m2
        cm2 = m0

    buf_a = mat12x2d()
    buf_b = mat12x2d()
    buf_a[0, 0] = cs0[0]
    buf_a[0, 1] = cs0[1]
    buf_a[1, 0] = cs1[0]
    buf_a[1, 1] = cs1[1]
    buf_a[2, 0] = cs2[0]
    buf_a[2, 1] = cs2[1]
    n_cur = int(3)

    for edge_i in range(3):
        if n_cur < 3:
            return buf_a, 0
        a = cm0
        b = cm1
        if edge_i == 1:
            a = cm1
            b = cm2
        elif edge_i == 2:
            a = cm2
            b = cm0
        ex = b[0] - a[0]
        ey = b[1] - a[1]
        n_next = int(0)
        for j in range(n_cur):
            jp = n_cur - 1 if j == 0 else j - 1
            px = buf_a[jp, 0]
            py = buf_a[jp, 1]
            qx = buf_a[j, 0]
            qy = buf_a[j, 1]
            sp = ex * (py - a[1]) - ey * (px - a[0])
            sq = ex * (qy - a[1]) - ey * (qx - a[0])
            if sq >= wp.float64(0.0):
                if sp < wp.float64(0.0):
                    alpha = sp / (sp - sq)
                    buf_b[n_next, 0] = px + (qx - px) * alpha
                    buf_b[n_next, 1] = py + (qy - py) * alpha
                    n_next += 1
                buf_b[n_next, 0] = qx
                buf_b[n_next, 1] = qy
                n_next += 1
            elif sp >= wp.float64(0.0):
                alpha = sp / (sp - sq)
                buf_b[n_next, 0] = px + (qx - px) * alpha
                buf_b[n_next, 1] = py + (qy - py) * alpha
                n_next += 1
        for c_idx in range(n_next):
            buf_a[c_idx, 0] = buf_b[c_idx, 0]
            buf_a[c_idx, 1] = buf_b[c_idx, 1]
        n_cur = n_next

    if n_cur < 3:
        return buf_a, 0
    return buf_a, n_cur


@wp.func
def _clip_overlap_area(
    s0: wp.vec2d,
    s1: wp.vec2d,
    s2: wp.vec2d,
    m0: wp.vec2d,
    m1: wp.vec2d,
    m2: wp.vec2d,
    area_tol: wp.float64,
) -> Tuple[wp.float64, int]:
    poly, n_poly = _clip_convex_tri_2d(s0, s1, s2, m0, m1, m2)
    if n_poly < 3:
        return wp.float64(0.0), 0
    cov = wp.float64(0.0)
    has_sub = int(0)
    p0 = wp.vec2d(poly[0, 0], poly[0, 1])
    for i in range(1, n_poly - 1):
        p1 = wp.vec2d(poly[i, 0], poly[i, 1])
        p2 = wp.vec2d(poly[i + 1, 0], poly[i + 1, 1])
        a_sub = wp.abs(_tri_signed_area_2d(p0, p1, p2))
        if a_sub > area_tol:
            cov += a_sub
            has_sub = 1
    return cov, has_sub


@wp.func
def _tri_bary_pt_2d(x: wp.vec2d, v0: wp.vec2d, v1: wp.vec2d, v2: wp.vec2d) -> wp.vec3d:
    e1 = v1 - v0
    e2 = v2 - v0
    rhs = x - v0
    det = e1[0] * e2[1] - e1[1] * e2[0]
    l1 = (rhs[0] * e2[1] - rhs[1] * e2[0]) / det
    l2 = (e1[0] * rhs[1] - e1[1] * rhs[0]) / det
    return wp.vec3d(wp.float64(1.0) - l1 - l2, l1, l2)


@wp.func
def _eval_tri_shape_vec(bary: wp.vec3d, k: int) -> vec6d:
    l0 = bary[0]
    l1 = bary[1]
    l2 = bary[2]
    res = vec6d()
    if k == 3:
        res[0] = l0
        res[1] = l1
        res[2] = l2
    else:
        res[0] = l0 * (wp.float64(2.0) * l0 - wp.float64(1.0))
        res[1] = l1 * (wp.float64(2.0) * l1 - wp.float64(1.0))
        res[2] = l2 * (wp.float64(2.0) * l2 - wp.float64(1.0))
        res[3] = wp.float64(4.0) * l0 * l1
        res[4] = wp.float64(4.0) * l1 * l2
        res[5] = wp.float64(4.0) * l2 * l0
    return res


@wp.kernel(enable_backward=False)
def mortar_3d_count_planar_kernel(
    bvh_id: wp.uint64,
    sv_all: wp.array2d[wp.vec2d],
    valid_e: wp.array[wp.int32],
    mv_all: wp.array2d[wp.vec2d],
    m_lo: wp.array[wp.vec2d],
    m_hi: wp.array[wp.vec2d],
    area_tol: wp.float64,
    pad_f32: wp.float32,
    out_covered: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
):
    e = wp.tid()
    if valid_e[e] == 0:
        out_covered[e] = wp.float64(0.0)
        out_counts[e] = 0
        return
    s0 = sv_all[e, 0]
    s1 = sv_all[e, 1]
    s2 = sv_all[e, 2]
    slo_x = wp.min(s0[0], wp.min(s1[0], s2[0]))
    slo_y = wp.min(s0[1], wp.min(s1[1], s2[1]))
    shi_x = wp.max(s0[0], wp.max(s1[0], s2[0]))
    shi_y = wp.max(s0[1], wp.max(s1[1], s2[1]))

    q = wp.bvh_query_aabb(
        bvh_id,
        wp.vec3(wp.float32(slo_x) - pad_f32, wp.float32(slo_y) - pad_f32, wp.float32(-1.0)),
        wp.vec3(wp.float32(shi_x) + pad_f32, wp.float32(shi_y) + pad_f32, wp.float32(1.0)),
    )
    f = int(0)
    cov_tot = wp.float64(0.0)
    cnt = int(0)
    while wp.bvh_query_next(q, f):
        mlo = m_lo[f]
        mhi = m_hi[f]
        if mlo[0] > shi_x or mlo[1] > shi_y or mhi[0] < slo_x or mhi[1] < slo_y:
            continue
        cov, has_sub = _clip_overlap_area(s0, s1, s2, mv_all[f, 0], mv_all[f, 1], mv_all[f, 2], area_tol)
        if has_sub != 0:
            cov_tot += cov
            cnt += 1
    out_covered[e] = cov_tot
    out_counts[e] = cnt


@wp.kernel(enable_backward=False)
def mortar_3d_fill_planar_kernel(
    bvh_id: wp.uint64,
    sv_all: wp.array2d[wp.vec2d],
    valid_e: wp.array[wp.int32],
    mv_all: wp.array2d[wp.vec2d],
    m_lo: wp.array[wp.vec2d],
    m_hi: wp.array[wp.vec2d],
    area_tol: wp.float64,
    pad_f32: wp.float32,
    offsets: wp.array[wp.int32],
    out_pairs: wp.array2d[wp.int32],
):
    e = wp.tid()
    if valid_e[e] == 0:
        return
    s0 = sv_all[e, 0]
    s1 = sv_all[e, 1]
    s2 = sv_all[e, 2]
    slo_x = wp.min(s0[0], wp.min(s1[0], s2[0]))
    slo_y = wp.min(s0[1], wp.min(s1[1], s2[1]))
    shi_x = wp.max(s0[0], wp.max(s1[0], s2[0]))
    shi_y = wp.max(s0[1], wp.max(s1[1], s2[1]))

    q = wp.bvh_query_aabb(
        bvh_id,
        wp.vec3(wp.float32(slo_x) - pad_f32, wp.float32(slo_y) - pad_f32, wp.float32(-1.0)),
        wp.vec3(wp.float32(shi_x) + pad_f32, wp.float32(shi_y) + pad_f32, wp.float32(1.0)),
    )
    f = int(0)
    pos = offsets[e]
    while wp.bvh_query_next(q, f):
        mlo = m_lo[f]
        mhi = m_hi[f]
        if mlo[0] > shi_x or mlo[1] > shi_y or mhi[0] < slo_x or mhi[1] < slo_y:
            continue
        _cov, has_sub = _clip_overlap_area(s0, s1, s2, mv_all[f, 0], mv_all[f, 1], mv_all[f, 2], area_tol)
        if has_sub != 0:
            out_pairs[pos, 0] = e
            out_pairs[pos, 1] = f
            pos += 1


@wp.kernel(enable_backward=False)
def mortar_3d_count_curved_kernel(
    bvh_id: wp.uint64,
    sv_all: wp.array2d[wp.vec2d],
    valid_e: wp.array[wp.int32],
    s_org: wp.array[wp.vec3d],
    s_t1: wp.array[wp.vec3d],
    s_t2: wp.array[wp.vec3d],
    s_cent: wp.array[wp.vec3d],
    s_rad: wp.array[wp.float64],
    m_v3: wp.array2d[wp.vec3d],
    m_cent: wp.array[wp.vec3d],
    area_tol: wp.float64,
    pad_f32: wp.float32,
    out_covered: wp.array[wp.float64],
    out_counts: wp.array[wp.int32],
):
    e = wp.tid()
    if valid_e[e] == 0:
        out_covered[e] = wp.float64(0.0)
        out_counts[e] = 0
        return
    s0 = sv_all[e, 0]
    s1 = sv_all[e, 1]
    s2 = sv_all[e, 2]
    org = s_org[e]
    t1 = s_t1[e]
    t2 = s_t2[e]
    cen = s_cent[e]
    rad = s_rad[e]

    c32 = wp.vec3(wp.float32(cen[0]), wp.float32(cen[1]), wp.float32(cen[2]))
    q = wp.bvh_query_sphere(bvh_id, c32, wp.float32(rad) + pad_f32)
    f = int(0)
    cov_tot = wp.float64(0.0)
    cnt = int(0)
    while wp.bvh_query_next(q, f):
        if wp.length(m_cent[f] - cen) > rad:
            continue
        d0 = m_v3[f, 0] - org
        d1 = m_v3[f, 1] - org
        d2 = m_v3[f, 2] - org
        m0 = wp.vec2d(wp.dot(d0, t1), wp.dot(d0, t2))
        m1 = wp.vec2d(wp.dot(d1, t1), wp.dot(d1, t2))
        m2 = wp.vec2d(wp.dot(d2, t1), wp.dot(d2, t2))
        cov, has_sub = _clip_overlap_area(s0, s1, s2, m0, m1, m2, area_tol)
        if has_sub != 0:
            cov_tot += cov
            cnt += 1
    out_covered[e] = cov_tot
    out_counts[e] = cnt


@wp.kernel(enable_backward=False)
def mortar_3d_fill_curved_kernel(
    bvh_id: wp.uint64,
    sv_all: wp.array2d[wp.vec2d],
    valid_e: wp.array[wp.int32],
    s_org: wp.array[wp.vec3d],
    s_t1: wp.array[wp.vec3d],
    s_t2: wp.array[wp.vec3d],
    s_cent: wp.array[wp.vec3d],
    s_rad: wp.array[wp.float64],
    m_v3: wp.array2d[wp.vec3d],
    m_cent: wp.array[wp.vec3d],
    area_tol: wp.float64,
    pad_f32: wp.float32,
    offsets: wp.array[wp.int32],
    out_pairs: wp.array2d[wp.int32],
):
    e = wp.tid()
    if valid_e[e] == 0:
        return
    s0 = sv_all[e, 0]
    s1 = sv_all[e, 1]
    s2 = sv_all[e, 2]
    org = s_org[e]
    t1 = s_t1[e]
    t2 = s_t2[e]
    cen = s_cent[e]
    rad = s_rad[e]

    c32 = wp.vec3(wp.float32(cen[0]), wp.float32(cen[1]), wp.float32(cen[2]))
    q = wp.bvh_query_sphere(bvh_id, c32, wp.float32(rad) + pad_f32)
    f = int(0)
    pos = offsets[e]
    while wp.bvh_query_next(q, f):
        if wp.length(m_cent[f] - cen) > rad:
            continue
        d0 = m_v3[f, 0] - org
        d1 = m_v3[f, 1] - org
        d2 = m_v3[f, 2] - org
        m0 = wp.vec2d(wp.dot(d0, t1), wp.dot(d0, t2))
        m1 = wp.vec2d(wp.dot(d1, t1), wp.dot(d1, t2))
        m2 = wp.vec2d(wp.dot(d2, t1), wp.dot(d2, t2))
        _cov, has_sub = _clip_overlap_area(s0, s1, s2, m0, m1, m2, area_tol)
        if has_sub != 0:
            out_pairs[pos, 0] = e
            out_pairs[pos, 1] = f
            pos += 1


@wp.kernel(enable_backward=False)
def mortar_3d_quad_pair_kernel(
    pairs: wp.array2d[wp.int32],
    mode_curved: int,
    sv_all: wp.array2d[wp.vec2d],
    mv_all: wp.array2d[wp.vec2d],
    s_org: wp.array[wp.vec3d],
    s_t1: wp.array[wp.vec3d],
    s_t2: wp.array[wp.vec3d],
    m_v3: wp.array2d[wp.vec3d],
    bary_q: wp.array[wp.vec3d],
    w_q: wp.array[wp.float64],
    dual: wp.array2d[wp.float64],
    n_q: int,
    ks: int,
    km: int,
    area_tol: wp.float64,
    out_diag: wp.array2d[wp.float64],
    out_cross: wp.array3d[wp.float64],
):
    p = wp.tid()
    e = pairs[p, 0]
    f = pairs[p, 1]
    s0 = sv_all[e, 0]
    s1 = sv_all[e, 1]
    s2 = sv_all[e, 2]

    m0 = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    m1 = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    m2 = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    if mode_curved == 0:
        m0 = mv_all[f, 0]
        m1 = mv_all[f, 1]
        m2 = mv_all[f, 2]
    else:
        org = s_org[e]
        t1 = s_t1[e]
        t2 = s_t2[e]
        d0 = m_v3[f, 0] - org
        d1 = m_v3[f, 1] - org
        d2 = m_v3[f, 2] - org
        m0 = wp.vec2d(wp.dot(d0, t1), wp.dot(d0, t2))
        m1 = wp.vec2d(wp.dot(d1, t1), wp.dot(d1, t2))
        m2 = wp.vec2d(wp.dot(d2, t1), wp.dot(d2, t2))

    poly, n_poly = _clip_convex_tri_2d(s0, s1, s2, m0, m1, m2)
    d_loc = vec6d()
    c_loc = mat6x6d()

    if n_poly >= 3:
        p0 = wp.vec2d(poly[0, 0], poly[0, 1])
        for sub_i in range(1, n_poly - 1):
            p1 = wp.vec2d(poly[sub_i, 0], poly[sub_i, 1])
            p2 = wp.vec2d(poly[sub_i + 1, 0], poly[sub_i + 1, 1])
            a_sub = wp.abs(_tri_signed_area_2d(p0, p1, p2))
            if a_sub <= area_tol:
                continue
            scale_w = a_sub / wp.float64(0.5)
            for q_idx in range(n_q):
                bq = bary_q[q_idx]
                xq = bq[0] * p0 + bq[1] * p1 + bq[2] * p2
                ns = _eval_tri_shape_vec(_tri_bary_pt_2d(xq, s0, s1, s2), ks)
                nm = _eval_tri_shape_vec(_tri_bary_pt_2d(xq, m0, m1, m2), km)
                wq = w_q[q_idx] * scale_w
                for ii in range(ks):
                    psi_i = wp.float64(0.0)
                    for kk in range(ks):
                        psi_i += ns[kk] * dual[ii, kk]
                    pw = psi_i * wq
                    d_loc[ii] += pw * ns[ii]
                    for jj in range(km):
                        c_loc[ii, jj] += pw * nm[jj]

    for ii in range(ks):
        out_diag[p, ii] = d_loc[ii]
        for jj in range(km):
            out_cross[p, ii, jj] = c_loc[ii, jj]


# ---------------------------------------------------------------------------
# Item 4: Zero-copy JAX FFI contact projection (wp.jax_callable)
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def project_2d_bounds_kernel(
    bvh_id: wp.uint64,
    query: wp.array[wp.vec2d],
    q_nrm: wp.array[wp.vec2d],
    pts: wp.array[wp.vec2d],
    facets: wp.array2d[wp.int32],
    k_cols: int,
    has_mn: int,
    m_nrm: wp.array[wp.vec2d],
    has_excl: int,
    excl_off: wp.array[wp.int32],
    excl_ids: wp.array[wp.int32],
    bounds: wp.array[wp.float64],
    out_idx: wp.array[wp.int32],
    out_dist: wp.array[wp.float64],
    out_p: wp.array[wp.vec2d],
    out_loc: wp.array[wp.float64],
    out_found: wp.array[wp.int32],
):
    qid = wp.tid()
    r0 = bounds[0]
    max_r = bounds[1]
    pad_f32 = wp.float32(bounds[2])
    capture = bounds[3]

    x = query[qid]
    nq = q_nrm[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(0.0))

    best_d = wp.float64(1e300)
    best_f = int(0)
    best_p = wp.vec2d(wp.float64(0.0), wp.float64(0.0))
    best_t = wp.float64(0.0)
    found = int(0)

    if capture >= wp.float64(0.0):
        rad = wp.float32(capture) + pad_f32
        q = wp.bvh_query_sphere(bvh_id, x32, rad)
        f = int(0)
        while wp.bvh_query_next(q, f):
            if has_mn != 0:
                if wp.dot(m_nrm[f], nq) >= wp.float64(0.0):
                    continue
            if has_excl != 0:
                if _is_excluded(qid, f, facets, k_cols, excl_off, excl_ids):
                    continue
            a = pts[facets[f, 0]]
            b = pts[facets[f, 1]]
            p, t, d = _closest_segment_2d(x, a, b)
            if found == 0 or d < best_d or (d == best_d and f < best_f):
                best_d = d
                best_f = f
                best_p = p
                best_t = t
                found = 1
    else:
        r = r0
        while True:
            q = wp.bvh_query_sphere(bvh_id, x32, wp.float32(r) + pad_f32)
            f = int(0)
            while wp.bvh_query_next(q, f):
                if has_mn != 0:
                    if wp.dot(m_nrm[f], nq) >= wp.float64(0.0):
                        continue
                if has_excl != 0:
                    if _is_excluded(qid, f, facets, k_cols, excl_off, excl_ids):
                        continue
                a = pts[facets[f, 0]]
                b = pts[facets[f, 1]]
                p, t, d = _closest_segment_2d(x, a, b)
                if found == 0 or d < best_d or (d == best_d and f < best_f):
                    best_d = d
                    best_f = f
                    best_p = p
                    best_t = t
                    found = 1
            if (found != 0 and best_d <= r) or r >= max_r:
                break
            r = wp.min(r * wp.float64(2.0), max_r)

    out_idx[qid] = best_f
    out_dist[qid] = best_d
    out_p[qid] = best_p
    out_loc[qid] = best_t
    out_found[qid] = found


@wp.kernel(enable_backward=False)
def project_3d_bounds_kernel(
    bvh_id: wp.uint64,
    query: wp.array[wp.vec3d],
    q_nrm: wp.array[wp.vec3d],
    pts: wp.array[wp.vec3d],
    facets: wp.array2d[wp.int32],
    k_cols: int,
    has_mn: int,
    m_nrm: wp.array[wp.vec3d],
    has_excl: int,
    excl_off: wp.array[wp.int32],
    excl_ids: wp.array[wp.int32],
    bounds: wp.array[wp.float64],
    out_idx: wp.array[wp.int32],
    out_dist: wp.array[wp.float64],
    out_p: wp.array[wp.vec3d],
    out_loc: wp.array[wp.vec3d],
    out_found: wp.array[wp.int32],
):
    qid = wp.tid()
    r0 = bounds[0]
    max_r = bounds[1]
    pad_f32 = wp.float32(bounds[2])
    capture = bounds[3]

    x = query[qid]
    nq = q_nrm[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(x[2]))

    best_d = wp.float64(1e300)
    best_f = int(0)
    best_p = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    best_b = wp.vec3d(wp.float64(0.0), wp.float64(0.0), wp.float64(0.0))
    found = int(0)

    if capture >= wp.float64(0.0):
        rad = wp.float32(capture) + pad_f32
        q = wp.bvh_query_sphere(bvh_id, x32, rad)
        f = int(0)
        while wp.bvh_query_next(q, f):
            if has_mn != 0:
                if wp.dot(m_nrm[f], nq) >= wp.float64(0.0):
                    continue
            if has_excl != 0:
                if _is_excluded(qid, f, facets, k_cols, excl_off, excl_ids):
                    continue
            a = pts[facets[f, 0]]
            b = pts[facets[f, 1]]
            c = pts[facets[f, 2]]
            p, bary, d = _closest_triangle_3d(x, a, b, c)
            if found == 0 or d < best_d or (d == best_d and f < best_f):
                best_d = d
                best_f = f
                best_p = p
                best_b = bary
                found = 1
    else:
        r = r0
        while True:
            q = wp.bvh_query_sphere(bvh_id, x32, wp.float32(r) + pad_f32)
            f = int(0)
            while wp.bvh_query_next(q, f):
                if has_mn != 0:
                    if wp.dot(m_nrm[f], nq) >= wp.float64(0.0):
                        continue
                if has_excl != 0:
                    if _is_excluded(qid, f, facets, k_cols, excl_off, excl_ids):
                        continue
                a = pts[facets[f, 0]]
                b = pts[facets[f, 1]]
                c = pts[facets[f, 2]]
                p, bary, d = _closest_triangle_3d(x, a, b, c)
                if found == 0 or d < best_d or (d == best_d and f < best_f):
                    best_d = d
                    best_f = f
                    best_p = p
                    best_b = bary
                    found = 1
            if (found != 0 and best_d <= r) or r >= max_r:
                break
            r = wp.min(r * wp.float64(2.0), max_r)

    out_idx[qid] = best_f
    out_dist[qid] = best_d
    out_p[qid] = best_p
    out_loc[qid] = best_b
    out_found[qid] = found


def _ffi_project_2d(
    lo32: wp.array[wp.vec3],
    hi32: wp.array[wp.vec3],
    query: wp.array[wp.vec2d],
    q_nrm: wp.array[wp.vec2d],
    pts: wp.array[wp.vec2d],
    facets: wp.array2d[wp.int32],
    m_nrm: wp.array[wp.vec2d],
    excl_off: wp.array[wp.int32],
    excl_ids: wp.array[wp.int32],
    bounds: wp.array[wp.float64],
    k_cols: int,
    has_mn: int,
    has_excl: int,
    out_idx: wp.array[wp.int32],
    out_dist: wp.array[wp.float64],
    out_p: wp.array[wp.vec2d],
    out_loc: wp.array[wp.float64],
    out_found: wp.array[wp.int32],
):
    bvh = wp.Bvh(lo32, hi32)
    wp.launch(
        project_2d_bounds_kernel,
        dim=query.shape[0],
        inputs=[
            bvh.id,
            query,
            q_nrm,
            pts,
            facets,
            k_cols,
            has_mn,
            m_nrm,
            has_excl,
            excl_off,
            excl_ids,
            bounds,
            out_idx,
            out_dist,
            out_p,
            out_loc,
            out_found,
        ],
        device=query.device,
    )


def _ffi_project_3d(
    lo32: wp.array[wp.vec3],
    hi32: wp.array[wp.vec3],
    query: wp.array[wp.vec3d],
    q_nrm: wp.array[wp.vec3d],
    pts: wp.array[wp.vec3d],
    facets: wp.array2d[wp.int32],
    m_nrm: wp.array[wp.vec3d],
    excl_off: wp.array[wp.int32],
    excl_ids: wp.array[wp.int32],
    bounds: wp.array[wp.float64],
    k_cols: int,
    has_mn: int,
    has_excl: int,
    out_idx: wp.array[wp.int32],
    out_dist: wp.array[wp.float64],
    out_p: wp.array[wp.vec3d],
    out_loc: wp.array[wp.vec3d],
    out_found: wp.array[wp.int32],
):
    bvh = wp.Bvh(lo32, hi32)
    wp.launch(
        project_3d_bounds_kernel,
        dim=query.shape[0],
        inputs=[
            bvh.id,
            query,
            q_nrm,
            pts,
            facets,
            k_cols,
            has_mn,
            m_nrm,
            has_excl,
            excl_off,
            excl_ids,
            bounds,
            out_idx,
            out_dist,
            out_p,
            out_loc,
            out_found,
        ],
        device=query.device,
    )


_JAX_CALLABLES = None


def get_jax_project_callables():
    """Return cached ``(ffi_2d, ffi_3d)`` ``wp.jax_callable`` wrappers."""
    global _JAX_CALLABLES
    if _JAX_CALLABLES is None:
        _JAX_CALLABLES = (
            wp.jax_callable(_ffi_project_2d, num_outputs=5, graph_mode=wp.JaxCallableGraphMode.NONE),
            wp.jax_callable(_ffi_project_3d, num_outputs=5, graph_mode=wp.JaxCallableGraphMode.NONE),
        )
    return _JAX_CALLABLES


# ---------------------------------------------------------------------------
# Nearest-node lookup (1D/2D/3D padded) & cross-side near-pair counting
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def nearest_node_3d_kernel(
    bvh_id: wp.uint64,
    query: wp.array[wp.vec3d],
    targets: wp.array[wp.vec3d],
    r0: wp.float64,
    max_r: wp.float64,
    pad_f32: wp.float32,
    out_idx: wp.array[wp.int32],
    out_dist: wp.array[wp.float64],
):
    qid = wp.tid()
    x = query[qid]
    x32 = wp.vec3(wp.float32(x[0]), wp.float32(x[1]), wp.float32(x[2]))
    best_d2 = wp.float64(1e300)
    best_j = int(0)
    found = int(0)
    r = r0
    while True:
        q = wp.bvh_query_sphere(bvh_id, x32, wp.float32(r) + pad_f32)
        j = int(0)
        while wp.bvh_query_next(q, j):
            d = targets[j] - x
            d2 = wp.dot(d, d)
            if found == 0 or d2 < best_d2 or (d2 == best_d2 and j < best_j):
                best_d2 = d2
                best_j = j
                found = 1
        if (found != 0 and best_d2 <= r * r) or r >= max_r:
            break
        r = wp.min(r * wp.float64(2.0), max_r)
    out_idx[qid] = best_j
    out_dist[qid] = wp.sqrt(best_d2)


@wp.kernel(enable_backward=False)
def count_cross_near_kernel(
    bvh_id: wp.uint64,
    ca: wp.array[wp.vec3d],
    ra: wp.array[wp.float64],
    cb: wp.array[wp.vec3d],
    rb: wp.array[wp.float64],
    reach: wp.float64,
    pad_f32: wp.float32,
    counts: wp.array[wp.int32],
):
    i = wp.tid()
    ci = ca[i]
    ri = reach * ra[i]
    c32 = wp.vec3(wp.float32(ci[0]), wp.float32(ci[1]), wp.float32(ci[2]))
    r32 = wp.float32(ri) + pad_f32
    pv = wp.vec3(r32, r32, r32)
    q = wp.bvh_query_aabb(bvh_id, c32 - pv, c32 + pv)
    j = int(0)
    cnt = int(0)
    while wp.bvh_query_next(q, j):
        if wp.length(ci - cb[j]) < reach * (ra[i] + rb[j]):
            cnt += 1
    counts[i] = cnt


# ---------------------------------------------------------------------------
# BoundaryRegion facet-membership kernels (2-D edges, 3-D triangles, 3-D quads)
# ---------------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def region_contains_edges_2d_kernel(
    bvh_id: wp.uint64,
    edges: wp.array2d[wp.vec2d],
    qpts: wp.array[wp.vec2d],
    tol: wp.float64,
    pad_f32: wp.float32,
    out_hit: wp.array[wp.uint8],
):
    qid = wp.tid()
    p = qpts[qid]
    p32 = wp.vec3(wp.float32(p[0]), wp.float32(p[1]), wp.float32(0.0))
    pv = wp.vec3(pad_f32, pad_f32, wp.float32(1.0))
    q = wp.bvh_query_aabb(bvh_id, p32 - pv, p32 + pv)
    e = int(0)
    tol2 = tol * tol
    hit = wp.uint8(0)
    while wp.bvh_query_next(q, e):
        a = edges[e, 0]
        b = edges[e, 1]
        ab = b - a
        ab_len2 = wp.max(wp.dot(ab, ab), wp.float64(1e-30))
        t = wp.clamp(wp.dot(p - a, ab) / ab_len2, wp.float64(0.0), wp.float64(1.0))
        d = (a + t * ab) - p
        if wp.dot(d, d) <= tol2:
            hit = wp.uint8(1)
            break
    out_hit[qid] = hit


@wp.kernel(enable_backward=False)
def region_contains_tris_3d_kernel(
    bvh_id: wp.uint64,
    tris: wp.array2d[wp.vec3d],
    qpts: wp.array[wp.vec3d],
    tol: wp.float64,
    slack_tri: wp.float64,
    pad_f32: wp.float32,
    out_hit: wp.array[wp.uint8],
):
    qid = wp.tid()
    p = qpts[qid]
    p32 = wp.vec3(wp.float32(p[0]), wp.float32(p[1]), wp.float32(p[2]))
    pv = wp.vec3(pad_f32, pad_f32, pad_f32)
    q = wp.bvh_query_aabb(bvh_id, p32 - pv, p32 + pv)
    e = int(0)
    hit = wp.uint8(0)
    while wp.bvh_query_next(q, e):
        a = tris[e, 0]
        b = tris[e, 1]
        c = tris[e, 2]
        ab = b - a
        ac = c - a
        ap = p - a
        n = wp.cross(ab, ac)
        n_norm = wp.max(wp.length(n), wp.float64(1e-30))
        plane_dist = wp.abs(wp.dot(ap, n)) / n_norm
        if plane_dist > tol:
            continue
        d00 = wp.dot(ab, ab)
        d01 = wp.dot(ab, ac)
        d11 = wp.dot(ac, ac)
        d20 = wp.dot(ap, ab)
        d21 = wp.dot(ap, ac)
        denom = wp.max(d00 * d11 - d01 * d01, wp.float64(1e-30))
        v = (d11 * d20 - d01 * d21) / denom
        w = (d00 * d21 - d01 * d20) / denom
        u = wp.float64(1.0) - v - w
        cancel_v = (wp.abs(d11 * d20) + wp.abs(d01 * d21)) / denom
        cancel_w = (wp.abs(d00 * d21) + wp.abs(d01 * d20)) / denom
        slack_v = slack_tri * wp.max(cancel_v, wp.float64(1.0))
        slack_w = slack_tri * wp.max(cancel_w, wp.float64(1.0))
        if u >= -(slack_v + slack_w) and v >= -slack_v and w >= -slack_w:
            hit = wp.uint8(1)
            break
    out_hit[qid] = hit


@wp.kernel(enable_backward=False)
def region_contains_quads_3d_kernel(
    bvh_id: wp.uint64,
    quads: wp.array2d[wp.vec3d],
    qpts: wp.array[wp.vec3d],
    tol: wp.float64,
    slack_quad: wp.float64,
    pad_f32: wp.float32,
    out_hit: wp.array[wp.uint8],
):
    qid = wp.tid()
    p = qpts[qid]
    p32 = wp.vec3(wp.float32(p[0]), wp.float32(p[1]), wp.float32(p[2]))
    pv = wp.vec3(pad_f32, pad_f32, pad_f32)
    q = wp.bvh_query_aabb(bvh_id, p32 - pv, p32 + pv)
    e = int(0)
    hit = wp.uint8(0)
    while wp.bvh_query_next(q, e):
        q0 = quads[e, 0]
        q1 = quads[e, 1]
        q2 = quads[e, 2]
        q3 = quads[e, 3]
        n_raw = wp.cross(q2 - q0, q3 - q1)
        scale = wp.max(wp.length(n_raw), wp.float64(1e-30))
        n = n_raw / scale
        plane_dist = wp.abs(wp.dot(p - q0, n))
        if plane_dist > tol:
            continue
        lim = -slack_quad * scale
        if wp.dot(wp.cross(q1 - q0, p - q0), n) < lim:
            continue
        if wp.dot(wp.cross(q2 - q1, p - q1), n) < lim:
            continue
        if wp.dot(wp.cross(q3 - q2, p - q2), n) < lim:
            continue
        if wp.dot(wp.cross(q0 - q3, p - q3), n) < lim:
            continue
        hit = wp.uint8(1)
        break
    out_hit[qid] = hit


# ---------------------------------------------------------------------------
# Closed-form axisymmetric view factors (Dupret et al. 1990)
# ---------------------------------------------------------------------------


@wp.func
def _vf_blocked_at(
    r: wp.float64,
    z: wp.float64,
    rp: wp.float64,
    zp: wp.float64,
    c: wp.float64,
    rj: wp.float64,
    zj: wp.float64,
    rk: wp.float64,
    zk: wp.float64,
) -> int:
    tiny = wp.float64(1e-300)
    al = zk - zj
    be = -(rk - rj)
    ga = -(al * rj + be * zj)
    dz = zp - z
    p0 = r * r
    p1 = wp.float64(2.0) * r * (rp * c - r)
    p2 = r * r - wp.float64(2.0) * r * rp * c + rp * rp
    q0 = be * z + ga
    q1 = be * dz
    A = al * al * p2 - q1 * q1
    B = al * al * p1 - wp.float64(2.0) * q0 * q1
    C = al * al * p0 - q0 * q0
    disc = B * B - wp.float64(4.0) * A * C
    dscale = wp.max(B * B, wp.abs(wp.float64(4.0) * A * C))
    if disc < wp.float64(-1e-9) * dscale:
        return 0
    sq = wp.float64(0.0)
    if disc > wp.float64(1e-9) * dscale:
        sq = wp.sqrt(wp.max(disc, wp.float64(0.0)))
    lin = wp.abs(A) <= tiny
    sl = wp.sqrt((rk - rj) * (rk - rj) + (zk - zj) * (zk - zj))
    tol = wp.float64(1e-9) * wp.max(sl, wp.float64(1e-9))
    zmin = wp.min(zj, zk) - tol
    zmax = wp.max(zj, zk) + tol
    rmin = wp.min(rj, rk) - tol
    rmax = wp.max(rj, rk) + tol
    for s_idx in range(2):
        sgn = wp.float64(1.0) if s_idx == 0 else wp.float64(-1.0)
        if lin:
            if wp.abs(B) <= tiny:
                continue
            t = -C / B
        else:
            t = (-B + sgn * sq) / (wp.float64(2.0) * A)
        if t <= wp.float64(1e-9) or t >= wp.float64(1.0 - 1e-9):
            continue
        zt = z + t * dz
        if zt < zmin or zt > zmax:
            continue
        rho = wp.sqrt(wp.max(p0 + p1 * t + p2 * t * t, wp.float64(0.0)))
        if rho < rmin or rho > rmax:
            continue
        ar = al * rho
        if ar * (-(q0 + q1 * t)) > wp.float64(-1e-9) * wp.max(wp.abs(ar), tiny):
            return 1
    return 0


@wp.func
def _vf_blocked_interval(
    r: wp.float64,
    z: wp.float64,
    rp: wp.float64,
    zp: wp.float64,
    rj: wp.float64,
    zj: wp.float64,
    rk: wp.float64,
    zk: wp.float64,
) -> Tuple[wp.float64, wp.float64]:
    tiny = wp.float64(1e-300)
    dz = zp - z
    cs = vec8d()
    cs[0] = wp.float64(-1.0)
    cs[1] = wp.float64(1.0)
    n_c = int(2)

    # Vertex eq. 31 roots
    for v_idx in range(2):
        rv = rj if v_idx == 0 else rk
        zv = zj if v_idx == 0 else zk
        den = wp.float64(2.0) * r * rp * (zv - z) * (zp - zv)
        if wp.abs(den) > tiny:
            num = rv * rv * dz * dz - r * r * (zp - zv) * (zp - zv) - rp * rp * (zv - z) * (zv - z)
            val = num / den
            if val >= wp.float64(-1.0) and val <= wp.float64(1.0):
                cs[n_c] = val
                n_c += 1

    al = zk - zj
    be = -(rk - rj)
    ga = -(al * rj + be * zj)
    q0 = be * z + ga
    q1 = be * dz
    a2 = al * al
    A0 = a2 * (r * r + rp * rp) - q1 * q1
    A1 = wp.float64(-2.0) * a2 * r * rp
    B0 = wp.float64(-2.0) * a2 * r * r - wp.float64(2.0) * q0 * q1
    B1 = wp.float64(2.0) * a2 * r * rp
    C = a2 * r * r - q0 * q0
    qa = B1 * B1
    qb = wp.float64(2.0) * B0 * B1 - wp.float64(4.0) * C * A1
    qc = B0 * B0 - wp.float64(4.0) * C * A0
    dd = qb * qb - wp.float64(4.0) * qa * qc
    scale = wp.max(qb * qb, wp.abs(wp.float64(4.0) * qa * qc))
    if wp.abs(qa) > tiny and dd >= wp.float64(-1e-9) * scale:
        sd = wp.sqrt(wp.max(dd, wp.float64(0.0)))
        r1 = (-qb + sd) / (wp.float64(2.0) * qa)
        r2 = (-qb - sd) / (wp.float64(2.0) * qa)
        if r1 >= wp.float64(-1.0) and r1 <= wp.float64(1.0):
            cs[n_c] = r1
            n_c += 1
        if r2 >= wp.float64(-1.0) and r2 <= wp.float64(1.0):
            cs[n_c] = r2
            n_c += 1

    lin_a = A0 + B0 + C
    lin_b = A1 + B1
    if wp.abs(lin_b) > tiny:
        r3 = -lin_a / lin_b
        if r3 >= wp.float64(-1.0) and r3 <= wp.float64(1.0):
            cs[n_c] = r3
            n_c += 1

    # Insertion sort cs[0 .. n_c - 1]
    for si in range(1, n_c):
        key = cs[si]
        pj = si - 1
        while pj >= 0 and cs[pj] > key:
            cs[pj + 1] = cs[pj]
            pj -= 1
        cs[pj + 1] = key

    lo = wp.float64(0.0)
    hi = wp.float64(0.0)
    any_b = int(0)
    for k in range(n_c - 1):
        c0 = cs[k]
        c1 = cs[k + 1]
        if c1 - c0 <= wp.float64(1e-14):
            continue
        if _vf_blocked_at(r, z, rp, zp, wp.float64(0.5) * (c0 + c1), rj, zj, rk, zk) != 0:
            if any_b == 0:
                lo = c0
                hi = c1
                any_b = 1
            else:
                lo = wp.min(lo, c0)
                hi = wp.max(hi, c1)
    if any_b == 0:
        return wp.float64(0.0), wp.float64(0.0)
    return (
        wp.acos(wp.clamp(hi, wp.float64(-1.0), wp.float64(1.0))),
        wp.acos(wp.clamp(lo, wp.float64(-1.0), wp.float64(1.0))),
    )


@wp.kernel(enable_backward=False)
def closed_vf_visible_gaps_kernel(
    r_arr: wp.array[wp.float64],
    z_arr: wp.array[wp.float64],
    sides: wp.array2d[wp.float64],
    n_sides: int,
    max_gaps: int,
    out_g0: wp.array3d[wp.float64],
    out_g1: wp.array3d[wp.float64],
    out_over: wp.array2d[wp.int32],
):
    i, j = wp.tid()
    if i > j:
        return

    R = r_arr[i]
    Z = z_arr[i]
    RP = r_arr[j]
    ZP = z_arr[j]
    z_lo = wp.min(Z, ZP)
    z_hi = wp.max(Z, ZP)
    r_hi = wp.max(R, RP)

    pi = wp.float64(3.14159265358979323846)
    v_lo = vec16d()
    v_hi = vec16d()
    n_lo = vec16d()
    n_hi = vec16d()
    v_lo[0] = wp.float64(0.0)
    v_hi[0] = pi
    n_vis = int(1)
    overflow = int(0)

    for s in range(n_sides):
        if n_vis == 0:
            break
        rj = sides[s, 0]
        zj = sides[s, 1]
        rk = sides[s, 2]
        zk = sides[s, 3]
        m_abs = wp.max(wp.max(wp.abs(rj), wp.abs(zj)), wp.max(wp.abs(rk), wp.abs(zk)))
        tol = wp.float64(1e-7) * wp.max(m_abs, wp.float64(1e-7))
        if wp.max(zj, zk) + tol < z_lo or wp.min(zj, zk) - tol > z_hi or wp.min(rj, rk) - tol > r_hi:
            continue
        sl, sh = _vf_blocked_interval(R, Z, RP, ZP, rj, zj, rk, zk)
        if sh <= sl + wp.float64(1e-15):
            continue

        n_new = int(0)
        for k in range(n_vis):
            a = v_lo[k]
            b = v_hi[k]
            if sh <= a + wp.float64(1e-15) or sl >= b - wp.float64(1e-15):
                if n_new < 16:
                    n_lo[n_new] = a
                    n_hi[n_new] = b
                    n_new += 1
                else:
                    overflow = 1
            else:
                if sl > a + wp.float64(1e-15):
                    if n_new < 16:
                        n_lo[n_new] = a
                        n_hi[n_new] = sl
                        n_new += 1
                    else:
                        overflow = 1
                if sh < b - wp.float64(1e-15):
                    if n_new < 16:
                        n_lo[n_new] = sh
                        n_hi[n_new] = b
                        n_new += 1
                    else:
                        overflow = 1
        for k in range(n_new):
            v_lo[k] = n_lo[k]
            v_hi[k] = n_hi[k]
        n_vis = n_new

    if n_vis > max_gaps:
        overflow = 1
    out_over[i, j] = overflow

    n_write = wp.min(n_vis, max_gaps)
    for g in range(max_gaps):
        if g < n_write:
            a = v_lo[g]
            b = v_hi[g]
            out_g0[i, j, g] = a
            out_g1[i, j, g] = b
            out_g0[j, i, g] = a
            out_g1[j, i, g] = b
        else:
            out_g0[i, j, g] = wp.float64(0.0)
            out_g1[i, j, g] = wp.float64(0.0)
            out_g0[j, i, g] = wp.float64(0.0)
            out_g1[j, i, g] = wp.float64(0.0)


@wp.func
def _vf_prim(
    ap: wp.float64,
    bp: wp.float64,
    app: wp.float64,
    bpp: wp.float64,
    a: wp.float64,
    b: wp.float64,
    t: wp.float64,
) -> wp.float64:
    if t <= wp.float64(0.0):
        return wp.float64(0.0)
    tiny = wp.float64(1e-300)
    if (a + b) <= wp.float64(1e-13) * wp.max(wp.abs(a), tiny):
        b2 = wp.where(wp.abs(b) < tiny, wp.float64(1.0), b * b)
        return (bp * bpp / b2) * t
    s2 = wp.max(a * a - b * b, tiny)
    s = wp.sqrt(s2)
    T = (wp.float64(2.0) / s) * wp.atan2(
        wp.sqrt(wp.max(a - b, wp.float64(0.0))) * wp.sin(wp.float64(0.5) * t),
        wp.sqrt(wp.max(a + b, wp.float64(0.0))) * wp.cos(wp.float64(0.5) * t),
    )
    den = a + b * wp.cos(t)
    S = wp.sin(t) / wp.where(wp.abs(den) < tiny, tiny, den)
    G0 = (a * T - b * S) / s2
    G1 = (a * S - b * T) / s2
    if wp.abs(b) < wp.float64(1e-7) * wp.max(wp.abs(a), tiny):
        G2 = (wp.float64(0.5) * t + wp.float64(0.25) * wp.sin(wp.float64(2.0) * t)) / wp.max(a * a, tiny)
    else:
        G2 = (t - wp.float64(2.0) * a * T + a * a * G0) / (b * b)
    return ap * app * G0 + (ap * bpp + app * bp) * G1 + bp * bpp * G2


@wp.func
def _vf_facing_bounds(alpha: wp.float64, beta: wp.float64) -> Tuple[wp.float64, wp.float64]:
    tiny = wp.float64(1e-300)
    pi = wp.float64(3.14159265358979323846)
    if wp.abs(beta) < tiny:
        if alpha <= wp.float64(0.0):
            return wp.float64(0.0), wp.float64(0.0)
        return wp.float64(0.0), pi
    x = -alpha / beta
    if beta > wp.float64(0.0):
        if x >= wp.float64(1.0):
            return wp.float64(0.0), wp.float64(0.0)
        return wp.float64(0.0), wp.acos(wp.clamp(x, wp.float64(-1.0), wp.float64(1.0)))
    if x <= wp.float64(-1.0):
        return wp.float64(0.0), wp.float64(0.0)
    return wp.acos(wp.clamp(x, wp.float64(-1.0), wp.float64(1.0))), pi


@wp.kernel(enable_backward=False)
def closed_vf_integrate_kernel(
    qp: wp.array2d[wp.vec2d],
    aq: wp.array2d[wp.float64],
    aq_sum: wp.array[wp.float64],
    nrm: wp.array[wp.vec2d],
    g0: wp.array3d[wp.float64],
    g1: wp.array3d[wp.float64],
    n_quad: int,
    max_gaps: int,
    out_F: wp.array2d[wp.float64],
):
    i, j = wp.tid()
    ni = nrm[i]
    nj = nrm[j]
    nr = ni[0]
    nz = ni[1]
    nrp = nj[0]
    nzp = nj[1]
    two_over_pi = wp.float64(0.63661977236758134308)
    num = wp.float64(0.0)

    for qi in range(n_quad):
        pi_q = qp[i, qi]
        r_ = pi_q[0]
        z_ = pi_q[1]
        aqi = aq[i, qi]
        for pj in range(n_quad):
            pj_q = qp[j, pj]
            rp_ = pj_q[0]
            zp_ = pj_q[1]
            d = zp_ - z_
            ap = d * nz - r_ * nr
            bp = rp_ * nr
            app = -rp_ * nrp - d * nzp
            bpp = r_ * nrp
            a = r_ * r_ + rp_ * rp_ + d * d
            b = wp.float64(-2.0) * r_ * rp_

            f1l, f1h = _vf_facing_bounds(ap, bp)
            f2l, f2h = _vf_facing_bounds(app, bpp)
            lo = wp.max(f1l, f2l)
            hi = wp.min(f1h, f2h)
            if hi <= lo + wp.float64(1e-15):
                continue

            acc = wp.float64(0.0)
            for g in range(max_gaps):
                t0 = wp.max(g0[i, j, g], lo)
                t1 = wp.min(g1[i, j, g], hi)
                if t1 > t0 + wp.float64(1e-15):
                    acc += _vf_prim(ap, bp, app, bpp, a, b, t1) - _vf_prim(ap, bp, app, bpp, a, b, t0)
            num += two_over_pi * acc * aqi * aq[j, pj]

    out_F[i, j] = num / aq_sum[i]
