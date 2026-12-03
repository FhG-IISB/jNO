"""Pairing two surfaces by proximity, one query point at a time.

The interface machinery used to answer "where does this secondary point land on the main surface?" by
fitting **one** tangent plane to the whole main face (:func:`~.fem_utils._interface_frame`), flattening
everything onto it, and locating the query in that coordinate. That is exact for a flat, already-paired
interface and degrades with curvature, because the flattened coordinate is not arc length: two points
that are far apart along a curved surface can share a coordinate, and the facet under a query is then
not the facet nearest to it.

Measured against a brute-force oracle -- ``n . (closest point on the main polyline - x)``, the very
quantity being computed -- on two concentric arcs whose true separation is 0.3 everywhere:

    main arc      flattened      this module
      5 deg       1.240e-04       0.000e+00
     20 deg       2.069e-03       0.000e+00
     60 deg       2.904e-02       0.000e+00
    100 deg       2.949e-01       0.000e+00
    140 deg       1.117e+00       0.000e+00

At 140 degrees the flattened projection reports a gap of 0.43 against a true 0.30. It over-reports
separation, so a contact pressure ``max(0, -g)`` never activates and free interpenetration is an exact
root of the residual -- the failure is silent. In 3-D, on a triangulated spherical cap, the same
comparison gives 6.3e-02 against 5.6e-17.

**A flat interface must not move**, and does not: the trace ``u_m . Phi`` agrees with the flattened
path to 1.4e-15 over random main fields, and ``g0`` is bit-identical. Note that the *weights* may
differ there while the *trace* does not -- a query landing exactly on a facet edge is contained by two
facets, and the two paths may pick either, but the weight on the non-shared node is exactly zero. Test
the trace, never the weights.

Host/NumPy by design. Locating a point on a facet is a discrete search, the same eager-setup exception
the rest of the interface machinery takes (structural work may live on the host; the *values* computed
from it must stay differentiable). The result is a plain gather, so a field read through it is
differentiable in the DOF values -- though not yet in the mesh coordinates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple

import numpy as np

from .fem_utils import _edge_shape, _log, _tri_shape
from .newton_krylov import exact_steps

#: Reported for a query with no facet inside the capture distance: wide open, so a contact pressure
#: ``max(0, -g)`` yields exactly zero. Chosen over ``inf`` so a stray multiplication cannot make a NaN.
OPEN_GAP = 1.0e30

#: Chunk size for the unbounded all-pairs narrow phase, so a large interface cannot blow up memory.
_CHUNK = 4096


def facet_geometry(facets: np.ndarray, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-facet vertex coordinates, centroid and radius.

    The leading columns are the **vertices**, and that is not the same as the nodes: a P2 edge carries
    3 nodes but 2 vertices, a P2 triangle 6 and 3. Letting a midside node into the centroid would bias
    it off the facet's own centre and, through the broad phase's radius, silently shrink the region a
    query is allowed to see.
    """
    pts = np.asarray(points, dtype=float)
    dim = int(pts.shape[1])
    nv = 2 if dim == 2 else 3
    V = pts[np.asarray(facets, dtype=int)[:, :nv]]  # (n_f, nv, dim)
    cent = V.mean(axis=1)
    rad = np.linalg.norm(V - cent[:, None, :], axis=2).max(axis=1)
    return V, cent, rad


def closest_point_on_segment(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Closest point on segment ``a-b`` to each ``x``, and its parameter in ``[0, 1]``.

    Batched over the leading axis; ``x``, ``a``, ``b`` are all ``(n, dim)``.
    """
    ab = b - a
    dd = np.einsum("nd,nd->n", ab, ab)
    t = np.clip(np.einsum("nd,nd->n", x - a, ab) / np.where(dd < 1e-300, 1.0, dd), 0.0, 1.0)
    return a + t[:, None] * ab, t


def closest_point_on_triangle(x: np.ndarray, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Closest point on each triangle ``V`` (``(n, 3, 3)``) to each ``x``, plus its barycentrics.

    The in-plane projection when it lands inside; otherwise the nearest of the three edges (Ericson,
    *Real-Time Collision Detection*, 5.1.5). Clamping to the edge is what makes a query beyond the
    surface's rim pair with the rim rather than with a facet it does not overlap.
    """
    a, b, c = V[:, 0], V[:, 1], V[:, 2]
    ab, ac = b - a, c - a
    nrm = np.cross(ab, ac)
    n2 = np.einsum("nd,nd->n", nrm, nrm)
    n2s = np.where(n2 < 1e-300, 1.0, n2)
    ap = x - a
    l2 = np.einsum("nd,nd->n", np.cross(ab, ap), nrm) / n2s
    l1 = np.einsum("nd,nd->n", np.cross(ap, ac), nrm) / n2s
    bary = np.stack([1.0 - l1 - l2, l1, l2], axis=1)
    inside = (bary >= -1e-12).all(axis=1)
    p = np.einsum("nk,nkd->nd", bary, V)
    if not inside.all():
        out = ~inside
        best_d = best_p = best_b = None
        for i, j in ((0, 1), (1, 2), (2, 0)):
            q, t = closest_point_on_segment(x[out], V[out, i], V[out, j])
            d = np.linalg.norm(q - x[out], axis=1)
            bb = np.zeros((int(out.sum()), 3))
            bb[:, i], bb[:, j] = 1.0 - t, t
            if best_d is None:
                best_d, best_p, best_b = d, q, bb
            else:
                take = d < best_d
                best_d = np.where(take, d, best_d)
                best_p = np.where(take[:, None], q, best_p)
                best_b = np.where(take[:, None], bb, best_b)
        p[out], bary[out] = best_p, best_b
    return p, bary


def closest_point_weights(x, V, k: int):
    """The shape values ``(..., k)`` of the closest point on each facet to each ``x``, in JAX.

    The same projection :func:`project_points` makes on the host -- onto the facet's straight chord, a
    segment in 2-D and a triangle (clamped to its edges) in 3-D, then the facet's own Lagrange shape values
    there -- written so it differentiates in ``x`` and the vertices ``V`` (``(..., nv, dim)``). This is what
    lets a re-paired gap follow a point SLIDING along its facet: the search fixes WHICH facet, this fixes
    where on it, as a function of the state."""
    import jax.numpy as jnp

    if V.shape[-1] == 2:
        a, b = V[..., 0, :], V[..., 1, :]
        ab = b - a
        dd = jnp.sum(ab * ab, axis=-1)
        t = jnp.clip(jnp.sum((x - a) * ab, axis=-1) / jnp.where(dd < 1e-300, 1.0, dd), 0.0, 1.0)
        if k == 2:
            return jnp.stack([1.0 - t, t], axis=-1)
        return jnp.stack([2.0 * (t - 0.5) * (t - 1.0), 2.0 * t * (t - 0.5), -4.0 * t * (t - 1.0)], axis=-1)
    a, b, c = V[..., 0, :], V[..., 1, :], V[..., 2, :]
    ab, ac, ap = b - a, c - a, x - a
    nrm = jnp.cross(ab, ac)
    n2 = jnp.sum(nrm * nrm, axis=-1)
    n2 = jnp.where(n2 < 1e-300, 1.0, n2)
    l2 = jnp.sum(jnp.cross(ab, ap) * nrm, axis=-1) / n2
    l1 = jnp.sum(jnp.cross(ap, ac) * nrm, axis=-1) / n2
    bary = jnp.stack([1.0 - l1 - l2, l1, l2], axis=-1)
    inside = jnp.all(bary >= -1e-12, axis=-1)
    best_d, best_b = None, None
    for i, j in ((0, 1), (1, 2), (2, 0)):
        p0, p1 = V[..., i, :], V[..., j, :]
        e = p1 - p0
        ee = jnp.sum(e * e, axis=-1)
        t = jnp.clip(jnp.sum((x - p0) * e, axis=-1) / jnp.where(ee < 1e-300, 1.0, ee), 0.0, 1.0)
        d = jnp.linalg.norm(p0 + t[..., None] * e - x, axis=-1)
        bb = jnp.zeros(bary.shape, bary.dtype).at[..., i].set(1.0 - t).at[..., j].set(t)
        if best_d is None:
            best_d, best_b = d, bb
        else:
            take = d < best_d
            best_d, best_b = jnp.where(take, d, best_d), jnp.where(take[..., None], bb, best_b)
    bary = jnp.where(inside[..., None], bary, best_b)
    l0, l1, l2 = bary[..., 0], bary[..., 1], bary[..., 2]
    if k == 3:
        return bary
    return jnp.stack(
        [l0 * (2 * l0 - 1), l1 * (2 * l1 - 1), l2 * (2 * l2 - 1), 4 * l0 * l1, 4 * l1 * l2, 4 * l2 * l0], axis=-1
    )


def _narrow(x: np.ndarray, V: np.ndarray, dim: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closest point, its facet-local coordinates, and the distance -- for one query against many facets."""
    if dim == 2:
        p, t = closest_point_on_segment(x, V[:, 0], V[:, 1])
        loc = t[:, None]
    else:
        p, loc = closest_point_on_triangle(x, V)
    return p, loc, np.linalg.norm(p - x, axis=1)


def project_points(
    query: np.ndarray,
    m_facets: np.ndarray,
    points: np.ndarray,
    secondary_normals: np.ndarray,
    *,
    capture: Optional[float] = None,
    exclude_nodes: Optional[Sequence[Any]] = None,
    main_normals: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pair each query point with the nearest main facet: ``(ids, w, g0, active)``.

    ``ids`` and ``w`` are ``(n_q, k)`` -- the main nodes each query reads and their shape values, so
    ``u_m . Phi`` is a plain weighted sum. ``sum(w, axis=1) == 1`` on an active query, so a constant
    main field is reproduced exactly. ``g0`` is the along-normal separation ``n . (Phi(x) - x)`` with
    ``n`` the **secondary** outward normal, which points at the main body: positive is open, negative
    is penetrating. Handing it the opposite normal returns ``-g0`` and every downstream sign follows.

    ``capture=None`` means **unbounded** -- every query pairs with its nearest facet however far away,
    which is what the build-time gap tables have always done (they clamp to the nearest facet rather
    than dropping a query). A finite ``capture`` is what a search wants: beyond it a query is
    **inactive**, and keeps its slot with ``w = 0`` and ``g0 = OPEN_GAP``. That is deliberate. The
    tables stay a fixed ``(n_q, k)`` shape however the bodies move, so re-pairing changes only their
    values and never forces a retrace.

    ``exclude_nodes`` is a per-query iterable of node ids the pairing may not use -- a secondary
    facet's own adjacency ring, which is what lets a surface search against *itself* without every
    facet trivially contacting its own neighbour.

    ``main_normals`` (one outward normal per main facet) restricts the pairing to facets that FACE the
    query, ``n_s . n_m < 0``. Adjacency exclusion alone is not enough for self-contact: two facets a
    few rings apart on a flat stretch are collinear, so ``Phi(x) - x`` lies along the surface, ``g0``
    comes out ~0, and the surface reads as touching itself everywhere. Their normals are *parallel*,
    not opposed, which is what separates them from the two sides of a genuine fold. Omitted (the
    default) nothing is filtered, so two-body pairing is unchanged.
    """
    pts = np.asarray(points, dtype=float)
    facets = np.asarray(m_facets, dtype=int)
    dim = int(pts.shape[1])
    q = np.asarray(query, dtype=float).reshape(-1, dim)
    k = int(facets.shape[1])
    if q.shape[0] == 0 or facets.shape[0] == 0:
        return (np.zeros((0, k), int), np.zeros((0, k)), np.zeros(0), np.zeros(0, bool))

    V, cent, rad = facet_geometry(facets, pts)
    nrm_q = np.asarray(secondary_normals, dtype=float).reshape(-1, dim)
    best_i = np.zeros(len(q), dtype=int)
    best_d = np.full(len(q), np.inf)
    best_p = np.zeros((len(q), dim))
    best_loc = np.zeros((len(q), 3 if dim == 3 else 1))

    mn = None if main_normals is None else np.asarray(main_normals, dtype=float).reshape(-1, dim)
    if mn is not None and len(mn) != len(facets):
        raise ValueError(f"project_points: main_normals has {len(mn)} rows for {len(facets)} main facets.")
    if capture is None and exclude_nodes is None and mn is None:
        # Unbounded and unfiltered: every facet is a candidate, so scan them all. Same O(n_q * n_f) the
        # flattened path already paid, just chunked so a large interface cannot exhaust memory.
        for lo in range(0, len(q), _CHUNK):
            qs = q[lo : lo + _CHUNK]
            d = np.empty((len(qs), len(facets)))
            ps = np.empty((len(qs), len(facets), dim))
            ls = np.empty((len(qs), len(facets), best_loc.shape[1]))
            for f in range(len(facets)):
                ps[:, f], ls[:, f], d[:, f] = _narrow(qs, np.repeat(V[f][None], len(qs), 0), dim)
            j = np.argmin(d, axis=1)
            r = np.arange(len(qs))
            best_i[lo : lo + len(qs)] = j
            best_d[lo : lo + len(qs)] = d[r, j]
            best_p[lo : lo + len(qs)] = ps[r, j]
            best_loc[lo : lo + len(qs)] = ls[r, j]
    else:
        from scipy.spatial import cKDTree  # local import: the pattern the rest of jNO uses for scipy

        tree = cKDTree(cent)
        # BROAD PHASE. The radius must cover the capture distance PLUS the largest facet: a query
        # sitting off the end of a long facet is far from that facet's centroid but close to the facet.
        reach = (float(capture) if capture is not None else float(np.linalg.norm(pts.max(0) - pts.min(0)))) + float(
            rad.max()
        )
        cand = tree.query_ball_point(q, reach)
        for n, cs in enumerate(cand):
            if not len(cs):
                continue
            cs = np.asarray(cs, dtype=int)
            if exclude_nodes is not None:
                ex = np.asarray(list(exclude_nodes[n]), dtype=int)
                if ex.size:
                    cs = cs[~np.isin(facets[cs], ex).any(axis=1)]
                if not len(cs):
                    continue
            if mn is not None:
                cs = cs[mn[cs] @ nrm_q[n] < 0.0]  # keep only facets whose outward normal faces the query
                if not len(cs):
                    continue
            p, loc, d = _narrow(np.repeat(q[n][None, :], len(cs), axis=0), V[cs], dim)
            j = int(np.argmin(d))
            best_i[n], best_d[n], best_p[n], best_loc[n] = cs[j], d[j], p[j], loc[j]

    active = best_d <= (np.inf if capture is None else float(capture))
    ids = facets[best_i]
    w = _edge_shape(best_loc[:, 0], k) if dim == 2 else _tri_shape(best_loc, k)
    nrm = np.asarray(secondary_normals, dtype=float).reshape(-1, dim)
    # Measured from the secondary TOWARD the main (``proj - x``), because ``n`` points that way.
    g0 = np.einsum("qd,qd->q", nrm, best_p - q)
    w = np.where(active[:, None], w, 0.0)
    g0 = np.where(active, g0, OPEN_GAP)
    return ids, w, g0, active


# ----------------------------------------------------------------------------------------------
# Arc length along an interface chain -- the parametrisation a CURVED tie needs
# ----------------------------------------------------------------------------------------------
def chain_order(facets: np.ndarray, points: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Order edge facets into a connected chain: ``(facet_order, is_closed)``.

    The mortar parametrises a 2-D interface by ONE scalar and clips secondary against main edges in
    it. Projecting onto a fitted tangent plane supplies that scalar only while the interface is flat:
    a corner folds its two arms onto the same interval, and a closed loop folds everything. Arc length
    along the chain is the coordinate that cannot fold, because it is monotone along the interface by
    construction.

    Returns the facet indices in traversal order. ``is_closed`` distinguishes a loop -- an annular air
    gap between a rotor and a stator -- from an open chain, which matters because a loop's coordinate
    is periodic and a facet may straddle the seam.

    Raises if the facets do not form a single chain: a branching or disjoint interface has no arc
    length, and silently picking one branch is exactly the class of error this module exists to end.
    """
    f = np.asarray(facets, dtype=int)
    ends = f[:, :2]
    adj: dict = {}
    for i, (a, b) in enumerate(ends):
        adj.setdefault(int(a), []).append(i)
        adj.setdefault(int(b), []).append(i)
    deg = {v: len(e) for v, e in adj.items()}
    if any(d > 2 for d in deg.values()):
        raise ValueError(
            f"interface facets do not form a simple chain: {sum(d > 2 for d in deg.values())} node(s) "
            "join three or more edges. Arc length is undefined on a branching interface."
        )
    tips = [v for v, d in deg.items() if d == 1]
    closed = len(tips) == 0
    if not closed and len(tips) != 2:
        raise ValueError(f"interface has {len(tips)} loose end(s); expected 0 (a loop) or 2 (an open chain).")

    start_v = min(tips) if tips else int(ends[0, 0])
    order, seen_f, v = [], set(), start_v
    while True:
        nxt = [i for i in adj[v] if i not in seen_f]
        if not nxt:
            break
        i = nxt[0]
        seen_f.add(i)
        order.append(i)
        a, b = int(ends[i, 0]), int(ends[i, 1])
        v = b if a == v else a
    if len(order) != len(f):
        raise ValueError(
            f"interface facets are disjoint: walked {len(order)} of {len(f)} from one end, so this is "
            "more than one connected piece. Tie each piece as its own interface."
        )
    return np.asarray(order, dtype=int), closed


def chain_arclength(facets: np.ndarray, points: np.ndarray):
    """Arc-length coordinate of an interface chain: ``(order, closed, starts, lengths, total)``.

    ``starts[k]`` is the arc length at the first endpoint of the ``k``-th facet in traversal order, so
    a point at local parameter ``t`` on that facet sits at ``starts[k] + t * lengths[k]``.
    """
    f = np.asarray(facets, dtype=int)
    pts = np.asarray(points, dtype=float)
    order, closed = chain_order(f, pts)
    # walk again to get each facet's traversal ORIENTATION, so `t` runs the same way along the chain
    ends = f[order][:, :2]
    v = (
        int(ends[0, 0])
        if len(order) == 1
        else (int(ends[0, 0]) if int(ends[0, 0]) not in ends[1, :2].tolist() else int(ends[0, 1]))
    )
    a_list, b_list = [], []
    for a, b in ends:
        a, b = int(a), int(b)
        if a == v:
            a_list.append(a)
            b_list.append(b)
            v = b
        else:
            a_list.append(b)
            b_list.append(a)
            v = a
    A, B = np.asarray(a_list), np.asarray(b_list)
    lengths = np.linalg.norm(pts[B] - pts[A], axis=1)
    starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    return order, closed, A, B, starts, lengths, float(lengths.sum())


def arclength_of(query: np.ndarray, facets: np.ndarray, points: np.ndarray) -> Tuple[np.ndarray, float, bool]:
    """Arc-length coordinate of arbitrary points, by closest point on the chain.

    Both sides of a tie must be measured on the SAME ruler, so the main chain supplies it and every
    node -- main or secondary -- is located on it. Reuses the closest-point pairing above, which is
    why this lives here rather than in the tie module.
    """
    _o, closed, A, B, starts, lengths, total = chain_arclength(facets, points)
    pts = np.asarray(points, dtype=float)
    q = np.asarray(query, dtype=float).reshape(-1, pts.shape[1])
    a, b = pts[A], pts[B]
    best_s = np.zeros(len(q))
    best_d = np.full(len(q), np.inf)
    for k in range(len(A)):  # chains are short (an interface, not a mesh); clarity over vectorising
        p, t = closest_point_on_segment(q, np.repeat(a[k][None], len(q), 0), np.repeat(b[k][None], len(q), 0))
        d = np.linalg.norm(p - q, axis=1)
        take = d < best_d
        best_d = np.where(take, d, best_d)
        best_s = np.where(take, starts[k] + t * lengths[k], best_s)
    return best_s, total, closed


# ---------------------------------------------------------------------------------------------------
# The re-pairing driver -- `fem.solve(contact=...)`
# ---------------------------------------------------------------------------------------------------
# docstring-from: jno.solve.contact
@dataclass(frozen=True)
class ContactSpec:
    """Let the contact pairing follow the solution — a spec for the ``fem.solve(contact=...)`` slot.

    ``u.gap(secondary, main)`` precomputes, for every secondary quadrature point, which main nodes it
    reads and how far it stands off them. That pairing is built **once**, from the reference
    configuration, and is correct only while displacements stay far below the element size. Past that
    a point is still tied to the facet it faced before anything moved::

        u = fem.solve(contact=jno.solve.contact())     # re-pair from x + u until it settles

    **Why this is not a refinement detail.** Nothing reports a stale pairing. The solve converges
    perfectly well; it just converges for a contact configuration that is not the one being solved, and
    only a check like a kinematic oracle exposes it — the animation looks right throughout. On a 12:20
    involute gear pair, against ``|T_B/T_A| = z_B/z_A`` — which holds because the line of action is
    common, so each moment arm is that gear's base radius — as the rim mesh went 0.050 -> 0.018
    (6856 -> 16418 DOF)::

        frozen pairing   0.84%   0.85%   0.85%   0.85%
        re-paired        0.64%   0.64%   0.65%   0.64%

    Both are flat, and the search buys about 0.2 points: on a rolling contact that barely slides this
    is an accuracy refinement rather than a rescue. (The ~0.6% the two share is NOT the pairing — it is
    flat in h across a 2.4x DOF range and non-monotone in the penalty, 0.57/0.64/0.73/0.20% over
    ``C_N = 4e4..4e7``, so it is neither discretisation nor contact compliance.)

    Where the pairing does go stale the error is gross rather than subtle: a flat-bottomed block slid
    0.9 across a disk of radius 1 keeps reporting the 0.05 separation it had at its starting position,
    where the truth is 0.182 — nearly four times larger, and silent.

    Each round solves the ordinary system, then re-runs the search at ``x + u``. It stops when the
    pairing is unchanged *and* the solution has stopped moving; exhausting ``rounds`` **raises** and
    names how many slots are still oscillating.

    Args:
        capture: search radius. ``None`` (default) derives one per pair from the local facet size
            (3x the mean secondary facet diameter) — a literal is wrong at every scale but one. Beyond
            it a point is **inactive**: it keeps its slot with zero weight, so the tables never change
            shape. Widen it when bodies must close a distance larger than a few elements before
            touching; the driver raises rather than silently reporting every point open.
        rounds: maximum solve/re-pair rounds. Reaching it without settling raises, and says which of
            the two conditions failed. The default is generous because a round that settles returns
            immediately, so the only cost of a high ceiling is paid by a problem that was going to
            raise anyway — whereas a ceiling set just at the edge turns a converging solve into an
            error. Measured on the gear pair: the whole loop settles in 3 to 4 rounds, the pairing
            freezing a round before the displacement reaches ``tol``.
        tol: tolerance on ``|u_k - u_{k-1}|_inf / |u_k|_inf`` — "the solution stopped moving",
            **relative to the solution's own size**. Once the pairing stops changing this is an
            ordinary fixed point and contracts by roughly 0.2-0.3 per round, so a tolerance an order
            tighter costs two or three more rounds.
        relax: damping on the round-to-round update, ``u <- (1-relax)*u_prev + relax*u_new``. The
            default ``1.0`` is the undamped iteration and is bit-identical to not passing it. Lower it
            when the search **oscillates**: the round map is only a contraction while the pairing
            barely feeds back into the solution, and a follower contact normal
            (``variable(..., follow_normals=True)``) closes that loop, because the normal is a
            function of ``u`` and the traction it carries moves ``u``. Measured on a sheet drawn over
            a die radius, undamped: the pairing settled — 0 slots re-paired for four rounds running —
            while ``|du|/|u|`` sat at 5.0e-3, 1.2e-2, 7.0e-3, 8.2e-3 with no downward trend, so more
            rounds could not have helped. Damping does **not** move the fixed point (at convergence
            ``G(u) = u``, so the blend is the identity); it only changes whether the iteration reaches
            it, and it costs roughly ``1/relax`` times as many rounds when the undamped iteration
            would have converged anyway. Start at ``0.5``.

            **Converging is not the same as converging to the right branch, and this argument cannot
            tell you which you got.** A search that oscillates may be oscillating *around* the answer
            or *between* a correct and an incorrect configuration; damping settles it on whichever
            fixed point it is nearest, and reports success either way. Measured on a 12:20 involute
            gear pair at two drive angles where the undamped search raised: damped it converged in 17
            to 30 rounds and returned torque ratios of 0.0155 and 0.676 against an exact 1.667 -- the
            teeth had come out of engagement -- while the FROZEN reference pairing on the same problem
            gave 1.05% and 0.62% error. ``relax=0.5`` and ``relax=0.3`` agreed to three significant
            figures, so the damping was faithful; the fixed point it found was simply the wrong one,
            and the raise had been the more informative answer. Check a damped result against
            something independent -- an equilibrium the problem must satisfy, or the same solve with
            the pairing frozen -- rather than treating convergence as the check.

    Scope, stated up front:

    * **Either tangent works, and the assembled one is faster here.** The matrix-free Newton
      (``newton(direct=False)``) re-pairs for free (its tangent is ``jax.linearize`` of the residual).
      ``nonlinear=jno.solve.newton(direct=True)`` assembles the tangent instead and rebuilds the contact
      block's sparsity pattern per round — sound because the block's SIZE is fixed by the declaration,
      so only the index values move. Measured on a 12:20 gear pair, 11 682 DOF, 5 rounds, median of
      three, when the matrix-free Newton was still the default::

          matrix-free (direct=False) 44.2 s     1848 MB
          newton(direct=True)        14.7 s     1894 MB     <- 3.0x faster, same memory

      Peak RSS is comparable at this size rather than a trade: the assembled contact block is small
      next to the ~1.8 GB the JAX/XLA runtime already holds, so its cost does not surface. Expect that
      to change as the interface grows — the time gap is the robust part (matrix-free spanned
      42.7-48.6 s across runs, direct 14.5-15.1 s). Neither is the right default for every problem,
      which is why this stays on the ``nonlinear=`` slot that already owns the choice.
    * **The search is host-side and not differentiable in the mesh coordinates.** As with the frozen
      pairing, the gap is differentiable in the DOF *values*; ``d(pairing)/d(x)`` does not exist.
      A steady solve runs each round as its own solve, so a gradient through its *loop* is not
      provided; a time march differentiates (below).
    * **A load path re-pairs per STEP, and is not differentiable.** On a form that marches (step
      history plus a ``domain(tau=...)`` grid) the march owns the loop and runs the search at every
      load step — because the pairing that is right at the end of the path is not the one that was
      right in the middle of it. That march is a host loop rather than a ``lax.scan``, so it gives up
      the load path's reverse-mode differentiability; the scanned march keeps it, at a frozen pairing.
      ``tau=jno.solve.adaptive(...)`` and ``tau=jno.solve.arclength(...)`` are refused by name: both
      replay or root-find under a scan, where a host-side search cannot run.
    * **A time march** (``u.t`` or ``u.tt``) **re-pairs inside every implicit solve**, by the same two
      tests, and stays TRACED: the rounds are a ``lax.while_loop`` with the search as a host callback on
      fixed-shape tables, so the march runs under ``jit`` and is reverse-mode differentiable in the form's
      parameters. Each solve ends with one more Newton solve from the differentiable start at the
      converged pairing, and its implicit gradient is the step's. The gap re-derives the closest point on
      each paired facet from the state, so the gradient is exact while each point keeps its facet; a point
      crossing to another facet is a kink, where it is one-sided. That needs the matrix-free Newton (the
      default, and what ``newton()`` with ``direct=None`` becomes here); ``newton(direct=True)``,
      ``reuse=True`` or ``ptc`` assemble the tangent from the pairing's node ids and march EAGERLY, theta
      only, evaluated at once and refused with trainable parameters. ``linear=``, ``precond=``, ``x0=``
      and ``span=`` compose; ``time=`` takes ``theta``, ``sdirk``, ``bdf2`` and ``adaptive(...)`` over
      them (each stage or attempt re-pairs), and refuses ``bdf``, ``rosenbrock``, ``exponential`` and
      ``erk`` by name. A point the search finds nothing for is open (a body still in flight).
    * The pairing is closest-point; there is no smoothing (no NTS-to-mortar blending, no C1 surface),
      so a secondary point crossing a main facet edge moves discontinuously. That is what ``rounds``
      iterates on and what the raise reports when it oscillates.
    """

    capture: Optional[float] = None
    rounds: int = 12
    tol: float = 1e-4
    relax: float = 1.0


def _stalled(hist, tol_rel):
    """Is a round history a LIMIT CYCLE rather than slow convergence?

    A contact search that keeps re-pairing between a small set of configurations shows `|du|/|u|`
    cycling through the same values instead of falling. Telling that caller to raise `rounds=` sends
    them to wait for something that will never happen -- measured on a sheet-forming march, where the
    ratio cycled 2.2e-2 / 1.3e-2 / 1.4e-2 / 2.0e-2 for 25 rounds with no downward trend.

    Two conditions, not one. "The recent best does not beat the earlier best by 2x" alone is a test of
    SPEED, and it convicts a sequence that is converging perfectly well but slowly: a geometric decay
    at r = 0.90 still reduces |du| by 0.31x over 12 rounds and never once goes back up, yet fails that
    ratio. That is the common case for a correctly DAMPED solve -- `relax=r` multiplies the contraction
    factor -- so the old test told callers who had already damped to damp again. A limit cycle is
    distinguished by going back UP, so this also requires the history to rise at least twice; a
    monotone sequence, however slow, is left alone to converge or to exhaust `rounds` and be reported
    by the (accurate) "still moving" message instead.
    """
    if len(hist) < 6:
        return False
    half = len(hist) // 2
    no_progress = min(hist[half:]) > 0.5 * min(hist[:half])
    rises = sum(1 for a, b in zip(hist, hist[1:]) if b > a)
    return no_progress and (rises >= 2 or max(hist) <= min(hist) * (1.0 + 1e-12))


def _pairing_moved(a, b):
    """How many quadrature-point slots changed which main nodes they read, between two payloads."""
    n = 0
    for k, tb in b.items():
        prev = (a or {}).get(k)
        if prev is None:  # the driver seeds a pairing before round 1, so there is always one to compare
            raise KeyError(f"contact pairing {k!r} has no previous state to compare against")
        ia, ib = np.asarray(prev["ids_full"]), np.asarray(tb["ids_full"])
        wa, wb = np.asarray(prev["w_full"]), np.asarray(tb["w_full"])
        # A slot counts as moved when it reads a different node OR when an ACTIVE/inactive flip happened
        # (an inactive slot keeps its ids and only zeroes its weights, so ids alone would miss it).
        moved = (ia != ib).any(axis=-1) | ((wa.sum(-1) > 0) != (wb.sum(-1) > 0))
        n += int(moved.sum())
    return n


@exact_steps()  # the rounds compare successive solves: see `newton_krylov.exact_steps`
def run_contact_solve(fem, spec, *, solve_fn=None, **kwargs):
    """Solve, re-pair from the deformed configuration, repeat until the pairing settles.

    The frozen pairing built at ``jno.fem(...)`` time is valid only while displacements are far below
    the element size. Past that a secondary point is still tied to the facet it faced in the REFERENCE
    configuration -- and nothing reports it, because the solve converges perfectly well, just for a
    contact configuration that is not the one being solved.

    On a 12:20 involute gear pair, against the kinematic oracle ``|T_B/T_A| = z_B/z_A``, the same
    problem solved both ways as the rim mesh went 0.050 -> 0.018 (6856 -> 16418 DOF)::

        frozen pairing   0.84%   0.85%   0.85%   0.85%
        re-paired        0.64%   0.64%   0.65%   0.64%

    Both flat: where the surfaces barely slide, re-pairing is an accuracy refinement worth about 0.2
    points, not a rescue. (The ~0.6% both share is NOT the pairing -- flat in h across a 2.4x DOF range
    and non-monotone in the penalty, 0.57/0.64/0.73/0.20% over C_N = 4e4..4e7.)
    Where the pairing genuinely goes stale the error is not subtle -- a flat-bottomed block slid 0.9
    across a disk of radius 1 reads a separation of 0.05, the value at its starting position, where the
    truth is 0.182.

    Each round solves the ordinary system with the current pairing threaded on ``args``, then calls the
    operator's host-side search at ``x + u``. Two things must hold to stop: the pairing is unchanged
    (no quadrature point moved to a different main facet, none flipped active) and the solution stopped
    moving. Exhausting ``rounds`` without both **raises**, naming how many slots are still oscillating
    -- a contact solve that quietly stops iterating is the classic plausible-wrong answer.
    """
    op = getattr(fem, "_op", None)
    repair = getattr(op, "repair_contact", None)
    if repair is None or not getattr(op, "contact_pairs", None):
        raise ValueError(
            "fem.solve(contact=...) but this form declares no contact pair. `contact=` re-runs the "
            "search behind `u.gap(secondary, main)` / `u.slide(...)`; without one there is nothing to "
            "re-pair. Add the gap to the term list, or drop `contact=`."
        )
    rounds = int(spec.rounds)
    if rounds < 1:
        raise ValueError(f"fem.solve(contact=...): rounds must be at least 1, got {rounds}.")
    relax = float(getattr(spec, "relax", 1.0))
    if not (0.0 < relax <= 1.0):
        raise ValueError(
            f"fem.solve(contact=...): relax must lie in (0, 1], got {relax}. It is the weight on the "
            "newly solved iterate in u <- (1-relax)*u_prev + relax*u_new; 1.0 is the undamped "
            "iteration, and a value at or below 0 would freeze or reverse the search."
        )

    base_res, base_jac = op.residual, op.jacobian
    cell: dict = {"tb": None}

    def _inject(args):
        return {**(args or {}), "__gap_tables__": cell["tb"]} if cell["tb"] else args

    def _drop_compiled():
        """Discard the operator's compiled-solve cache.

        ``FemResidualOperator.solve`` caches a ``jax.jit`` of a closure that reads ``self.residual`` at
        TRACE time, keyed only on the solver identity and the argument shapes -- none of which change
        between rounds. Left alone it would replay round 1's pairing for every later round, and worse,
        an ordinary ``fem.solve()`` afterwards would silently get the searched answer.

        The ordinary (non-parametric) nonlinear path populates that cache too: a plain ``fem.solve()``
        is compiled once and reused (``_fem._solve_dispatch``), so without this pop every round after
        the first would replay the first round's pairing. With it each round compiles afresh -- which
        is what it paid before as well: the steady loop re-enters ``_solve_dispatch`` each round, which
        builds fresh closures, so the round is RETRACED regardless of this cache. Measured on the
        stacked-bars fixture, the residual is entered 8 times per round at Python level and the total
        scales linearly with the rounds actually run (16 for 2 rounds, 24 for 3).

        The load-path march does not pay this -- ``_march_eager_contact`` compiles its step once and
        passes the tables as traced arguments (see :mod:`jno.utils.solver.history_march`), which took
        that path from 583 compilations / 18.0 s to 127 / 1.4 s. The steady loop cannot do the same as
        written, because it injects the tables by CLOSURE (``_inject`` above) rather than threading
        them through ``_solve_dispatch``, and a captured table is baked in at trace time -- which is
        the very thing this pop exists to defeat. Fixing it means threading ``args`` through the steady
        solve entry point; not done.
        """
        op.__dict__.pop("_eager_solve_cache", None)

    try:
        fem._in_contact_loop = True  # the rounds re-enter `_solve_dispatch` with contact=None, by design
        op.residual = lambda u, args=None, _b=base_res: _b(u, _inject(args))
        if base_jac is not None:
            op.jacobian = lambda u, args=None, _b=base_jac: _b(u, _inject(args))

        # Round 1 must ALREADY use a searched pairing, not the frozen one. The build-time tables are
        # built unbounded -- every secondary point clamps to its nearest main facet however far away --
        # so on a closed body the points on the FAR side pair with a main surface that sits behind them,
        # `g0 = n . (Phi(x) - x)` comes out large and negative, and a penalty reads that as a huge
        # interpenetration. Measured on a gear pair: |u|max 5.9e-01 where the rigid drive is 6e-03, and
        # the torque ratio 0.82 against an exact 1.667. `capture` is what excludes those points, and a
        # caller who passed `contact=` asked for the search -- so it applies from the first solve.
        u_prev, moved, du, rel, quiet, hist = None, None, float("inf"), float("inf"), 0, []
        cell["tb"] = repair(np.zeros(int(op.size)), capture=spec.capture)
        for rnd in range(rounds):
            _drop_compiled()
            # Warm-start from the previous round: consecutive rounds differ only in which facets a few
            # quadrature points read, so the last solution is a far better guess than the caller's x0
            # and Newton reaches the new equilibrium in a fraction of the steps.
            kw = dict(kwargs) if u_prev is None else {**kwargs, "x0": u_prev}
            u = np.asarray(fem._solve_dispatch(solve_fn=solve_fn, **kw)).reshape(-1)
            # UNDER-RELAX the fixed point before searching from it. The round map is
            # `u_{k+1} = G(u_k)` with `G = solve . repair`, and it is only a contraction while the
            # pairing barely feeds back into the solution. A FOLLOWER contact normal
            # (`variable(..., follow_normals=True)`) closes that loop -- the normal is a function of
            # `u`, and the traction it carries moves `u` -- and the iteration can then stop
            # contracting entirely: measured on a sheet drawn over a die radius, the pairing settled
            # (0 slots re-paired for four rounds running) while |du|/|u| sat at 5.0e-3, 1.2e-2,
            # 7.0e-3, 8.2e-3 with no downward trend. Damping to `u <- (1-r) u_k + r G(u_k)` leaves
            # the fixed point untouched -- at convergence `G(u) = u` makes the blend the identity --
            # and only changes whether the iteration reaches it.
            u_raw = u
            if u_prev is not None and relax != 1.0:
                u = (1.0 - relax) * u_prev + relax * u_raw
            new = repair(u, capture=spec.capture)
            moved = _pairing_moved(cell["tb"], new)
            du = np.inf if u_prev is None else float(np.abs(u - u_prev).max())
            # RELATIVE to the solution's own size. A floor of 1.0 here turned this into an absolute
            # 1e-6 test, which on a gear whose displacement is 6e-3 asked for four digits more than the
            # answer has -- the pairing had settled (0 slots moving for two rounds) and the loop still
            # raised. The floor exists only to keep 0/0 finite when nothing moved at all.
            scale = max(float(np.abs(u).max()), 1e-30)
            # One argument: `PrintFallback.info` (the no-logging-configured path) takes exactly one,
            # so %-style args would raise here and only here -- in the branch nobody runs under pytest.
            _log.info(f"contact round {rnd + 1}/{rounds}: {moved} slot(s) re-paired, |du| = {du:.3e}")
            # Settled = the SOLUTION has stopped moving, twice running. Not `moved == 0`: a quadrature
            # point sitting on the seam between two adjacent main facets can flip between them forever,
            # and both describe the same surface, so the gap it sees is the same either way. Measured on
            # a sheet-forming march, one such slot chattered for 25 rounds while |du|/|u| sat at 1e-3 --
            # the physics was settled and the facet label was not. Patience (two consecutive quiet
            # rounds) is what separates that from a solution still genuinely drifting.
            quiet = quiet + 1 if du <= spec.tol * scale else 0
            if quiet >= 2 or (moved == 0 and du <= spec.tol * scale):
                fem.contact_rounds = rnd + 1
                # the raw solve, never the blend: the returned field must be one that actually
                # satisfies the residual. At convergence the two agree to within `tol` anyway, and
                # at relax=1.0 they are the same array.
                return u_raw
            cell["tb"], u_prev, rel = new, u, du / scale
            if np.isfinite(du):
                hist.append(du / scale)
    finally:
        fem._in_contact_loop = False
        op.residual, op.jacobian = base_res, base_jac
        _drop_compiled()

    if not np.isfinite(du):  # only ever true after a single round: nothing to difference against
        raise RuntimeError(
            f"fem.solve(contact=...): only {rounds} round was run, so the solution was never compared "
            "against a previous one -- a single round cannot show that the search has settled, however "
            "good its answer looks. Use rounds >= 2."
        )
    if _stalled(hist, spec.tol):
        raise RuntimeError(
            f"fem.solve(contact=...): the search is OSCILLATING, not converging -- over {rounds} rounds "
            f"|du|/|u| cycled between {min(hist):.2e} and {max(hist[len(hist) // 2 :]):.2e} with no downward "
            f"trend, against a tolerance of {spec.tol:.0e}. More rounds will not help: the pairing is "
            "alternating between a small set of configurations. Damp the iteration with "
            "`jno.solve.contact(relax=0.5)` (lower it further if 0.5 still cycles) -- that is the "
            "direct remedy when the pairing feeds back into the solution, as it does with a follower "
            "contact normal. Otherwise take a smaller load step (or a smaller load) so the search "
            "starts nearer its own equilibrium, refine the contacting surface so a quadrature point "
            "is less able to straddle two facets, or loosen `tol=` if this precision is more than the "
            "answer needs."
        )
    if moved == 0 or quiet:
        raise RuntimeError(
            f"fem.solve(contact=...): after {rounds} round(s) the PAIRING has settled -- no quadrature "
            f"point changes which main facet it reads -- but the solution is still moving, by "
            f"{rel:.2e} relative on the last round against a tolerance of {spec.tol:.0e}. The gap keeps "
            "shifting inside the facets it already pairs with, which is an ordinary fixed point and "
            "contracts by roughly 0.2-0.3 per round: raise `rounds=`, or loosen `tol=` if that "
            "precision is more than the answer needs."
        )
    raise RuntimeError(
        f"fem.solve(contact=...): the pairing had not settled after {rounds} round(s) -- {moved} "
        f"quadrature slot(s) still change which main facet they read, and the solution last moved by "
        f"{du:.3e}. Either the search is still converging or it is oscillating between two pairings. "
        f"Raise `rounds=`, or widen `capture=` if points are flickering in and out of the search radius."
    )


@exact_steps()  # the rounds compare successive solves of the same step: see `newton_krylov.exact_steps`
def run_transient_contact_march(fem, spec, *, nonlinear_solve=None, theta=None, block=None, args=None):
    """The EAGER contact time march: the search re-run at every time step, as a host loop.

    The fallback of :func:`transient_contact_stepper` for a per-step solve that needs the pairing's node
    ids concrete (an assembled tangent, whose sparsity pattern is built from them) or a gap whose closest
    point is not re-derived in JAX. It computes the same trajectory, but not under ``jit`` or ``grad``.

    Each step is solved with the current pairing threaded on ``args``, then the search runs at ``x + u``
    of the solved state; the step is re-solved from the same start until the pairing and the state stop
    moving, exactly the test :func:`run_contact_solve` applies to a steady solve and the load-path
    contact march applies per load step. The pairing carries over to the next step, so a step whose
    contact configuration does not change settles in the minimum two rounds.

    Why per step, and not around the march: one pairing applied to the whole march is the pairing of one
    configuration, and a body that slides or arrives during the march meets the facets it faced at the
    start. Why eager: the search is a host-side closest-point projection and cannot run inside the
    ``lax.scan`` of the default march, so this march is NOT reverse-mode differentiable, where the
    default one is. A step whose search finds nothing in range is open there (a body still in flight);
    the steady solve raises on that instead.
    """
    import jax
    import jax.numpy as jnp

    from .backend_blocks import _block_time_grid
    from .history_march import _TRANSIENT_ADVICE, _check_march_converged

    block = getattr(fem, "_op", None) if block is None else block
    args = dict(args or {})
    if any(isinstance(v, jax.core.Tracer) for v in jax.tree_util.tree_leaves(args)):
        raise NotImplementedError(
            "fem.solve(contact=...) on a time march under jit/grad/vmap with this per-step solve: it needs the "
            "pairing's node ids concrete (an assembled tangent), so it runs as a host loop, which a transform "
            "cannot trace. Use the default matrix-free Newton (drop `nonlinear=`), which marches traced and "
            "differentiates."
        )
    repair = getattr(block, "repair_contact", None)
    if repair is None or not getattr(block, "contact_pairs", None):
        raise ValueError(
            "fem.solve(contact=...) on a time march, but this form has no contact search to re-run: either it "
            "declares no `u.gap(secondary, main)`, or its time block is linear, where a gap cannot act (the "
            "contact law -- a penalty or Nitsche's [.]_- -- makes the form nonlinear). Add the gap to the "
            "term list, or drop `contact=`."
        )
    if getattr(fem, "_periodic", None) is not None:
        raise NotImplementedError(
            "fem.solve(contact=...) on a time march with a periodic tie is not wired: the march state is the "
            "periodic-REDUCED vector and the search needs the full displacement. Drop the tie or `contact=`."
        )
    rounds = int(spec.rounds)
    if rounds < 1:
        raise ValueError(f"fem.solve(contact=...): rounds must be at least 1, got {rounds}.")
    relax = float(getattr(spec, "relax", 1.0))
    if not (0.0 < relax <= 1.0):
        raise ValueError(f"fem.solve(contact=...): relax must lie in (0, 1], got {relax}.")
    lo, hi = block.contact_state_slice
    _s0f = getattr(block, "state0_fn", None)
    s0 = jnp.asarray(_s0f(args) if _s0f is not None else block.state0).reshape(-1)
    hi = s0.shape[0] if hi is None else hi
    grid = np.asarray(_block_time_grid(block), dtype=float)
    dt = float(block.dt)
    th = theta if theta is not None else float((block.metadata or {}).get("theta", 1.0))

    def disp(y):
        return np.asarray(y).reshape(-1)[lo:hi]

    def _eager(w, t, tables):
        return block.step(
            w, t, dt, args={**args, "__gap_tables__": tables}, theta=th, nonlinear_solve=nonlinear_solve, report=True
        )

    # ONE compiled step per pairing PATTERN. The assembled tangent's sparsity is built from the pairing's
    # node ids, so those must be concrete: they are closed over, and the step is compiled again only when a
    # quadrature point moves to another main facet. The weights and offsets are values and ride in as traced
    # arguments, so the rounds and steps that keep the pattern reuse one program. Measured on a block
    # landing on a disk: an eager step retraced its Newton loop on every call, about 400x slower, with a
    # bit-identical result. At most `_KEEP` programs are held; each pins its own constants.
    _wants_jac = bool(getattr(nonlinear_solve, "wants_jacobian", nonlinear_solve is None))
    # a matrix-free Newton builds no pattern, so the whole pairing rides in traced: one program for the march
    _static = ("ids", "ids_full", "faces") if _wants_jac else ("faces",)
    _keep, compiled = 8, {}
    _eager_only = [False]

    def step(w, t, tables):
        if _eager_only[0]:
            return _eager(w, t, tables)
        st = {k: {f: v for f, v in d.items() if f in _static} for k, d in tables.items()}
        dy = {k: {f: v for f, v in d.items() if f not in _static} for k, d in tables.items()}
        key = b"".join(np.asarray(v).tobytes() for k in sorted(st) for _f, v in sorted(st[k].items()))
        fn = compiled.pop(key, None)
        if fn is None:
            fn = jax.jit(
                lambda w_, t_, dy_, a_, _st=st: block.step(
                    w_, t_, dt, args={**a_, "__gap_tables__": {k: {**_st[k], **dy_[k]} for k in _st}}, theta=th,
                    nonlinear_solve=nonlinear_solve, report=True,
                )
            )  # fmt: skip
        compiled[key] = fn  # most recently used last
        while len(compiled) > _keep:
            compiled.pop(next(iter(compiled)))
        try:
            return fn(w, jnp.asarray(t, dtype=jnp.asarray(w).dtype), dy, args)
        except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError) as err:
            # a `nonlinear=` slot that reads concrete values inside its solve: correct eagerly, only slower
            _eager_only[0] = True
            compiled.clear()
            _log.info(
                "fem.solve(contact=...) time march: the step does not compile with the pairing as an argument "
                f"({type(err).__name__}); every step runs eagerly instead, which retraces it each call."
            )
            return _eager(w, t, tables)

    tables = repair(disp(s0), capture=spec.capture, allow_open=True)
    y, traj, n_steps = s0, [s0], grid.size - 1
    for k in range(n_steps):
        t = float(grid[k])
        y_prev, settled, moved, rel, quiet, hist = None, False, None, float("inf"), 0, []
        for rnd in range(rounds):
            yn, r_end, r_start = step(y, t, tables)
            _check_march_converged(
                jnp.asarray(r_end)[None],
                jnp.asarray(r_start)[None],
                grid[k + 1 : k + 2],
                nonlinear_solve,
                what="transient contact march",
                coord="t",
                advice=_TRANSIENT_ADVICE,
            )
            yn_raw = np.asarray(yn)
            yn_np = yn_raw if y_prev is None or relax == 1.0 else (1.0 - relax) * y_prev + relax * yn_raw
            new = repair(disp(yn_np), capture=spec.capture, allow_open=True)
            moved = _pairing_moved(tables, new)
            du = np.inf if y_prev is None else float(np.abs(yn_np - y_prev).max())
            # the state carries velocities too, and a body at rest at t0 has |u| = 0: scale by the march so far
            scale = max(float(np.abs(yn_np).max()), float(np.abs(np.asarray(y)).max()), 1e-30)
            tables, y_prev, rel = new, yn_np, du / scale
            if np.isfinite(du):
                hist.append(du / scale)
            _log.info(
                f"contact march step {k + 1}/{n_steps} (t={grid[k + 1]:.4g}) round {rnd + 1}/{rounds}: "
                f"{moved} slot(s) re-paired, |dy|/|y| = {du / scale:.3e}"
            )
            quiet = quiet + 1 if du <= spec.tol * scale else 0
            if quiet >= 2 or (moved == 0 and du <= spec.tol * scale):
                settled = True
                break
        if not settled and _stalled(hist, spec.tol):
            raise RuntimeError(
                f"fem.solve(contact=...): time step {k + 1}/{n_steps} (t = {grid[k + 1]:.4g}) is OSCILLATING, "
                f"not converging -- over {rounds} rounds |dy|/|y| cycled between {min(hist):.2e} and "
                f"{max(hist[len(hist) // 2 :]):.2e} with no downward trend. Damp the search with "
                "`jno.solve.contact(relax=0.5)`, take a smaller time step, or refine the contacting surface."
            )
        if not settled:
            raise RuntimeError(
                f"fem.solve(contact=...): time step {k + 1}/{n_steps} (t = {grid[k + 1]:.4g}) did not settle in "
                f"{rounds} round(s) -- "
                + (
                    f"{moved} quadrature slot(s) still change which main facet they read"
                    if moved
                    else f"the pairing is settled but the state still moves by {rel:.2e} relative against a "
                    f"tolerance of {spec.tol:.0e}"
                )
                + ". Raise `rounds=`, loosen `tol=`, or take a smaller time step."
            )
        y = jnp.asarray(y_prev if relax != 1.0 else yn).reshape(-1)
        traj.append(y)
    return jnp.stack(traj)


def _contact_march_checks(fem, spec, block):
    """The structural refusals shared by the traced and the eager contact march; ``(repair, rounds, relax)``."""
    repair = getattr(block, "repair_contact", None)
    if repair is None or not getattr(block, "contact_pairs", None):
        raise ValueError(
            "fem.solve(contact=...) on a time march, but this form has no contact search to re-run: either it "
            "declares no `u.gap(secondary, main)`, or its time block is linear, where a gap cannot act (the "
            "contact law -- a penalty or Nitsche's [.]_- -- makes the form nonlinear). Add the gap to the "
            "term list, or drop `contact=`."
        )
    if getattr(fem, "_periodic", None) is not None:
        raise NotImplementedError(
            "fem.solve(contact=...) on a time march with a periodic tie is not wired: the march state is the "
            "periodic-REDUCED vector and the search needs the full displacement. Drop the tie or `contact=`."
        )
    rounds = int(spec.rounds)
    if rounds < 1:
        raise ValueError(f"fem.solve(contact=...): rounds must be at least 1, got {rounds}.")
    relax = float(getattr(spec, "relax", 1.0))
    if not (0.0 < relax <= 1.0):
        raise ValueError(f"fem.solve(contact=...): relax must lie in (0, 1], got {relax}.")
    return repair, rounds, relax


def _raise_unsettled_step(t_k, rounds, spec, settled, moved, rel, hist):
    """The eager march's per-step verdicts, for a traced step's round record (run on the host)."""
    if settled:
        return
    h = [float(v) for v in hist if np.isfinite(v)]
    if _stalled(h, spec.tol):
        raise RuntimeError(
            f"fem.solve(contact=...): the time step to t = {t_k:.4g} is OSCILLATING, not converging -- over "
            f"{rounds} rounds |dy|/|y| cycled between {min(h):.2e} and {max(h[len(h) // 2 :]):.2e} with no "
            "downward trend. Damp the search with `jno.solve.contact(relax=0.5)`, take a smaller time step, or "
            "refine the contacting surface."
        )
    raise RuntimeError(
        f"fem.solve(contact=...): the time step to t = {t_k:.4g} did not settle in {rounds} round(s) -- "
        + (
            f"{int(moved)} quadrature slot(s) still change which main facet they read"
            if moved
            else f"the pairing is settled but the state still moves by {rel:.2e} relative against a "
            f"tolerance of {spec.tol:.0e}"
        )
        + ". Raise `rounds=`, loosen `tol=`, or take a smaller time step."
    )


def _contact_block(block, step):
    """``block`` whose :meth:`step` is ``step``: a dynamic subclass, so the copies a march makes of its block
    (``dataclasses.replace`` when hoisting time-invariant pieces, ``copy`` for a window) keep it."""
    import copy

    cls = type(f"Contact{type(block).__name__}", (type(block),), {"step": step})
    out = copy.copy(block)
    out.__class__ = cls
    return out


def transient_contact_stepper(fem, spec, *, nonlinear_solve=None, linear_solve=None, theta=None, time=None):
    """``stepper(block, args, save_ts)``: a time march (``u.t`` / ``u.tt``) with the contact search run
    again at EVERY implicit solve, TRACED -- under ``jit``, and reverse-mode differentiable.

    The march is the scheme's own (the default theta march, or ``time=`` -- ``theta``, ``sdirk``, ``bdf2``,
    ``adaptive`` over them), on a block whose ``step`` is contact-aware: every implicit solve the scheme
    asks for runs the rounds of the eager march (solve with the current pairing, search at ``x + u``,
    repeat until the pairing and the state stop moving) as a ``lax.while_loop`` on stop-gradient inputs,
    the search a host ``pure_callback`` (the tables keep fixed shapes however the bodies move). The solve's
    answer is then one more solve, from the DIFFERENTIABLE start, at the converged pairing and warm-started
    at the converged state: it lands where the rounds did, and its implicit gradient (``custom_root``) is
    the gradient of the step. That gradient is exact with the pairing's discrete part -- which main facet
    each point reads -- held fixed, because the gap re-derives the closest point on that facet from the
    state (see ``_gap_gather``); a point crossing to another facet is a kink, where it is one-sided.

    A step that does not settle raises from a host callback, under ``jit`` too.

    Needs the per-step solve to take the pairing's node ids as traced values, which the matrix-free
    Newton does (the default). An assembled tangent builds its pattern from them, and a gap on facets
    whose closest point is not re-derived in JAX would differentiate wrongly; both march eagerly
    (:func:`run_transient_contact_march`, the theta march only), not under a transform.
    """
    import jax
    import jax.numpy as jnp

    from .backend_blocks import (
        SemidiscreteTimeBlock,
        _block_time_grid,
        _default_transient_integrate,
        _resample_trajectory,
        _theta_degree,
    )

    block0 = fem._op
    repair, rounds, relax = _contact_march_checks(fem, spec, block0)
    wants_jac = bool(getattr(nonlinear_solve, "wants_jacobian", nonlinear_solve is None))
    consistent = set(getattr(block0, "contact_consistent", ()) or ()) >= set(block0.contact_pairs)

    if wants_jac or not consistent:
        why = (
            "the per-step solve assembles its tangent from the pairing's node ids"
            if wants_jac
            else "a contact pair's facets (quadrilaterals, or an enriched field) have no JAX closest point"
        )
        if time is not None and not hasattr(time, "theta"):
            raise NotImplementedError(
                f"fem.solve(contact=..., time={time!r}) marches traced, and this one cannot: {why}. Use the "
                "default matrix-free Newton, or the default theta scheme."
            )

        def eager_stepper(block, args, save_ts):
            _log.info(f"fem.solve(contact=...) time march runs eagerly: {why}.")
            traj = run_transient_contact_march(
                fem, spec, nonlinear_solve=nonlinear_solve, theta=theta, block=block, args=args
            )
            grid = jnp.asarray(_block_time_grid(block), traj.dtype)
            th = theta if theta is not None else float((block.metadata or {}).get("theta", 1.0))
            return _resample_trajectory(traj, grid, save_ts, traj.dtype, _theta_degree(th))

        eager_stepper.eager = why  # `fem.solve` evaluates it at once: it cannot sit inside a compiled node
        return eager_stepper

    lo, hi = block0.contact_state_slice
    n_state = int(np.asarray(block0.state0).reshape(-1).shape[0])
    hi = n_state if hi is None else hi
    _F = ("ids", "w", "ids_full", "w_full", "g0_full", "g0")
    ref = repair(np.zeros(hi - lo), capture=spec.capture, allow_open=True)
    keys = sorted(ref)
    layout = [(k, f, np.asarray(ref[k][f]).shape, np.asarray(ref[k][f]).dtype) for k in keys for f in _F]
    faces = {k: ref[k]["faces"] for k in keys}
    shapes = tuple(jax.ShapeDtypeStruct(sh, dt) for *_, sh, dt in layout)
    tol = float(spec.tol)
    sg = jax.lax.stop_gradient

    def _host_search(d):
        tb = repair(np.asarray(d), capture=spec.capture, allow_open=True)
        return tuple(np.asarray(tb[k][f], dtype=dt).reshape(sh) for k, f, sh, dt in layout)

    def search(d):
        flat = jax.pure_callback(_host_search, shapes, d)
        out = {k: {"faces": faces[k]} for k in keys}
        for (k, f, _sh, _dt), a in zip(layout, flat):
            out[k][f] = a
        return out

    def n_moved(a, b):
        # a slot moved when it reads other nodes, or flipped between active and inactive (`_pairing_moved`)
        tot = jnp.zeros((), jnp.int32)
        for k in keys:
            m = jnp.any(a[k]["ids_full"] != b[k]["ids_full"], axis=-1)
            m = m | ((jnp.sum(a[k]["w_full"], -1) > 0) != (jnp.sum(b[k]["w_full"], -1) > 0))
            tot = tot + jnp.sum(m).astype(jnp.int32)
        return tot

    def _verdict(t_next, settled, mv, rel, hist):
        _raise_unsettled_step(float(t_next), rounds, spec, bool(settled), int(mv), float(rel), np.asarray(hist))

    def contact_step(self, u, t, dt, args=None, theta=None, *, linear_solve=None, nonlinear_solve=None,
                     report=False, tangent=None, guess=None):  # fmt: skip
        base = SemidiscreteTimeBlock.step
        args = dict(args or {})
        u = jnp.asarray(u).reshape(-1)
        dtype = u.dtype

        def solve(y_start, a, tables, y_guess, rep):
            return base(
                self, y_start, t, dt, args={**a, "__gap_tables__": tables}, theta=theta, linear_solve=linear_solve,
                nonlinear_solve=nonlinear_solve, report=rep, guess=y_guess,
            )  # fmt: skip

        # The ROUNDS find the pairing; nothing flows back through them (a while_loop has no reverse mode, and
        # the search is a host callback), so they see stop-gradient copies of everything.
        ys, a_s = sg(u), jax.tree_util.tree_map(sg, args)
        g0 = ys if guess is None else sg(jnp.asarray(guess, dtype).reshape(-1))
        tabs = search(ys[lo:hi])

        def cond(st):
            return (st[0] < rounds) & ~st[5]

        def body(st):
            r, y_last, cur, _used, quiet, _settled, _mv, _rel, hist = st
            yn = solve(ys, a_s, cur, y_last, False)
            yr = jnp.where(r == 0, yn, (1.0 - relax) * y_last + relax * yn) if relax != 1.0 else yn
            new = search(yr[lo:hi])
            mv = n_moved(cur, new)
            du = jnp.where(r == 0, jnp.inf, jnp.max(jnp.abs(yr - y_last)))
            # the state carries velocities too, and a body at rest at t0 has |u| = 0: scale by the march so far
            scale = jnp.maximum(jnp.maximum(jnp.max(jnp.abs(yr)), jnp.max(jnp.abs(ys))), 1e-30)
            small = du <= tol * scale
            quiet = jnp.where(small, quiet + 1, 0)
            settled = (quiet >= 2) | ((mv == 0) & small)
            hist = hist.at[r].set(jnp.where(r == 0, jnp.nan, du / scale))
            return (r + 1, yr, new, cur, quiet, settled, mv, du / scale, hist)

        st0 = (
            jnp.zeros((), jnp.int32), g0, tabs, tabs, jnp.zeros((), jnp.int32), jnp.asarray(False),
            jnp.zeros((), jnp.int32), jnp.asarray(jnp.inf, dtype), jnp.full((rounds,), jnp.nan, dtype),
        )  # fmt: skip
        _r, y_conv, _nxt, used, _q, settled, mv, rel, hist = jax.lax.while_loop(cond, body, st0)
        jax.debug.callback(_verdict, t + dt, settled, mv, rel, hist)
        # The answer, differentiable: the same equations at the converged pairing, from the real start.
        out = solve(u, args, jax.tree_util.tree_map(sg, used), sg(y_conv), report)
        return out if tangent is None else (out, tangent)

    def stepper(block, args, save_ts):
        cblk = _contact_block(block, contact_step)
        if time is None:
            return _default_transient_integrate(
                cblk, args, save_ts, linear_solve=linear_solve, nonlinear_solve=nonlinear_solve, theta=theta
            )
        return time.integrate(cblk, args, save_ts, linear_solve=linear_solve, nonlinear_solve=nonlinear_solve)

    return stepper
