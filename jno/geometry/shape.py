"""``shape`` -- a friendly, immutable geometry build-plan over gmsh-OpenCASCADE.

A ``shape`` records *what to build*, not a mesh: primitive leaves combined by boolean
operators (``-`` cut, ``|`` fuse, ``&`` intersect) and dimension transitions
(``.extrude``). It touches gmsh only inside :meth:`build` (delegated to
:mod:`jno.geometry.emit`), so authoring and the naming/selection algebra stay
pure-Python and testable without a mesher.

Mesh size rides on the shape it describes (``size=`` / :meth:`sized`) -- config on the
term it describes, not a global argument on ``jno.domain``. Primitives auto-name their
boundaries (``left/right/top/bottom``, ``arc``, extrude caps ``front/back``); you select
and merge afterwards with :meth:`edge` (by auto-name) and :meth:`edges_from` (by the
primitive a boundary came from), combining with ``|``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Callable, FrozenSet, Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np

from ..utils.sets import unique_values
from . import parametric as _par
from .primitives import Box, Cylinder, Disk, Line, Polygon, Rect, Sphere, _to3

# Nodes with no closed-form point membership. `sweep` follows an arbitrary path and `fillet`
# *removes* material near edges, so recursing to the child would silently answer for the
# un-filleted solid -- a superset, i.e. a wrong-but-plausible mask. `fillet` is served by
# :meth:`shape.tessellate` instead, which meshes the boundary and nothing else; a curved `sweep`
# is refused there too, because gmsh returns that surface with its seam open.
_NO_ANALYTIC_MEMBERSHIP = ("sweep", "fillet")


def _node_has_membership(node) -> bool:
    """Whether this plan answers ``contains`` in closed form (asked by probing, so there is one
    source of truth for which nodes do and do not)."""
    try:
        _node_contains(node, np.zeros((1, 3)), 0.0)
    except NotImplementedError:
        return False
    return True


def sample_inside(contains_fn, lo, hi, key, n: int, *, batch: int = 0, max_rounds: int = 8):
    """Draw ``n`` points uniformly inside a region, **inside** ``jax.jit`` and without a pool.

    The pool-based route -- draw a big candidate cloud on the host, then reselect from it -- costs
    ``O(pool)`` memory and, once traced, freezes: the compiled function reselects from one baked-in
    cloud forever. This keeps nothing but the answer. Memory is ``O(n + batch)`` regardless of how
    many proposals are rejected, because rejection runs as a ``lax.while_loop`` over a fixed-size
    buffer rather than by accumulating accepted points.

    The compaction is the part worth reading. Accepted points are brought to the front with
    ``argsort(~mask)``, then written at ``cursor + arange(batch)`` with ``mode="drop"``: every slot
    past the buffer, and every rejected row, indexes out of bounds and is discarded by the scatter
    itself. That avoids the clipped-index collisions a ``clip`` would create, and keeps every shape
    static.

    ``lo``/``hi`` may be traced. The proposal is ``lo + u * (hi - lo)``, a reparametrisation, so
    **gradients flow to the bounds** and an objective can move the box a region is drawn from. What
    is not differentiable is acceptance: ``contains_fn`` is a predicate, and a step function has no
    derivative. Widening a shape therefore moves the points that were already inside, but does not
    register the ones that newly became inside.

    Returns ``(points (n, D), n_filled)``. ``n_filled < n`` means the rounds ran out -- a region far
    smaller than its bounding box, or an empty one -- and the trailing rows are unfilled. Check it;
    it is returned rather than raised because a raise cannot cross a trace.

    ``max_rounds`` is a compile-time bound, not a target: the loop is a ``scan`` over that many
    rounds with a ``cond`` that skips the draw once the buffer is full, so an easy shape pays for one
    round and a sliver keeps trying. It is deliberately small -- ``scan`` costs one iteration of
    dispatch per round whether or not the ``cond`` fires, so a generous bound is not free. Raise it
    for a region much smaller than its bounding box, or raise ``batch`` instead, which fills in fewer
    rounds for the same proposals. It is a ``scan`` rather than the more natural ``while_loop``
    because ``while_loop`` has no reverse-mode rule, and losing gradients to the bounds would defeat
    the point.
    """
    lo = jnp.asarray(lo, dtype=float)
    hi = jnp.asarray(hi, dtype=float)
    dim = int(lo.shape[0])
    batch = int(batch) or max(4 * n, 128)

    def round_(carry, _):
        key_, buf, cursor = carry

        def draw(operand):
            key_, buf, cursor = operand
            key_, sub = jax.random.split(key_)
            pts = lo + jax.random.uniform(sub, (batch, dim)) * (hi - lo)
            mask = jnp.asarray(contains_fn(pts), dtype=bool)
            # Each accepted point's slot is its rank among the accepted, which cumsum gives in O(b).
            # Sorting the batch to bring them to the front costs O(b log b) and a full gather for
            # the same result. Rejected rows index n -- out of bounds -- and the scatter drops them.
            rank = jnp.cumsum(mask) - 1
            idx = jnp.where(mask, cursor + rank, n)
            k = jnp.sum(mask)
            return key_, buf.at[idx].set(pts, mode="drop"), jnp.minimum(cursor + k, n)

        # scan runs every round, but cond executes only one branch, so a shape that fills on the
        # first round does not pay for the rest. while_loop would express this more directly and is
        # what this used to do -- it has no reverse-mode rule, so it cost differentiability.
        carry = jax.lax.cond(cursor >= n, lambda o: o, draw, (key_, buf, cursor))
        return carry, None

    init = (key, jnp.zeros((n, dim)), jnp.asarray(0))
    (_, buf, cursor), _ = jax.lax.scan(round_, init, None, length=max_rounds)
    return buf, cursor


def _node_sdf(node, c, xp):
    """Signed distance over the CSG tree. ``c`` is a list of per-axis coordinate expressions.

    Booleans compose as the usual lattice: union is ``min``, intersection is ``max``, and a cut is
    ``max(a, -b)``. Those are EXACT on the boundary -- the zero set is right, which is what a hard
    boundary condition and a material indicator both depend on -- but only a bound on the true
    distance strictly inside a composite. Fillet radii and anything else that needs the real
    distance in the interior should not lean on this.
    """
    from .primitives import SDFS, _safe_sqrt

    kind = node[0]
    if kind == "leaf":
        prim = node[1]
        name = type(prim).__name__
        if name not in SDFS:
            raise NotImplementedError(f"shape.sdf: no signed distance for {name}; have {sorted(SDFS)}.")
        return SDFS[name](prim, c, xp)
    if kind == "fuse":
        return xp.minimum(_node_sdf(node[1]._node, c, xp), _node_sdf(node[2]._node, c, xp))
    if kind == "inter":
        return xp.maximum(_node_sdf(node[1]._node, c, xp), _node_sdf(node[2]._node, c, xp))
    if kind == "cut":
        return xp.maximum(_node_sdf(node[1]._node, c, xp), -_node_sdf(node[2]._node, c, xp))
    if kind == "regions":
        out = None
        for _name, sub in node[1]:
            d = _node_sdf(sub._node, c, xp)
            out = d if out is None else xp.minimum(out, d)
        return out
    if kind == "translate":
        off = np.asarray(node[2], dtype=float)
        return _node_sdf(node[1]._node, [c[i] - float(off[i]) for i in range(len(c))], xp)
    if kind == "rotate":
        R = _rodrigues(node[3], -node[4])  # undo the rotation
        ap = np.asarray(node[2], dtype=float)
        c3 = list(c) + [0.0] * (3 - len(c))
        v = [c3[i] - float(ap[i]) for i in range(3)]
        loc = [sum(float(R[i][j]) * v[j] for j in range(3)) + float(ap[i]) for i in range(3)]
        return _node_sdf(node[1]._node, loc[: len(c)] if len(c) < 3 else loc, xp)
    if kind == "extrude":
        h = float(node[2])
        lo, hi = min(0.0, h), max(0.0, h)
        base = _node_sdf(node[1]._node, [c[0], c[1]], xp)  # the profile lives at z = 0
        axial = xp.maximum(lo - c[2], c[2] - hi)
        outside = _safe_sqrt(xp, xp.maximum(base, 0.0) ** 2 + xp.maximum(axial, 0.0) ** 2)
        return outside + xp.minimum(xp.maximum(base, axial), 0.0)
    raise NotImplementedError(
        f"shape.sdf: a {kind!r} plan has no closed-form signed distance. sweep and fillet are only "
        f"available through the boundary tessellation, which is host-side; revolve is not wired yet."
    )


def _rodrigues(axis_dir, angle):
    """3x3 rotation matrix about ``axis_dir`` by ``angle`` (static, so plain numpy)."""
    u = np.asarray(axis_dir, dtype=float)
    u = u / (np.linalg.norm(u) or 1.0)
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]], dtype=float)
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def _leaf_surfaces(node, A=None, b=None):
    """Every primitive leaf as ``(prim, A, b, measure)``, world = ``A @ local + b``.

    Boolean nodes contribute BOTH operands: a cut's own cut surface is part of the result's boundary
    just as much as what is left of the outer shape, and which parts of each survive is decided later
    by the two-sided membership test rather than by boolean algebra here.
    """
    A = np.eye(3) if A is None else A
    b = np.zeros(3) if b is None else b
    kind = node[0]
    if kind == "leaf":
        return [(node[1], A, b, float(node[1].boundary_measure()))]
    if kind in ("cut", "fuse", "inter"):
        return _leaf_surfaces(node[1]._node, A, b) + _leaf_surfaces(node[2]._node, A, b)
    if kind == "regions":
        return [lf for _n, sub in node[1] for lf in _leaf_surfaces(sub._node, A, b)]
    if kind == "translate":
        return _leaf_surfaces(node[1]._node, A, b + np.asarray(node[2], dtype=float))
    if kind == "rotate":
        R = _rodrigues(node[3], node[4])
        ap = np.asarray(node[2], dtype=float)
        return _leaf_surfaces(node[1]._node, R @ A, R @ (b - ap) + ap)
    raise NotImplementedError(
        f"sample_on_boundary has no traceable surface for a {kind!r} plan. extrude/revolve/sweep/"
        f"fillet boundaries are available host-side through shape.sample_boundary."
    )


def sample_on_boundary(shape, key, n: int, *, eps: float = 1e-6, batch: int = 0, max_rounds: int = 8):
    """Draw ``n`` points on a shape's boundary with outward normals, inside ``jax.jit``.

    The interior is a rejection problem and the boundary is not: it has measure zero, so no proposal
    drawn from a volume ever lands on it. Points come from the primitives' own surfaces instead --
    a circle by angle, a box face by area, a polygon edge by length -- which is exact by construction
    rather than accurate to a mesh size.

    Which of those proposals survive is decided WITHOUT deriving the CSG boundary algebra. A point
    lies on the composite's boundary exactly when its two sides disagree: ``contains(p + eps*d)``
    XOR ``contains(p - eps*d)``. A cut disk's arc that ended up inside a fused rectangle has both
    sides inside and is dropped; a rectangle edge that was cut away has both sides outside and is
    dropped too. The same test gives the ORIENTATION for free -- outward is whichever side is not
    inside -- so a primitive never needs to know its own winding, and a subtracted operand's normal
    comes out flipped without a special case.

    ``eps`` is the probe distance for that test. It must be smaller than the thinnest feature, or two
    genuinely distinct surfaces are read as one.

    Returns ``(points (n, 3), normals (n, 3), n_filled)``, with the same fixed-buffer compaction and
    the same ``n_filled < n`` reporting as :func:`sample_inside`.
    """
    from .primitives import SURFACE_SAMPLERS

    leaves = _leaf_surfaces(shape._node)
    total = sum(m for _, _, _, m in leaves) or 1.0
    # The buffer fills in batch order, so a leaf whose share alone exceeds the free space takes
    # every slot and the ones after it never appear: at batch = 4n, `rect - disk` drew 4000/4000
    # points on the rectangle and none on the cut arc. Shuffling the batch fixes it and costs more
    # than everything else combined -- a 400k permutation measured 144 ms against 0.4 ms for the
    # membership tests. Sizing the batch to n instead means every leaf's share is at most its own
    # proportion of the buffer, so ordering cannot starve anyone and no shuffle is needed.
    batch = int(batch) or max(n, 128)
    plan = []
    for prim, A, b, m in leaves:
        name = type(prim).__name__
        if name not in SURFACE_SAMPLERS:
            raise NotImplementedError(
                f"sample_on_boundary has no traceable surface sampler for {name}; available: {sorted(SURFACE_SAMPLERS)}."
            )
        share = max(1, int(round(batch * m / total)))
        plan.append((SURFACE_SAMPLERS[name], prim, jnp.asarray(A), jnp.asarray(b), share))

    def round_(carry, _):
        key_, buf, nbuf, cursor = carry

        def draw(operand):
            key_, buf, nbuf, cursor = operand
            key_, *subs = jax.random.split(key_, len(plan) + 1)
            pts, dirs = [], []
            for (fn, prim, A, b, share), sk in zip(plan, subs):
                q, d = fn(prim, sk, share)
                pts.append(q @ A.T + b)
                dirs.append(d @ A.T)
            p = jnp.concatenate(pts, axis=0)
            d = jnp.concatenate(dirs, axis=0)
            d = d / jnp.maximum(jnp.linalg.norm(d, axis=1, keepdims=True), 1e-30)
            dim = shape.dim if isinstance(getattr(shape, "dim", None), int) else p.shape[1]
            plus = jnp.asarray(shape.contains(p[:, :dim] + eps * d[:, :dim]), dtype=bool)
            minus = jnp.asarray(shape.contains(p[:, :dim] - eps * d[:, :dim]), dtype=bool)
            on = plus ^ minus  # exactly one side inside -> a real boundary point
            nrm = jnp.where(plus[:, None], -d, d)  # outward is the side that is NOT inside
            rank = jnp.cumsum(on) - 1
            idx = jnp.where(on, cursor + rank, n)
            return (
                key_,
                buf.at[idx].set(p, mode="drop"),
                nbuf.at[idx].set(nrm, mode="drop"),
                jnp.minimum(cursor + jnp.sum(on), n),
            )

        return jax.lax.cond(cursor >= n, lambda o: o, draw, (key_, buf, nbuf, cursor)), None

    init = (key, jnp.zeros((n, 3)), jnp.zeros((n, 3)), jnp.asarray(0))
    (_, buf, nbuf, cursor), _ = jax.lax.scan(round_, init, None, length=max_rounds)
    return buf, nbuf, cursor


def _xp(pts):
    """The array module to evaluate membership with: ``jnp`` under a JAX trace, else ``numpy``.

    Membership was numpy-only, so ``contains`` could not be traced and nothing downstream of it --
    in particular sampling a shape -- could run inside ``jax.jit``. Dispatching per call rather than
    converting the module wholesale keeps the eager path returning numpy arrays exactly as before,
    which the mesher and the region-to-node-subset lookup rely on.
    """
    import jax

    return jnp if isinstance(pts, jax.core.Tracer) or isinstance(pts, jax.Array) else np


def _set_z0(p, xp):
    """``p`` with its z column zeroed -- in place for numpy, functionally for JAX."""
    if xp is np:
        out = p.copy()
        out[:, 2] = 0.0
        return out
    return p.at[:, 2].set(0.0)


def _rotate_points(pts, axis_point, axis_dir, angle):
    """Rodrigues rotation of ``(N, 3)`` points about the axis — the vectorised twin of
    :func:`jno.geometry.naming._rotate_point`, which does the same for one point."""
    p = np.asarray(axis_point, dtype=float)
    u = np.asarray(axis_dir, dtype=float)
    u = u / (np.linalg.norm(u) or 1.0)
    v = pts - p
    c, s = math.cos(angle), math.sin(angle)
    xp = _xp(pts)
    return p + v * c + xp.cross(u, v) * s + u * ((v @ u) * (1.0 - c))[:, None]


def _revolve_coords(pts, axis_point, axis_dir):
    """``(meridian_xy, azimuth)`` for revolved points: the 2-D profile coords each point came
    from, and how far round the sweep it sits. Mirrors :func:`naming._revolve_profile_coords`
    (same x-/y-axis-through-the-origin restriction) and adds the azimuth a partial sweep needs."""
    xp = _xp(pts)
    X, Y, Z = pts[:, 0], pts[:, 1], pts[:, 2]
    ax, ay, az = axis_dir
    at_origin = all(abs(c) < 1e-9 for c in axis_point)
    if at_origin and abs(ay) > 1e-9 and abs(ax) < 1e-9 and abs(az) < 1e-9:  # y-axis
        # rotating the profile (z=0, x>0) by s sends it to (X cos s, Y, -X sin s)
        return xp.stack([xp.hypot(X, Z), Y], axis=1), xp.mod(xp.arctan2(-Z, X), 2.0 * math.pi)
    if at_origin and abs(ax) > 1e-9 and abs(ay) < 1e-9 and abs(az) < 1e-9:  # x-axis
        return xp.stack([X, xp.hypot(Y, Z)], axis=1), xp.mod(xp.arctan2(Z, Y), 2.0 * math.pi)
    raise NotImplementedError(
        f"revolve currently supports the x- or y-axis through the origin; got axis_point={axis_point}, axis_dir={axis_dir}."
    )


def _node_contains(node, pts, tol):
    """Analytic point membership over the CSG tree — leaves, booleans and rigid/sweep transforms.

    Transforms are handled by mapping the *query point* into the child's own frame and recursing,
    which is the same strategy :func:`jno.geometry.naming._classify` uses for boundary naming.
    No gmsh.
    """
    xp = _xp(pts)
    kind = node[0]
    if kind == "leaf":
        return xp.asarray(node[1].contains(pts, tol), dtype=bool)
    if kind == "cut":
        # The subtrahend is tested EXCLUSIVELY (-tol): `A - B` keeps the cut surface itself, which
        # is where gmsh puts nodes. Testing B inclusively rejected every node on a hole's boundary
        # -- 8% of an annulus mesh, 14% of a box with a spherical void, measured.
        return _node_contains(node[1]._node, pts, tol) & ~_node_contains(node[2]._node, pts, -tol)
    if kind == "fuse":
        return _node_contains(node[1]._node, pts, tol) | _node_contains(node[2]._node, pts, tol)
    if kind == "inter":
        return _node_contains(node[1]._node, pts, tol) & _node_contains(node[2]._node, pts, tol)
    if kind == "regions":
        mask = xp.zeros(len(pts), dtype=bool)
        for _name, sub in node[1]:
            mask |= _node_contains(sub._node, pts, tol)
        return mask
    if kind == "translate":
        return _node_contains(node[1]._node, _to3(pts) - np.asarray(node[2], dtype=float), tol)
    if kind == "rotate":
        local = _rotate_points(_to3(pts), node[2], node[3], -node[4])  # undo the rotation
        return _node_contains(node[1]._node, local, tol)
    if kind == "extrude":
        p = _to3(pts)
        height = float(node[2])
        lo, hi = min(0.0, height), max(0.0, height)
        within = (p[:, 2] >= lo - tol) & (p[:, 2] <= hi + tol)
        base = _set_z0(p, xp)  # the height is consumed here; the base lives in its own z=0 plane
        return within & _node_contains(node[1]._node, base, tol)
    if kind == "revolve":
        axis_point, axis_dir, angle = node[2], node[3], node[4]
        meridian, azimuth = _revolve_coords(_to3(pts), axis_point, axis_dir)
        swept = xp.ones(len(pts), dtype=bool)
        if abs(angle - 2.0 * math.pi) > 1e-9:  # a partial sweep only fills part of the turn
            span = abs(angle)
            atol = tol
            swept = (azimuth <= span + atol) | (azimuth >= 2.0 * math.pi - atol)
        return swept & _node_contains(node[1]._node, meridian, tol)
    raise NotImplementedError(
        f"shape.contains has no closed-form point membership for a {kind!r} node. Supported "
        f"analytically: primitive leaves, '-'/'|'/'&' (cut/fuse/inter), regions, translate, "
        f"rotate, extrude and revolve. A {kind!r} shape is sampled through its boundary "
        f"tessellation instead — call shape.sample_interior/sample_boundary rather than "
        f"shape.contains, or tag that region another way."
    )


def _node_bounds(node):
    """Axis-aligned bounding box ``(lo, hi)`` of the CSG tree as two 3-vectors, no gmsh.

    Every case returns a **superset** of the true extent, never a subset: that is what lets it
    serve as the proposal box for rejection sampling. ``cut`` keeps the left operand's box (the
    difference can only shrink) and ``rotate``/``revolve`` bound the swept envelope rather than
    tracking it exactly.
    """
    kind = node[0]
    if kind == "leaf":
        lo, hi = node[1].bounds()
        return np.asarray(lo, dtype=float), np.asarray(hi, dtype=float)
    if kind == "cut":
        return _node_bounds(node[1]._node)  # A - B is contained in A
    if kind in ("fuse", "inter"):
        alo, ahi = _node_bounds(node[1]._node)
        blo, bhi = _node_bounds(node[2]._node)
        if kind == "fuse":
            return np.minimum(alo, blo), np.maximum(ahi, bhi)
        return np.maximum(alo, blo), np.minimum(ahi, bhi)
    if kind == "regions":
        boxes = [_node_bounds(sub._node) for _name, sub in node[1]]
        return (
            np.min(np.stack([b[0] for b in boxes]), axis=0),
            np.max(np.stack([b[1] for b in boxes]), axis=0),
        )
    if kind == "translate":
        lo, hi = _node_bounds(node[1]._node)
        d = np.asarray(node[2], dtype=float)
        return lo + d, hi + d
    if kind == "rotate":
        lo, hi = _node_bounds(node[1]._node)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        moved = _rotate_points(corners, node[2], node[3], node[4])
        return moved.min(axis=0), moved.max(axis=0)
    if kind == "extrude":
        lo, hi = _node_bounds(node[1]._node)
        height = float(node[2])
        lo, hi = lo.copy(), hi.copy()
        lo[2], hi[2] = min(0.0, height), max(0.0, height)
        return lo, hi
    if kind == "revolve":
        lo, hi = _node_bounds(node[1]._node)  # the profile, in its own (x, y) meridian plane
        axis_point, axis_dir = node[2], node[3]
        _ax, ay, _az = axis_dir
        at_origin = all(abs(c) < 1e-9 for c in axis_point)
        if at_origin and abs(ay) > 1e-9:  # y-axis: profile x is the radius, profile y the height
            r = max(abs(lo[0]), abs(hi[0]))
            return np.array([-r, lo[1], -r]), np.array([r, hi[1], r])
        # x-axis: profile x runs along the axis, profile y is the radius
        r = max(abs(lo[1]), abs(hi[1]))
        return np.array([lo[0], -r, -r]), np.array([hi[0], r, r])
    raise NotImplementedError(
        f"shape.bounds has no closed-form bounding box for a {kind!r} node; its extent comes "
        f"from the boundary tessellation instead (shape.tessellate)."
    )


def _rotate_dirs(vecs, axis_dir, angle):
    """Rodrigues rotation of direction vectors — like :func:`_rotate_points` with no origin shift,
    so a normal rotates with its surface instead of being dragged by the axis offset."""
    return _rotate_points(vecs, (0.0, 0.0, 0.0), axis_dir, angle)


class _Moved:
    """A boundary source wrapped in a rigid transform: draws from ``inner`` and maps the points
    (and normals) into the parent frame, so a translated/rotated leaf still samples exactly."""

    def __init__(self, inner, translate=None, rotate=None):
        self._inner, self._translate, self._rotate = inner, translate, rotate

    def boundary_measure(self):
        return self._inner.boundary_measure()  # rigid motions preserve length and area

    def sample_boundary(self, n, rng):
        pts, nrm = self._inner.sample_boundary(n, rng)
        if self._rotate is not None:
            axis_point, axis_dir, angle = self._rotate
            pts = _rotate_points(pts, axis_point, axis_dir, angle)
            nrm = _rotate_dirs(nrm, axis_dir, angle)
        if self._translate is not None:
            pts = pts + np.asarray(self._translate, dtype=float)
        return pts, nrm


class _ExtrudedSurface:
    """The boundary of ``extrude(base, height)``: the swept lateral wall plus the two flat caps.

    The lateral wall is the base's own boundary carried to a uniform height (its 2-D outward normal
    is already the 3-D one); each cap is the base's *interior* at a fixed z with normal -/+ z. The
    cap-versus-wall split is weighted by the base area, which is estimated by Monte Carlo -- the
    only inexact step here, and it affects how the draws are *shared* between wall and cap, never
    where an individual point lands.
    """

    _AREA_SAMPLES = 20_000

    def __init__(self, base, height):
        self._base, self._h = base, float(height)
        lo, hi = (np.asarray(v, dtype=float) for v in base.bounds())
        span = hi - lo
        box = float(np.prod(span[span > 0.0])) if np.any(span > 0.0) else 0.0
        rng = np.random.default_rng(0)  # fixed: an area estimate must not wobble between calls
        free = span > 0.0
        cand = np.tile(lo, (self._AREA_SAMPLES, 1))
        cand[:, free] += rng.uniform(0.0, 1.0, size=(self._AREA_SAMPLES, int(free.sum()))) * span[free]
        self._area = box * float(np.mean(_node_contains(base._node, cand, 0.0)))
        self._perimeter = _node_boundary_measure(base._node)

    def boundary_measure(self):
        return self._perimeter * abs(self._h) + 2.0 * self._area

    def sample_boundary(self, n, rng):
        lateral = self._perimeter * abs(self._h)
        w = np.array([lateral, self._area, self._area], dtype=float)
        f = rng.choice(3, size=n, p=w / w.sum())
        pts = np.zeros((n, 3))
        nrm = np.zeros((n, 3))
        lo, hi = min(0.0, self._h), max(0.0, self._h)
        sel = f == 0
        if sel.any():
            k = int(sel.sum())
            wall, wall_n = self._base.sample_boundary(k, rng)
            wall = wall.copy()
            wall[:, 2] = rng.uniform(lo, hi, size=k)
            pts[sel], nrm[sel] = wall, wall_n
        for cap, z, sign in ((1, lo, -1.0), (2, hi, 1.0)):
            sel = f == cap
            if sel.any():
                k = int(sel.sum())
                face = self._base.sample_interior(k, rng)
                face = face.copy()
                face[:, 2] = z
                pts[sel] = face
                nrm[sel] = np.array([0.0, 0.0, sign])
        return pts, nrm


class _RevolvedSurface:
    """The boundary of ``revolve(profile, axis, angle)``: the swept wall plus, for a partial sweep,
    the two flat end caps.

    A profile boundary point at meridian ``(p, h)`` sweeps a circle of radius ``p``, so the swept
    area element is ``angle * p * dl`` (Pappus) -- points must therefore be drawn from the profile
    boundary weighted by their **radius**, not uniformly by arclength, or the inner rim of a ring is
    over-sampled relative to the outer. That weighting is done by rejection against the largest
    radius, which keeps every accepted point exactly on the analytic surface.
    """

    _PILOT = 4096

    def __init__(self, profile, axis_point, axis_dir, angle):
        self._profile, self._angle = profile, float(angle)
        self._axis_point, self._axis_dir = axis_point, axis_dir
        _ax, ay, _az = axis_dir
        at_origin = all(abs(c) < 1e-9 for c in axis_point)
        if not at_origin or not (abs(ay) > 1e-9 or abs(_ax) > 1e-9):
            raise NotImplementedError(
                f"revolve sampling supports the x- or y-axis through the origin; got "
                f"axis_point={axis_point}, axis_dir={axis_dir}."
            )
        self._y_axis = abs(ay) > 1e-9
        self._radius_col = 0 if self._y_axis else 1  # which meridian coord is the radius
        rng = np.random.default_rng(0)  # fixed: these are area estimates, they must not wobble
        edge, _n = profile.sample_boundary(self._PILOT, rng)
        self._r_max = float(np.max(np.abs(edge[:, self._radius_col]))) or 1.0
        perimeter = _node_boundary_measure(profile._node)
        self._lateral = abs(self._angle) * float(np.mean(np.abs(edge[:, self._radius_col]))) * perimeter
        self._partial = abs(abs(self._angle) - 2.0 * math.pi) > 1e-9
        self._cap = _ExtrudedSurface(profile, 1.0)._area if self._partial else 0.0

    def boundary_measure(self):
        return self._lateral + 2.0 * self._cap

    def _to_world(self, meridian, s):
        """Lift meridian coords ``(p, h)`` at azimuth ``s`` back to 3-D, matching `_revolve_coords`."""
        p, h = meridian[:, 0], meridian[:, 1]
        if self._y_axis:  # profile x is the radius, profile y the height
            return np.stack([p * np.cos(s), h, -p * np.sin(s)], axis=1)
        return np.stack([p, h * np.cos(s), h * np.sin(s)], axis=1)  # profile y is the radius

    def sample_boundary(self, n, rng):
        w = np.array([self._lateral, self._cap, self._cap], dtype=float)
        f = rng.choice(3, size=n, p=w / w.sum())
        pts = np.zeros((n, 3))
        nrm = np.zeros((n, 3))
        sel = f == 0
        if sel.any():
            k = int(sel.sum())
            got_p, got_n = [], []
            have = 0
            while have < k:
                cand, cand_n = self._profile.sample_boundary(max(4 * (k - have), 256), rng)
                # radius-weighted acceptance: Pappus says area goes as the swept radius
                keep = rng.uniform(0.0, 1.0, size=len(cand)) < np.abs(cand[:, self._radius_col]) / self._r_max
                if keep.any():
                    got_p.append(cand[keep])
                    got_n.append(cand_n[keep])
                    have += int(keep.sum())
            m_pts = np.concatenate(got_p)[:k]
            m_nrm = np.concatenate(got_n)[:k]
            s = rng.uniform(0.0, self._angle, size=k)
            pts[sel] = self._to_world(m_pts, s)
            nrm[sel] = (
                self._to_world(m_nrm, s)
                if not self._y_axis
                else np.stack([m_nrm[:, 0] * np.cos(s), m_nrm[:, 1], -m_nrm[:, 0] * np.sin(s)], axis=1)
            )
        for cap, s_cap, sign in ((1, 0.0, -1.0), (2, self._angle, 1.0)):
            sub = f == cap
            if not sub.any():
                continue
            k = int(sub.sum())
            face = self._profile.sample_interior(k, rng)
            s = np.full(k, s_cap)
            pts[sub] = self._to_world(face, s)
            # the cap's normal is the azimuthal direction at that end
            axis = np.array([0.0, 1.0, 0.0]) if self._y_axis else np.array([1.0, 0.0, 0.0])
            radial = pts[sub] - axis * (pts[sub] @ axis)[:, None]
            tangential = np.cross(axis, radial)
            norms = np.linalg.norm(tangential, axis=1, keepdims=True)
            nrm[sub] = sign * tangential / np.maximum(norms, 1e-300)
        lens = np.linalg.norm(nrm, axis=1, keepdims=True)
        return pts, nrm / np.maximum(lens, 1e-300)


def _node_boundary_measure(node):
    """Total analytic boundary measure (perimeter in 2-D, surface area in 3-D) of the raw pieces."""
    return float(sum(m for _piece, m in _node_boundary_pieces(node)))


def _node_boundary_pieces(node):
    """``[(source, measure)]`` whose ``sample_boundary(n, rng)`` draws in **world** coordinates.

    These are *candidate* surfaces — a leaf contributes its whole boundary even where a later
    boolean cut it away. :meth:`shape.sample_boundary` trims them with an exact membership probe,
    so this only has to enumerate and weight, never to resolve the booleans itself.
    """
    kind = node[0]
    if kind == "leaf":
        prim = node[1]
        if not hasattr(prim, "sample_boundary"):
            raise NotImplementedError(f"{type(prim).__name__} has no analytic boundary sampler.")
        return [(prim, prim.boundary_measure())]
    if kind in ("cut", "fuse", "inter"):
        return _node_boundary_pieces(node[1]._node) + _node_boundary_pieces(node[2]._node)
    if kind == "regions":
        out = []
        for _name, sub in node[1]:
            out += _node_boundary_pieces(sub._node)
        return out
    if kind == "translate":
        return [(_Moved(p, translate=node[2]), m) for p, m in _node_boundary_pieces(node[1]._node)]
    if kind == "rotate":
        rot = (node[2], node[3], node[4])
        return [(_Moved(p, rotate=rot), m) for p, m in _node_boundary_pieces(node[1]._node)]
    if kind == "extrude":
        surf = _ExtrudedSurface(node[1], node[2])
        return [(surf, surf.boundary_measure())]
    if kind == "revolve":
        surf = _RevolvedSurface(node[1], node[2], node[3], node[4])
        return [(surf, surf.boundary_measure())]
    raise NotImplementedError(
        f"no analytic boundary sampler for a {kind!r} node; sample it through the boundary "
        f"tessellation instead (shape.tessellate)."
    )


# Unique, identity-stable key per primitive leaf, for provenance (``edges_from``).
_LEAF_KEYS = itertools.count()

Size = Union[float, Callable[..., float], None]


@dataclass(frozen=True)
class Selector:
    """A set-valued reference to boundary entities: by auto-name and/or by provenance key.

    Returned by :meth:`shape.edge` / :meth:`shape.edges_from`; combined with ``|``.
    Resolved against a built mesh's classified boundary (name + originating leaf key).

    Attributes:
        names: sub-boundary auto-names selected (e.g. ``"top"``).
        keys: leaf keys selected (provenance).
    """

    names: FrozenSet[str] = frozenset()
    keys: FrozenSet[int] = frozenset()

    def __or__(self, other: "Selector") -> "Selector":
        return Selector(self.names | other.names, self.keys | other.keys)

    def matches(self, key: int, local_name: str) -> bool:
        """Whether a leaf is selected, by its local sub-boundary name or its leaf key.

        Args:
            key: the leaf's key.
            local_name: the sub-boundary's name on that leaf (e.g. ``"top"``).

        Returns:
            bool: ``True`` if the selector names it.
        """
        return local_name in self.names or key in self.keys


def _leaf(prim, exprs=()):
    """A leaf node; its parametric coordinates, if any, ride as a fourth entry ``((index, expr), ...)``."""
    return ("leaf", prim, next(_LEAF_KEYS)) + ((tuple(exprs),) if exprs else ())


def _no_params(what, *values):
    """Refuse a parameter where a shape cannot move with one yet, by name rather than as float() failing."""
    for v in values:
        for q in v if isinstance(v, (list, tuple)) else (v,):
            for c in q if isinstance(q, (list, tuple)) else (q,):
                if _par.is_expr(c):
                    raise NotImplementedError(
                        f"jno.shape.{what}: a `jno.np.parameter` in its coordinates is not supported. A "
                        "design moves the domain by stretching it along x, y and z between face planes, "
                        "which follows a box, a rect, an extrusion height, a translation and a line's "
                        f"vertices exactly, but not a {what}. Use one of those, or "
                        "rebuild the shape at each design."
                    )


@dataclass(frozen=True)
class shape:
    """An immutable geometry build-plan. Operators return new shapes.

    **Derive with :func:`dataclasses.replace`, never by calling ``shape(...)`` positionally.** Every
    method here returns a copy with one or two fields changed, and a positional constructor has to
    re-list every *other* field to carry it — so a field added later is silently dropped by whichever
    derivation forgets it, and the plan quietly meshes as something the caller did not ask for. That
    is not hypothetical: ``.quad().attach(k=1.0)`` used to erase the quadrilateral choice outright.

    Build one with the constructors (``jno.shape.rect``, ``disk``, ``box``, ``polygon``, ``cylinder``,
    ``sphere``, ``regions``), combine with ``+``, ``-``, ``&`` and the transforms, and call ``.domain()``.

    Attributes:
        dim: the shape's dimension (1, 2 or 3).
    """

    _node: tuple
    dim: int
    _size: Size = field(default=None, compare=False)
    _region_name: Optional[str] = field(default=None, compare=False)
    _mesh_order: int = field(default=1, compare=False)
    # Attached material properties, ``{name: value}``. ``compare=False`` keeps the dataclass hashable
    # (a dict is not) and keeps two geometrically identical shapes equal regardless of their materials.
    _attach: Optional[dict] = field(default=None, compare=False)
    # Volume cell to mesh with: None/"simplex" (triangles, tets) or "quad" (2-D quadrilaterals,
    # via gmsh recombination). Not part of equality for the same reason `_size` is not -- it
    # describes how to mesh the geometry, not what the geometry is.
    _cell: Optional[str] = field(default=None, compare=False)
    # Regular-lattice request from :meth:`structured`. ``None`` means "mesh it with gmsh"; a tuple of
    # per-axis CELL counts, or ``()`` for "derive them from ``size=``". Like ``_cell`` and ``_size``
    # this describes how to mesh the geometry, not what the geometry is, so it is not part of equality.
    _structured: Optional[tuple] = field(default=None, compare=False)
    # Largest growth ratio between neighbouring lattice cells across slabs of different size, from
    # :meth:`structured` (``None``: every slab uniform, the spacing jumps at the plane between slabs).
    _grading: Optional[float] = field(default=None, compare=False)

    # ----- primitive constructors ------------------------------------------------
    @classmethod
    def rect(cls, x0: float, y0: float, x1: float, y1: float, size: Size = None) -> "shape":
        r"""Axis-aligned rectangle. Any corner coordinate may be an expression in
        ``jno.np.parameter``\ s: the shape is built at their initial values and the expression kept
        for the solvers to move it (see :mod:`jno.geometry.parametric`).

        Args:
            x0: left edge.
            y0: bottom edge.
            x1: right edge.
            y1: top edge.
            size: target mesh size: a number, a function ``f(x, y[, z]) -> h`` for a graded mesh, or
                ``None`` for gmsh's default. Can also be set later with :meth:`sized`.

        Returns:
            shape: the new shape; call ``.domain()`` to mesh it.

        Boundaries are named ``left``, ``right``, ``bottom``, ``top``.
        """
        refs, ex = _par.split((x0, y0, x1, y1), "rect coordinate")
        return cls(_leaf(Rect(*refs), ex), 2, size)

    @classmethod
    def disk(cls, cx: float, cy: float, r: float, size: Size = None) -> "shape":
        """A disk of radius ``r`` centred at ``(cx, cy)``; its boundary is named ``arc``.

        Args:
            cx: centre x.
            cy: centre y.
            r: radius.
            size: target mesh size: a number, a function ``f(x, y[, z]) -> h`` for a graded mesh, or
                ``None`` for gmsh's default. Can also be set later with :meth:`sized`.

        Returns:
            shape: the new shape; call ``.domain()`` to mesh it.
        """
        _no_params("disk", cx, cy, r)
        return cls(("leaf", Disk(cx, cy, r), next(_LEAF_KEYS)), 2, size)

    @classmethod
    def box(cls, x0: float, y0: float, z0: float, x1: float, y1: float, z1: float, size: Size = None) -> "shape":
        r"""Axis-aligned box. Any face coordinate may be an expression in ``jno.np.parameter``\ s::

            w = jno.np.parameter((1,), name="w")
            w.initialize(jax.nn.initializers.constant(12e-3))
            trace = jno.shape.box(0, 0, 0, w, 20e-3, 3e-4, size=1e-3)   # its upper x face is a design variable

        The shape is built -- meshed, sampled, discretised -- at the parameters' initial values, and
        the expression is kept: the domain stretches its mesh and a PEEC network its grid lines to
        where the parameters put the faces, under a trace (see :mod:`jno.geometry.parametric`).

        Args:
            x0: lower x face.
            y0: lower y face.
            z0: lower z face.
            x1: upper x face.
            y1: upper y face.
            z1: upper z face.
            size: target mesh size: a number, a function ``f(x, y[, z]) -> h`` for a graded mesh, or
                ``None`` for gmsh's default. Can also be set later with :meth:`sized`.

        Returns:
            shape: the new shape; call ``.domain()`` to mesh it.
        """
        refs, ex = _par.split((x0, y0, z0, x1, y1, z1), "box coordinate")
        return cls(_leaf(Box(*refs), ex), 3, size)

    @classmethod
    def polygon(cls, points, size: Size = None) -> "shape":
        """Arbitrary 2-D polygon from ordered ``(x, y)`` vertices; edges auto-named ``e0, e1, ...``.

        Args:
            points: the vertices in order, ``[(x, y), ...]`` (the polygon closes itself).
            size: target mesh size: a number, a function ``f(x, y[, z]) -> h`` for a graded mesh, or
                ``None`` for gmsh's default. Can also be set later with :meth:`sized`.

        Returns:
            shape: the new shape; call ``.domain()`` to mesh it.
        """
        _no_params("polygon", points)
        pts = tuple((float(px), float(py)) for px, py in points)
        return cls(("leaf", Polygon(pts), next(_LEAF_KEYS)), 2, size)

    @classmethod
    def cylinder(
        cls, x: float, y: float, z: float, dx: float, dy: float, dz: float, r: float, size: Size = None
    ) -> "shape":
        """Right cylinder: base centre ``(x,y,z)``, axis vector ``(dx,dy,dz)``, radius ``r``.

        Args:
            x: base centre x.
            y: base centre y.
            z: base centre z.
            dx: axis vector x (its length is the height).
            dy: axis vector y.
            dz: axis vector z.
            r: radius.
            size: target mesh size: a number, a function ``f(x, y[, z]) -> h`` for a graded mesh, or
                ``None`` for gmsh's default. Can also be set later with :meth:`sized`.

        Returns:
            shape: the new shape; call ``.domain()`` to mesh it.
        """
        _no_params("cylinder", x, y, z, dx, dy, dz, r)
        return cls(("leaf", Cylinder(x, y, z, dx, dy, dz, r), next(_LEAF_KEYS)), 3, size)

    @classmethod
    def line(cls, points, d: float = None, *, r: float = None, size: Size = None) -> "shape":
        """Tube of diameter ``d`` (or radius ``r``) swept along a polyline of 3-D ``points``.

        A 1-D conductor -- a bond wire, a filament, a vortex line -- that is nevertheless a solid, so
        it meshes like anything else while an integral method can read its centreline and never mesh
        it at all::

            jno.shape.line([(0, 0, 0), (0, 5, 2), (0, 10, 0)], d=0.375, size=0.2)

        It exists as a primitive rather than as ``disk.sweep(path)`` because a swept solid has no
        closed-form membership, so it cannot be a named region carrying its own ``size=`` -- per-region
        mesh sizing needs a containment test. A tube's membership is "distance to the polyline <= r",
        which is exact.

        Built as overlapping capsules (a cylinder per segment, a sphere at each interior joint), so a
        bend is smooth rather than notched on its outer side.

        Any vertex coordinate and the radius may be expressions in ``jno.np.parameter``\\ s (a bond
        wire's routing and gauge as design variables): built at their initial values, moved by the
        solver that reads the line (see :mod:`jno.geometry.parametric`).
        """
        if (d is None) == (r is None):
            raise ValueError("shape.line: pass exactly one of d= (diameter) or r= (radius).")
        rad_in = r if r is not None else (0.5 * d if _par.is_expr(d) else 0.5 * float(d))
        rad = _par.reference(rad_in, "line radius")
        if rad <= 0:
            raise ValueError(f"shape.line: radius must be positive, got {rad}.")

        def _p3(q):
            v = list(q)
            if not 2 <= len(v) <= 3:
                raise ValueError(f"shape.line: each point needs 2 or 3 coordinates, got {len(v)}.")
            return tuple(v + [0.0] * (3 - len(v)))

        raw = [_p3(q) for q in points]
        if len(raw) < 2:
            raise ValueError(f"shape.line: needs at least two points, got {len(raw)}.")
        flat, ex = _par.split([c for q in raw for c in q], "line vertex coordinate")
        pts = tuple(tuple(flat[3 * k : 3 * k + 3]) for k in range(len(raw)))
        # the radius is entry 3 * n_points of the flat list, after every vertex coordinate
        ex = ex + (((3 * len(raw), rad_in),) if _par.is_expr(rad_in) else ())
        return cls(_leaf(Line(pts, rad), ex), 3, size)

    @classmethod
    def sphere(cls, cx: float, cy: float, cz: float, r: float, size: Size = None) -> "shape":
        """Sphere centred ``(cx,cy,cz)`` radius ``r``.

        Args:
            cx: centre x.
            cy: centre y.
            cz: centre z.
            r: radius.
            size: target mesh size: a number, a function ``f(x, y[, z]) -> h`` for a graded mesh, or
                ``None`` for gmsh's default. Can also be set later with :meth:`sized`.

        Returns:
            shape: the new shape; call ``.domain()`` to mesh it.
        """
        _no_params("sphere", cx, cy, cz, r)
        return cls(("leaf", Sphere(cx, cy, cz, r), next(_LEAF_KEYS)), 3, size)

    @classmethod
    def regions(cls, mapping=None, /, **named: "shape") -> "shape":
        """A multi-material domain: named sub-regions meshed **conforming** to their interfaces.

        Each keyword names a sub-region shape (all same ``dim``); the pieces are fragmented
        (``occ.fragment``) so element edges align exactly with every material interface, then each
        volume cell is assigned to the **first** region (keyword order = priority) whose shape
        contains its centroid — exact, because the mesh conforms. The realized domain exposes each
        region as its own variable set (``d.variable("core")``) alongside ``interior``/``boundary``,
        and the outer boundary keeps its auto-names; internal interface facets are not boundary.

        Regions may overlap: ``shape.regions(inclusion=disk, matrix=plate)`` labels the disk
        ``inclusion`` (higher priority) and the remainder ``matrix``. Equivalent to combining named
        shapes with ``+`` — ``disk.name("inclusion") + plate.name("matrix")``. Must be the top-level
        shape (call ``.domain()`` on it); it is not composable with boolean operators/transforms.

        ``conforming=False`` skips the fragment: every piece is meshed **independently**, so two
        touching regions end up with two coincident but *non-matching* surfaces and duplicated nodes
        instead of one shared interface. Each side is tagged ``"a|b.a"`` / ``"a|b.b"``, and tying them
        with ``u("a|b.a") - u("a|b.b")`` in ``jno.fem`` glues them by a mortar coupling — which is how
        you join two bodies meshed at *different* resolutions. ``conforming`` is therefore a reserved
        region name.

        A positional ``{name: shape}`` **dict** is accepted for names that are not valid Python
        identifiers -- ``shape.regions({"Quartz.1": q1, "Quartz.2": q2})``. Dict order is priority
        order, exactly as for keywords, and the two forms may be combined (dict entries first).

        Args:
            mapping: optional ``{name: shape}`` dict, for names that are not Python identifiers.
            **named: region name to shape, in priority order; ``conforming=False`` meshes the regions
                independently (see above).

        Returns:
            shape: the multi-region shape.
        """
        conforming = named.pop("conforming", True)
        if not isinstance(conforming, bool):
            raise TypeError(f"shape.regions: `conforming` must be a bool, got {type(conforming).__name__}")
        items: Tuple[Tuple[str, "shape"], ...] = ()
        if mapping is not None:
            if not isinstance(mapping, dict):
                raise TypeError(
                    f"shape.regions: the positional argument must be a {{name: shape}} dict, got "
                    f"{type(mapping).__name__}. Pass shapes as keywords, or as one dict."
                )
            items += tuple((str(k), v) for k, v in mapping.items())
        return cls._from_region_items(items + tuple(named.items()), conforming=conforming)

    @classmethod
    def _from_region_items(cls, items, conforming: bool = True) -> "shape":
        if len(items) < 2:
            raise ValueError("a multi-material domain needs at least two named regions")
        names = [n for n, _ in items]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate region name in {names}")
        dims = {sub.dim for _n, sub in items}
        if len(dims) != 1:
            raise ValueError(f"all regions must share one dimension, got {sorted(dims)}")
        # curving is a property of the whole mesh, so a multi-material domain is curved if ANY of its
        # regions asked for it -- otherwise `.curved()` on one part would be silently dropped
        order = max(int(getattr(sub, "_mesh_order", 1)) for _n, sub in items)
        return cls(("regions", tuple(items), bool(conforming)), items[0][1].dim, None, None, order)

    def name(self, name: str) -> "shape":
        """Label this shape as a named material region, for combining with ``+`` (see :meth:`regions`).

        ``core.name("core") + clad.name("clad")`` builds a multi-material domain whose regions are
        ``core`` and ``clad``. Apply ``name`` last (a later transform drops the label)."""
        return replace(self, _region_name=str(name))

    def attach(self, **props) -> "shape":
        """Attach material properties to this region: ``.attach(k=220.0, eps=0.794)``.

        The realized domain exposes each attached name as a **per-region coefficient** ready to drop
        into a weak form -- ``d.k`` is exactly ``d._by_region({"Kristall": 220.0, ...})`` assembled from
        every region that attached a ``k``::

            kri = shape.polygon(v).name("Kristall").attach(k=220.0, eps=0.794)
            gas = shape.polygon(w).name("Gas").attach(k=0.186, eps=1.0)
            d   = (kri + gas).domain()
            heat = d.k * (T.x*s.x + T.y*s.y) - d.q * s

        A value may be anything :meth:`domain.attach` accepts -- a scalar, a symbolic expression,
        or a traced/trainable array -- so an attached property can be fitted or differentiated
        through. A plain **function** is also accepted and is called with the domain's spatial
        coordinates when the property is read (``.attach(k=lambda r, z: 2.0 + 0.5*z)``); it has to be
        deferred that way because a spatially varying coefficient is built from ``d.variable(...)``,
        which does not exist yet while the geometry plan is being written.

        A function is *resolved by whoever reads the property*, which is why the same spelling serves
        two very different consumers: a weak form binds it symbolically, while ``jno.peec`` evaluates
        it numerically at each element it discretises the region into
        (``.attach(sigma=lambda x, y: SIG*rho(x, y))`` is a density field). Either way the arity is
        positional -- the first coordinates, not the ones the parameters are named after.

        Properties are declared, not typed: whether ``eps`` is a volume or a surface quantity is
        decided by the term that consumes it, not here.

        ``d.<name>`` raises if **any** region failed to attach that name, listing the ones that did
        not: a forgotten material surfaces at first use rather than as a region that silently
        conducts nothing. Repeated calls merge (last wins), so properties can be built up in stages.
        Apply after :meth:`name` -- like ``name``, a later transform drops the attachment.

        Args:
            **props: property name to value (number, expression, trainable array, or a function of the
                coordinates).

        Returns:
            shape: a copy carrying the properties.
        """
        merged = dict(self._attach or {})
        merged.update(props)
        return replace(self, _attach=merged)

    # docstring-from: jno.geometry.shape.shape.sized
    def size(self, size: Size) -> "shape":
        """Return a copy of this shape with its target mesh size set.

        ``.size(h)`` is the same method, and reads better in a chain.

        Args:
            size: target mesh size: a number, a function ``f(x, y[, z]) -> h`` for a graded mesh, or
                ``None`` for gmsh's default. Can also be set later with :meth:`sized`.

        Returns:
            shape: the resized copy.
        """
        return self.sized(size)

    def _region_items(self):
        """This shape as ``((name, shape), ...)`` region items — its own group, or a single named leaf."""
        if self._node[0] == "regions":
            return self._node[1]
        if self._region_name is None:
            raise ValueError("combine regions with '+' only after naming each with .name('...')")
        return ((self._region_name, self),)

    def __add__(self, other: "shape") -> "shape":
        """Combine named regions into a conforming multi-material domain (sugar for :meth:`regions`).

        ``a.name("x") + b.name("y")`` keeps ``a`` and ``b`` as distinct materials with a conforming
        interface — unlike ``a | b`` (fuse), which merges them into one. Left-to-right order is region
        priority; composes n-ary (``a + b + c``)."""
        if not isinstance(other, shape):
            return NotImplemented
        return shape._from_region_items(self._region_items() + other._region_items())

    # ----- boolean operators -----------------------------------------------------
    def __sub__(self, other: "shape") -> "shape":
        return replace(
            self, _node=("cut", self, other), _region_name=None, _mesh_order=max(self._mesh_order, other._mesh_order)
        )

    def __or__(self, other: "shape") -> "shape":
        return replace(
            self, _node=("fuse", self, other), _region_name=None, _mesh_order=max(self._mesh_order, other._mesh_order)
        )

    def __and__(self, other: "shape") -> "shape":
        return replace(
            self, _node=("inter", self, other), _region_name=None, _mesh_order=max(self._mesh_order, other._mesh_order)
        )

    # ----- transforms ------------------------------------------------------------
    def extrude(self, height: float) -> "shape":
        """Sweep a 2-D shape straight up by ``height`` into a 3-D solid.

        An extrusion thinner than the mesh size in force (a foil, a film, a circuit-board copper layer) is
        meshed as one structured layer of prisms split into tetrahedra: the in-plane size is kept and the
        thickness is exact, instead of the slivers free meshing makes. This is logged per extrusion."""
        if self.dim != 2:
            raise ValueError("extrude requires a 2-D shape")
        h, ex = _par.split((height,), "extrusion height")
        node = ("extrude", self, h[0]) + ((ex[0][1],) if ex else ())
        return replace(self, _node=node, dim=3, _region_name=None)

    def revolve(self, axis_point, axis_dir, angle: float = 2.0 * math.pi) -> "shape":
        """Sweep a 2-D shape around an axis by ``angle`` radians into a 3-D solid.

        ``angle == 2*pi`` gives a full solid of revolution; a partial angle gives a wedge
        or half-donut (revolve a disk offset from the axis by ``pi``). The profile lies in
        the z=0 plane on the positive-radius side; the axis must be the x- or y-axis through
        the origin (the common axisymmetric case) -- other axes raise at build time. Swept
        faces inherit the profile edge's auto-name (``arc``, ``e0``, ...); a partial sweep
        adds ``back``/``front`` end caps.

        Args:
            axis_point: a point on the axis, ``(x, y, z)`` (the origin).
            axis_dir: the axis direction, ``(1, 0, 0)`` or ``(0, 1, 0)``.
            angle: sweep angle in radians.

        Returns:
            shape: the 3-D solid.
        """
        if self.dim != 2:
            raise ValueError("revolve requires a 2-D shape")
        _no_params("revolve", axis_point, axis_dir, angle)
        ap = tuple(float(c) for c in axis_point)
        ad = tuple(float(c) for c in axis_dir)
        # Validate the axis up front: an unsupported axis (e.g. z, perpendicular to the profile)
        # is a degenerate zero-volume sweep that hangs OCC rather than erroring cleanly.
        at_origin = all(abs(c) < 1e-9 for c in ap)
        x_on, y_on, z_on = (abs(ad[0]) > 1e-9, abs(ad[1]) > 1e-9, abs(ad[2]) > 1e-9)
        if not (at_origin and not z_on and (x_on != y_on)):
            raise NotImplementedError(
                "revolve currently supports the x- or y-axis through the origin (axisymmetric); "
                f"got axis_point={ap}, axis_dir={ad}."
            )
        return replace(self, _node=("revolve", self, ap, ad, float(angle)), dim=3, _region_name=None)

    def translate(self, vector) -> "shape":
        """Move the shape by ``vector`` (2- or 3-component). Boundary names are preserved."""
        vec = list(vector)
        if len(vec) == 2:
            vec = vec + [0.0]
        v, ex = _par.split(vec, "translation")
        return replace(self, _node=("translate", self, v) + ((ex,) if ex else ()), _region_name=None)

    def rotate(self, axis_point, axis_dir, angle: float) -> "shape":
        """Rotate ``angle`` radians about the axis through ``axis_point`` along ``axis_dir``."""
        _no_params("rotate", axis_point, axis_dir, angle)
        ap = tuple(float(c) for c in axis_point)
        ad = tuple(float(c) for c in axis_dir)
        return replace(self, _node=("rotate", self, ap, ad, float(angle)), _region_name=None)

    def sweep(self, path) -> "shape":
        """Sweep this 2-D profile along an open :class:`~jno.geometry.path.Path` trajectory.

        The path must be smooth (line and arc segments); a sharp line->line corner is rejected
        up front (it self-intersects the swept profile). Naming degrades to ``interior`` +
        ``boundary`` for a general sweep -- carve regions afterwards with ``d.tag(predicate)``.
        """
        if self.dim != 2:
            raise ValueError("sweep requires a 2-D profile")
        path._check_sweepable()
        h = path._as_extrude()
        if h is not None:
            return self.extrude(h)  # a straight vertical sweep IS an extrude -- reuse its rich naming
        return replace(self, _node=("sweep", self, path), dim=3, _region_name=None)

    def array(self, n: int, step=None, about=None, angle: float = 2.0 * math.pi) -> "shape":
        """``n`` fused copies of this shape: a **linear** array (``step=`` vector between copies)
        or a **polar** array (``about=(axis_point, axis_dir)`` spread over ``angle``).

        Pure composition over translate/rotate/fuse -- e.g. a bolt-circle of holes is
        ``plate - shape.disk(R, 0, r).array(8, about=((0,0,0),(0,0,1)))``.
        """
        if n < 1:
            raise ValueError("array needs n >= 1")
        if (step is None) == (about is None):
            raise ValueError("array needs exactly one of step= (linear) or about= (polar)")
        out = self
        for k in range(1, n):
            if step is not None:
                out = out | self.translate(tuple(k * float(c) for c in step))
            else:
                out = out | self.rotate(about[0], about[1], k * angle / n)
        return out

    def fillet(self, radius: float, where=None) -> "shape":
        """Round the solid's edges by ``radius``.

        ``where=f(x, y, z)`` selects which edges to round by their midpoint (default: all
        edges). The rounded blend faces are unnamed (they fall into ``boundary``); the flat
        faces keep their names.
        """
        _no_params("fillet", radius)
        return replace(self, _node=("fillet", self, float(radius), where), _region_name=None)

    def sized(self, size: Size) -> "shape":
        """Return a copy of this shape with its target mesh size set.

        ``.size(h)`` is the same method, and reads better in a chain.

        Args:
            size: target mesh size: a number, a function ``f(x, y[, z]) -> h`` for a graded mesh, or
                ``None`` for gmsh's default. Can also be set later with :meth:`sized`.

        Returns:
            shape: the resized copy.
        """
        return replace(self, _size=size)

    def curved(self, order: int = 2) -> "shape":
        """Return a copy meshed with **curved (isoparametric)** geometry of the given order.

        By default jNO meshes straight-sided and *synthesises* any higher-order nodes at the
        straight-edge midpoints, so the domain stays a polygon however high the element order goes.
        That polygonal approximation carries an **O(h²)** domain error at every basis order — it is
        what caps P2/P3 at second order on a round boundary — and leaves facet normals O(h) wrong.
        ``curved()`` asks the CAD kernel to place those nodes on the true surface instead::

            d = jno.shape.disk(0, 0, 1, size=0.1).curved().domain()

        Worth pairing with a matching element order (``jno.fem(..., order=2)``); a curved mesh under a
        P1 basis buys only the geometry, not the convergence rate. Meshing is a property of the shape,
        which is why this lives here beside :meth:`sized` rather than on the solve.

        On quadrilaterals (``shape.quad().curved()``) the mesh stays bilinear, and the boundary is curved at the
        DEGREE OF THE FIELD put on it, any degree: the nodes of each boundary cell are moved onto the boundary
        (by the shape's signed distance, the cell's interior by transfinite blending), so the Q_k spectral
        elements keep their rate on a round domain (``fem_curved.curve_boundary_nodes``)."""
        if int(order) not in (1, 2):
            raise ValueError(f"shape.curved: only order 1 (straight) or 2 is supported, got {order!r}.")
        return replace(self, _mesh_order=int(order))

    def quad(self) -> "shape":
        """Return a copy meshed with **quadrilaterals** — or, on a structured 3-D plan, hexahedra::

            d = jno.shape.disk(0, 0, 1, size=0.1).quad().domain()                  # quads
            d = jno.shape.box(0, 0, 0, 1, 1, 1, size=0.1).structured().quad().domain()   # hexes

        In 2-D gmsh meshes triangles and then recombines them, which works on arbitrary geometry — a
        disk recombines to pure quads just as a rectangle does. Where it cannot pair every triangle (a
        surface with an odd number of them), the plan is meshed again at twice the size and every cell
        is split into quads (gmsh's subdivision), so the mesh is all quadrilaterals at about the size
        asked for and covers the whole shape. Quadrilaterals cost fewer cells for
        the same nodes and are the element the topology-optimisation literature is written on; on
        bending-dominated elasticity they are markedly less stiff than linear triangles.

        **In 3-D it needs** :meth:`structured`. gmsh cannot hex-mesh general geometry: measured here,
        ``Recombine3DAll`` on a plain box returns 944 tetrahedra and no hexahedra at all. Hexes come
        from a regular lattice (or, later, from sweeping/transfinite meshing on a swept build plan),
        so an unstructured 3-D shape is refused and the message says to add ``.structured()``.

        Meshing is a property of the shape, which is why this lives beside :meth:`curved` and
        :meth:`sized` rather than on the solve.
        """
        # Checked at BUILD time, not here: `.structured()` and `.quad()` must compose in either order,
        # and only the finished plan knows whether a 3-D quad request has a lattice under it.
        return replace(self, _cell="quad")

    def tri(self) -> "shape":
        """Return a copy meshed with **simplices** — triangles in 2-D, tetrahedra in 3-D.

        Simplices are the default, so this is the explicit *opposite* of :meth:`quad`: it turns
        recombination back off for a shape that inherited it from an enclosing plan::

            plate.quad() - hole.tri()      # (once mixed-cell meshes land, see below)
            (plate.quad()).tri()           # today: cancels the .quad()

        A cell choice rides on the shape it describes, so each shape in a plan already carries its
        own. What is not built yet is *honouring* two different choices in one mesh: gmsh can do it
        (``setRecombine`` is per-surface, and a quad region and a triangle region meeting at a shared
        edge conform node-for-node, since both have 2-node edges there), but jNO's assembler is built
        around one element table and one cell array. Until that lands, a plan that asks for two
        different cells is refused rather than silently meshed with one of them.
        """
        return replace(self, _cell="simplex")

    def structured(self, n=None, *, grading=None) -> "shape":
        """Return a copy meshed as a **regular lattice** instead of by gmsh::

            jno.shape.rect(0, 0, 1, 1, size=0.1).structured().domain()
            jno.shape.box(0, 0, 0, 1, 1, 1, size=0.1).structured().quad().domain()   # hexes
            jno.shape.box(...).structured(n=(32, 16, 16)).domain()

        Three things follow from a lattice that a gmsh mesh cannot give:

        * **Hexahedra.** gmsh cannot hex-mesh general geometry, which is why :meth:`quad` refuses a
          3-D shape — but a structured box is exactly the plan that *can* be hex-meshed, so
          ``.structured().quad()`` is how a hex mesh is spelled.
        * **A grid descriptor** on ``domain.grid``, which is what lets ``jno.fdm`` take its
          assembly-free 5-/7-point stencils instead of the cotangent operator, and what a nodal field
          reshapes against for operator-learning work.
        * **Exactly matched opposite faces**, so whole-domain periodic ties collapse onto one DOF
          rather than holding to a tolerance.

        ``n`` counts **cells**, so a lattice has ``n + 1`` nodes per axis and ``domain.grid["shape"]``
        is ``n + 1`` — consistent with the ``nx``/``ny``/``nz`` of every other grid in jNO. Pass a
        scalar for every axis, a tuple per axis, or nothing at all to derive it from the shape's own
        ``size=`` (``n = max(2, round(extent / h))``), which keeps one resolution concept.

        **Several boxes.** A plan built only from axis-aligned rects/boxes (named regions joined by
        ``+``, and ``|``/``-``/``&``) becomes a *rectilinear* lattice: every box face is a grid plane and
        each slab between two planes is split evenly at the finest ``size=`` of the regions it crosses,
        so interfaces are exact and opposite faces still match node for node. ``n`` is refused there
        (counts cannot say which slab gets how many cells), and ``domain.grid`` is ``None`` because the
        spacing is not uniform. See :mod:`jno.domain.lattice`.

        ``grading=r`` (``r > 1``) blends the spacing across slabs: away from every finer slab the cells
        grow by at most about ``r`` per cell until they reach their own slab's size (the spacing is
        ``min_j(h_j + (r - 1) * distance to slab j)``, the geometric growth the gmsh path builds into its
        size bands at about 1.1). The box faces stay grid planes. ``None`` (the default) keeps every slab
        uniform, so the spacing jumps at the plane between two slabs. A single box has one slab per axis
        and nothing to grade.

        Refuses by name -- a non-box primitive, a rotation, a graded ``size=`` callable,
        ``regions(conforming=False)`` -- rather than falling back to gmsh: a caller who then reads
        ``domain.grid`` or expects hexes would fail somewhere else instead, having silently solved on a
        different mesh.

        Meshing is a property of the shape, which is why this lives beside :meth:`quad` and
        :meth:`curved` rather than on the domain -- by the time a domain exists it holds a mesh and
        everything derived from it, and a mesh loaded from a file has no geometry to rebuild from.
        """
        if n is None:
            counts: tuple = ()
        else:
            axes = (n,) * int(self.dim) if isinstance(n, (int, np.integer)) else tuple(n)
            if len(axes) != int(self.dim):
                raise ValueError(
                    f"shape.structured(n={n!r}): expected {self.dim} cell counts for a {self.dim}-D "
                    f"shape (or one scalar for all axes), got {len(axes)}."
                )
            counts = tuple(int(a) for a in axes)
            if any(a < 1 for a in counts):
                raise ValueError(f"shape.structured(n={n!r}): every axis needs at least one cell.")
        if grading is not None:
            try:
                grading = float(grading)
            except (TypeError, ValueError):
                raise ValueError(f"shape.structured(grading={grading!r}): expected a growth ratio, a number > 1.") from None
            if not (np.isfinite(grading) and grading > 1.0):
                raise ValueError(
                    f"shape.structured(grading={grading!r}): the growth ratio between neighbouring cells must be "
                    "> 1 (e.g. 1.2-1.5); omit it for uniform slabs."
                )
        return replace(self, _structured=counts, _grading=grading)

    def cell_choices(self) -> FrozenSet[str]:
        """Every explicit cell choice (:meth:`quad` / :meth:`tri`) anywhere in this build plan.

        More than one means a **mixed-cell** mesh was asked for. gmsh can produce one — recombination
        is per-surface, and in 2-D a quad region and a triangle region sharing an edge conform
        node-for-node because both have 2-node edges there — but jNO's assembler is built around a
        single element table and a single cell array, so the mesh could be built and not assembled.
        :func:`emit.build` refuses on that rather than quietly meshing everything one way.
        """
        seen: set = set()

        def walk(shape):
            if getattr(shape, "_cell", None) is not None:
                seen.add(shape._cell)
            node = shape._node
            kind = node[0]
            if kind in ("cut", "fuse", "inter"):
                walk(node[1])
                walk(node[2])
            elif kind == "regions":
                for _name, sub in node[1]:
                    walk(sub)
            elif kind in ("extrude", "revolve", "sweep", "fillet", "translate", "rotate"):
                walk(node[1])

        walk(self)
        return frozenset(seen)

    # ----- introspection (pure; used by emit + selection) ------------------------
    def leaves(self, _inherit: Size = None) -> Tuple[Tuple[object, Size, int], ...]:
        """Flat ``(primitive, size, key)`` list of every primitive in the plan.
        A ``size`` set on a compound shape (``(a - b).sized(h)``, ``core.name("core").sized(h)``)
        is inherited by every primitive leaf underneath it that has no size of its own — so
        per-region ``.sized()`` on a CSG region actually reaches the mesher's per-primitive
        Distance/Threshold fields instead of being silently dropped. A leaf's own size wins."""
        size = self._size if self._size is not None else _inherit
        node = self._node
        kind = node[0]
        if kind == "leaf":
            prim, key = node[1], node[2]
            return ((prim, size, key),)
        if kind in ("cut", "fuse", "inter"):
            return node[1].leaves(size) + node[2].leaves(size)
        if kind in ("extrude", "revolve", "translate", "rotate", "fillet", "sweep"):
            return node[1].leaves(size)
        if kind == "regions":
            out: Tuple[Tuple[object, Size, int], ...] = ()
            for _name, sub in node[1]:
                out += sub.leaves(size)
            return out
        raise ValueError(f"unknown node kind {kind!r}")

    def keys(self) -> FrozenSet[int]:
        """The keys of every leaf primitive in this shape.

        Returns:
            frozenset[int]: the leaf keys.
        """
        return frozenset(k for _, _, k in self.leaves())

    def contains(self, points, tol: float = 1e-9):
        """Boolean mask over ``points`` (shape ``(N, dim)``): which lie inside this shape.

        Analytic CSG membership — primitive leaves combined by ``-``
        (cut), ``|`` (fuse), ``&`` (inter) — so it needs no gmsh and works in 2-D and 3-D alike. This is
        the shapely-free point-in-region test that resolves a geometric ``domain.region(name, shape)`` to
        a mesh-node subset for a subdomain / domain-decomposition solve. Inclusive within ``tol`` (the
        analogue of shapely's ``buffer(1e-9)``), so nodes exactly on a face count as inside.
        ``translate``/``rotate``/``extrude``/``revolve`` are handled by mapping the query point into
        the child's frame; ``sweep`` and ``fillet`` have no closed form and raise
        :class:`NotImplementedError` (sample those through :meth:`sample_interior`, which falls back
        to the boundary tessellation)."""
        pts = points if _xp(points) is jnp else np.asarray(points, dtype=float)
        try:
            return _node_contains(self._node, pts, float(tol))
        except NotImplementedError:
            if _xp(points) is jnp:
                # The fallback meshes the boundary and tests against facets, which is numpy-only.
                # Letting it run under a trace surfaced as TracerArrayConversionError from inside the
                # tessellation -- an error that names neither the shape nor the way out.
                raise NotImplementedError(
                    f"shape.contains: a {self._node[0]!r} plan has no closed-form membership, so it "
                    f"falls back to the boundary tessellation, which is host-side and cannot be "
                    f"traced. Evaluate it eagerly (pass a numpy array), or build the shape without "
                    f"sweep/fillet if it has to run inside jit."
                ) from None
            # No closed form (sweep/fillet): ask the boundary tessellation instead. `tol` has no
            # meaning there -- membership is the polyhedron's, exact to its own facets.
            return self.tessellate().contains(pts)

    def sdf(self, *coords, dim: int | None = None):
        """Signed distance to this shape: **negative inside, zero on the boundary, positive outside**.

        Two calling forms, because the two places it is useful speak different languages::

            shape.sdf(points)          # (N, dim) numpy or jax array  -> an array
            shape.sdf(x, y)            # jno Variables                -> a trace node

        The array form backs sampling, membership and mesh sizing. The trace form is the one that
        composes into a weak form or a PINN ansatz, where the coordinates are ``Variable`` nodes and
        arithmetic has to be emitted through ``jno.np`` rather than evaluated. The same per-primitive
        formulas serve both -- only the array module differs.

        Two things it is for::

            u   = g + shape.sdf(x, y) * net(x, y)      # a boundary condition that HOLDS, not one
                                                       # that is penalised: the factor is exactly
                                                       # zero on the boundary by construction
            eps = 1 + (eps_r - 1) * 0.5 * (1 - jno.np.tanh(shape.sdf(x, y) / w))
                                                       # a material that varies by region without a
                                                       # conforming multi-material mesh

        ``contains`` is the sign of this: ``contains(p) == (sdf(p) <= 0)``.

        **Not for a strong-form PINN of order two.** The exact distance is creased where the nearest
        boundary changes (a rectangle's diagonals, every polygon's medial axis); the Laplacian of
        ``sdf * net`` carries a line source there that a pointwise residual never samples, and the PINN
        converges to a wrong field. Use a factor smooth inside, e.g. the R-function conjunction
        ``a + b - sqrt(a**2 + b**2)`` of smooth distances (Sukumar & Srivastava, CMAME 389 (2022) 114333);
        the guide's "Signed distance" section shows it.

        **Exactness.** Per-primitive distances are exact, and rigid transforms preserve them. Boolean
        composition (``min``/``max``) is exact ON THE BOUNDARY -- the zero set is right, which is all a
        hard boundary condition or a smoothed indicator needs -- but is only a bound strictly inside a
        composite. Do not lean on the interior value where the true distance matters.

        **Differentiability.** Differentiable in the query coordinates, with a finite gradient
        everywhere -- inside, on the boundary and at a centre, in float32 as in float64. Not in the
        shape's own parameters: radii, corners and vertices are static floats read at trace time, so
        optimising the geometry itself does not go through here.

        ``sweep``/``fillet`` have no closed form and raise; ``revolve`` is not wired yet.

        Args:
            *coords: either one ``(N, dim)`` array of points, or the coordinate ``Variable`` nodes
                (``x, y`` or ``x, y, z``).
            dim: force the dimension of the query (default: the shape's own).

        Returns:
            The signed distances (an array for points, a trace node for Variables).
        """
        if len(coords) == 1 and getattr(coords[0], "ndim", 0) == 2:
            pts = coords[0]
            xp = _xp(pts)
            d = int(dim or pts.shape[1])
            return _node_sdf(self._node, [pts[:, i] for i in range(d)], xp)
        if not coords:
            raise TypeError("shape.sdf needs either an (N, dim) array or one expression per axis.")
        from .. import jnp_ops as _jnp_ops  # jno.np: the traced array module

        return _node_sdf(self._node, list(coords), _jnp_ops)

    def bounds(self):
        """Axis-aligned bounding box as ``(lo, hi)``, two 3-vectors — no gmsh.

        Always a **superset** of the true extent, which is what makes it a valid proposal box for
        the rejection sampler in :meth:`sample_interior`. Raises for a ``sweep``/``fillet`` plan,
        whose extent is only known from its tessellation.
        """
        try:
            lo, hi = _node_bounds(self._node)
        except NotImplementedError:
            lo, hi = self.tessellate().bounds()
        return tuple(float(v) for v in lo), tuple(float(v) for v in hi)

    def is_analytic(self) -> bool:
        """Whether this plan can be sampled with no gmsh at all.

        All three of extent, membership and a boundary sampler have to be closed-form: a shape that
        knows where it is but cannot produce a point on its own surface is no use to a PINN, which
        needs boundary collocation as much as interior. A plan that fails any of them keeps the
        eager meshing path rather than being half-served.
        """
        try:
            _node_bounds(self._node)
            _node_contains(self._node, np.zeros((1, 3)), 0.0)
            _node_boundary_pieces(self._node)
        except NotImplementedError:
            return False
        return True

    def tessellate(self) -> "BoundaryMesh":
        """Mesh this shape's BOUNDARY only -- perimeter in 2-D, surface in 3-D -- and cache it.

        The volume fill never runs, so this is far cheaper than :meth:`build`, and the result answers
        the three questions a ``fillet`` plan cannot answer for itself: where its surface is, which
        way that surface faces, and what lies inside it. :meth:`contains`,
        :meth:`sample_interior` and :meth:`sample_boundary` fall back to it automatically; call it
        directly only to inspect the facets.

        Cached on the shape, so the mesher runs once. See :class:`BoundaryMesh` for the accuracy this
        buys and gives up -- exact at creases, O(h) on curved boundaries.
        """
        cached = self.__dict__.get("_tessellation")
        if cached is None:
            cached = _tessellate(self)
            object.__setattr__(self, "_tessellation", cached)
        return cached

    def sample_interior(self, n: int, rng=None, tol: float = 0.0, max_rounds: int = 10_000):
        """``(n, 3)`` points drawn uniformly from the interior — the mesh-free collocation draw.

        Rejection sampling in the analytic bounding box, so points are *continuous*: they are not
        drawn from any fixed node set and two calls give different points. A 1-D shape has no
        volume to reject into and is parametrised along its arclength instead (see
        :meth:`jno.geometry.primitives.Curve.sample_interior`).

        Falls back to the boundary tessellation for a ``sweep``/``fillet`` plan; that path logs
        what it did rather than pretending it stayed analytic.

        Args:
            n: number of points.
            rng: a NumPy ``Generator``; ``None`` makes a fresh unseeded one.
            tol: shrink the accepted region by this much (points at least ``tol`` inside).
            max_rounds: cap on rejection rounds before giving up.

        Returns:
            The points, ``(n, 3)``.
        """
        rng = np.random.default_rng() if rng is None else rng
        n = int(n)
        if n <= 0:
            return np.zeros((0, 3))
        if self.dim == 1:
            leaves = [prim for prim, _size, _key in self.leaves()]
            if len(leaves) != 1 or not hasattr(leaves[0], "sample_interior"):
                raise NotImplementedError(
                    f"a 1-D shape is sampled along its own arclength, which needs exactly one "
                    f"curve primitive; this plan has {len(leaves)}. Build it with jno.Path(...)."
                )
            return leaves[0].sample_interior(n, rng)
        if not _node_has_membership(self._node):
            return self.tessellate().sample_interior(n, rng, max_rounds=max_rounds)
        lo, hi = (np.asarray(v, dtype=float) for v in self.bounds())
        span = hi - lo
        free = span > 0.0  # a 2-D shape is flat in z: propose only in the axes that have extent
        out = []
        have = 0
        for _ in range(max_rounds):
            batch = max(4 * (n - have), 256)
            cand = np.tile(lo, (batch, 1))
            cand[:, free] += rng.uniform(0.0, 1.0, size=(batch, int(free.sum()))) * span[free]
            keep = cand[_node_contains(self._node, cand, tol)]
            if len(keep):
                out.append(keep)
                have += len(keep)
            if have >= n:
                return np.concatenate(out, axis=0)[:n]
        raise RuntimeError(
            f"sample_interior drew {max_rounds} rounds without reaching {n} points (got {have}). "
            f"The shape occupies a vanishing fraction of its bounding box {self.bounds()}, or it "
            f"is empty."
        )

    def sample_boundary(self, n: int, rng=None, max_rounds: int = 10_000):
        """``(points (n,3), normals (n,3))`` uniform by measure on the boundary, normals outward.

        Points land **exactly** on the analytic boundary — on the true circle, not on a chord — and
        the normal is the closed-form one, so a disk's normal is exactly radial rather than
        piecewise-constant per facet.

        Candidates come from each primitive's own boundary, weighted by measure; a candidate
        survives only if the shape actually changes across it (``contains`` differs a hair either
        side), which is what trims the parts of a leaf's boundary that a boolean cut away and what
        orients the normal outward — no winding convention is assumed.

        Args:
            n: number of points.
            rng: a NumPy ``Generator``; ``None`` makes a fresh unseeded one.
            max_rounds: cap on rejection rounds before giving up.

        Returns:
            tuple: ``(points, normals)``, each ``(n, 3)``.
        """
        rng = np.random.default_rng() if rng is None else rng
        n = int(n)
        if n <= 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        try:
            pieces = _node_boundary_pieces(self._node)
        except NotImplementedError:
            return self.tessellate().sample_boundary(n, rng)
        weights = np.array([m for _prim, m in pieces], dtype=float)
        if not len(pieces) or weights.sum() <= 0.0:
            return self.tessellate().sample_boundary(n, rng)
        lo, hi = (np.asarray(v, dtype=float) for v in self.bounds())
        eps = 1e-9 * max(float(np.max(hi - lo)), 1.0)
        p_out, n_out, have = [], [], 0
        for _ in range(max_rounds):
            batch = max(4 * (n - have), 256)
            idx = rng.choice(len(pieces), size=batch, p=weights / weights.sum())
            pts = np.zeros((batch, 3))
            nrm = np.zeros((batch, 3))
            for i, (prim, _m) in enumerate(pieces):
                sel = idx == i
                if sel.any():
                    pts[sel], nrm[sel] = prim.sample_boundary(int(sel.sum()), rng)
            inside_pos = _node_contains(self._node, pts + eps * nrm, 0.0)
            inside_neg = _node_contains(self._node, pts - eps * nrm, 0.0)
            on_surface = inside_pos ^ inside_neg  # the shape changes across a real boundary point
            flip = np.where(inside_pos & on_surface, -1.0, 1.0)[:, None]
            if on_surface.any():
                p_out.append(pts[on_surface])
                n_out.append((nrm * flip)[on_surface])
                have += int(on_surface.sum())
            if have >= n:
                return np.concatenate(p_out)[:n], np.concatenate(n_out)[:n]
        raise RuntimeError(f"sample_boundary drew {max_rounds} rounds without reaching {n} points (got {have}).")

    # ----- boundary selection ----------------------------------------------------
    def edge(self, name: str) -> Selector:
        """Select boundary entities carrying auto-name ``name`` (``"top"``, ``"left"``, ...)."""
        return Selector(names=frozenset({name}))

    def edges_from(self, sub: "shape") -> Selector:
        """Select boundary entities that originate from the primitive(s) in ``sub``."""
        return Selector(keys=sub.keys())

    # ----- realization -----------------------------------------------------------
    def build(self, *, algorithm=None, threads=None):
        """Mesh this shape -> ``(meshio.Mesh, dim, ds)``. Imports gmsh lazily.

        ``algorithm`` selects gmsh's meshing kernel and ``threads`` its thread count. Which kernel
        it applies to follows from this shape's own dimension, so there is no separate 2-D/3-D
        argument. ``None`` keeps jNO's defaults -- see :mod:`jno.geometry.emit`, which records why
        each was chosen; the 3-D default is HXT on 8 threads, measured 14.5x faster than gmsh's
        serial Delaunay at equal-or-better element quality.
        """
        from .emit import build as _build

        return _build(self, algorithm=algorithm, threads=threads, order=self._mesh_order)

    def __call__(self, geo=None):
        # Callable-constructor compatibility (jno.domain runs constructor()).
        return self.build()

    def domain(self, **kwargs):
        """Build a ``jno.domain`` from this shape as a one-liner.

        Forwards the *domain* keyword arguments (``time=``, ``sample=``, ``name=``, ...) to
        ``jno.domain`` -- but **not** a constructor or ``mesh_size``: the mesh size lives on the
        shape itself (via ``size=`` / :meth:`sized`). So ``shape.rect(0, 0, 1, 1, size=0.1).domain()``
        replaces ``jno.domain(shape.rect(0, 0, 1, 1, size=0.1))``, and batching still composes as
        ``B * shape.rect(...).domain()``.

        Args:
            **kwargs: ``jno.domain`` options: ``time=(t0, t1, n)`` for a transient problem,
                ``tau=(s0, s1, n)`` for a load-step march, ``algorithm=`` (gmsh meshing algorithm id),
                ``compute_mesh_connectivity=``, ``keep_orphan_nodes=``.

        Returns:
            domain: the meshed domain.
        """
        import jno

        return jno.domain(self, **kwargs)


# --------------------------------------------------------------------------------- tessellation


# Directions for the even-odd ray cast. Any single ray decides the rule; these are deliberately
# irrational so that grazing a shared edge or a vertex -- where a crossing is counted twice or not at
# all -- stays a measure-zero accident rather than something an axis-aligned facet arrangement makes
# systematic. Three of them exist for the one query that is NOT random: orienting a facet asks about
# its own centroid stepped along its own normal, and that point lies in the plane of its neighbours
# by construction, which is precisely the degenerate case. A majority vote over three directions
# settles it; ordinary membership queries use one, because random points do not graze edges.
_RAY_DIRS = np.array(
    [
        [0.5773502691896258, 0.3313069318555555, 0.7449823171102989],
        [-0.2672612419124244, 0.8017837257372732, 0.5345224838248488],
        [0.7071067811865476, -0.6396021490668312, 0.3015113445777636],
    ]
)
_RAY_DIRS = _RAY_DIRS / np.linalg.norm(_RAY_DIRS, axis=1, keepdims=True)
# The 2-D cast is along +x, so a second and third "direction" is the same cast on rotated copies.
_RAY_ANGLES = (0.0, 1.0303768265243125, 2.2331904425884)


@dataclass(frozen=True)
class BoundaryMesh:
    """A :class:`shape`'s boundary, meshed, and nothing else -- no volume fill.

    This is the fallback for a plan with no closed form -- in practice, ``fillet``, which *removes*
    material near edges and so has neither analytic membership nor an analytic boundary. One boundary
    mesh answers all three questions such a plan cannot answer for itself: where the surface is,
    which way it faces, and what is inside.

    ``sweep`` is the other plan with no closed form, and it is NOT served here. A sweep along a
    straight line is rewritten as an ``extrude`` and stays analytic; a sweep along an arc comes back
    from the mesher with its seam unsewn (7 edges bounding a single facet, and more as h falls), and
    is refused rather than answered from an open surface.

    **Scope limit, stated up front:** facets are straight-sided, so on a *curved* boundary the
    normal is piecewise constant and O(h) wrong -- measured on a unit sphere, 7.5 deg median at
    ``h=0.5`` falling to 2.2 deg at ``h=0.15``, i.e. halving with h. Tighten it with ``.size(h)``.
    At a *crease* the facet normal is exact, because a facet lies wholly on one face; that is the
    property a point cloud cannot have at any density (a nearest-neighbour lookup across an edge of
    a box is a full 90 deg wrong, and only the frequency of that falls with resolution, never the
    magnitude). Membership is likewise the polyhedron's, not the true solid's: the two differ by
    the sagitta, O(h^2).

    Attributes:
        points: ``(P, 3)`` vertices.
        facets: ``(F, k)`` segments (``k = 2``, 2-D shape) or triangles (``k = 3``).
        normals: ``(F, 3)`` unit outward normals.
        measures: ``(F,)`` facet lengths or areas.
        dim: the shape's dimension.
    """

    points: np.ndarray  # (P, 3)
    facets: np.ndarray  # (F, k) -- k = 2 segments (2-D shape) or 3 triangles (3-D shape)
    normals: np.ndarray  # (F, 3) unit, outward
    measures: np.ndarray  # (F,) length or area
    dim: int  # the SHAPE's dimension; facets are (dim - 1)-dimensional

    # ----- queries ---------------------------------------------------------------
    def bounds(self):
        """``(lo, hi)`` of the tessellation. Exact for the polyhedron, which *is* this path's domain."""
        v = self.points
        return tuple(v.min(axis=0)), tuple(v.max(axis=0))

    def contains(self, points, tol: float = 0.0):
        """Even-odd (crossing-number) point membership against the facets.

        A ray from each query point crosses a closed surface an odd number of times exactly when the
        point is inside. No orientation is assumed, which is what lets :meth:`_oriented` use this to
        *derive* the outward direction rather than trusting the mesher's winding.

        Args:
            points: query points, ``(N, d)``.
            tol: unused by the crossing test; kept for the primitive ``contains`` signature.

        Returns:
            A boolean mask, ``(N,)``.
        """
        q = _to3(np.asarray(points, dtype=float))
        if len(q) == 0:
            return np.zeros(0, dtype=bool)
        return self._inside(q, rays=1)

    def _inside(self, q, rays: int):
        """Even-odd membership from ``rays`` independent casts, by majority when there is more than one."""
        votes = np.zeros(len(q), dtype=int)
        chunk = max(1, int(4_000_000 // max(len(self.facets), 1)))
        for r in range(rays):
            for lo in range(0, len(q), chunk):
                sl = slice(lo, min(lo + chunk, len(q)))
                votes[sl] += self._crossings(q[sl], r) % 2
        return votes * 2 > rays

    def _crossings(self, q, ray: int = 0):
        v = self.points[self.facets]  # (F, k, 3)
        if self.facets.shape[1] == 2:
            # 2-D: cast along +x and count segment crossings. The half-open `>` test on the two
            # endpoints is what makes a ray through a shared vertex count once, not twice.
            ang = _RAY_ANGLES[ray]
            if ang:  # rotate the whole picture instead of casting along a rotated ray
                c, sn = math.cos(ang), math.sin(ang)
                rot = np.array([[c, sn], [-sn, c]])
                a, b = v[:, 0, :2] @ rot.T, v[:, 1, :2] @ rot.T
                q = q[:, :2] @ rot.T
            else:
                a, b = v[:, 0, :2], v[:, 1, :2]
            qy = q[:, None, 1]
            straddles = (a[None, :, 1] > qy) != (b[None, :, 1] > qy)
            dy = (b[:, 1] - a[:, 1])[None, :]
            safe = np.where(straddles, np.where(np.abs(dy) > 0.0, dy, 1.0), 1.0)
            x_hit = (b[:, 0] - a[:, 0])[None, :] * (qy - a[None, :, 1]) / safe + a[None, :, 0]
            return (straddles & (q[:, None, 0] < x_hit)).sum(axis=1)
        # 3-D: Moller & Trumbore, "Fast, Minimum Storage Ray/Triangle Intersection",
        # Journal of Graphics Tools 2(1), 1997.
        a, b, c = v[:, 0], v[:, 1], v[:, 2]
        e1, e2 = b - a, c - a
        d = _RAY_DIRS[ray]
        h = np.cross(d, e2)  # (F, 3)
        det = np.einsum("fi,fi->f", e1, h)  # (F,)
        parallel = np.abs(det) < 1e-14
        inv = 1.0 / np.where(parallel, 1.0, det)
        s = q[:, None, :] - a[None]  # (m, F, 3)
        u = np.einsum("mfi,fi->mf", s, h) * inv[None]
        qv = np.cross(s, e1[None])  # (m, F, 3)
        w = (qv @ d) * inv[None]
        t = np.einsum("mfi,fi->mf", qv, e2) * inv[None]
        hit = (u >= 0.0) & (w >= 0.0) & (u + w <= 1.0) & (t > 1e-12) & ~parallel[None]
        return hit.sum(axis=1)

    # ----- draws -----------------------------------------------------------------
    def sample_boundary(self, n: int, rng=None):
        """``(points (n,3), normals (n,3))`` uniform by measure over the facets.

        Each facet is chosen with probability proportional to its length/area, then a point is drawn
        uniformly inside it -- the triangle case by the reflected-barycentric map of Turk, "Generating
        Random Points in Triangles", Graphics Gems, 1990. The normal is the facet's own, so it is
        exact wherever the facet is (everywhere on a flat face) and O(h) on a curved one.

        Args:
            n: number of points.
            rng: a NumPy ``Generator``; ``None`` makes a fresh unseeded one.

        Returns:
            tuple: ``(points, normals)``, each ``(n, 3)``.
        """
        rng = np.random.default_rng() if rng is None else rng
        n = int(n)
        if n <= 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        w = self.measures / self.measures.sum()
        idx = rng.choice(len(self.facets), size=n, p=w)
        v = self.points[self.facets[idx]]  # (n, k, 3)
        if self.facets.shape[1] == 2:
            u = rng.uniform(size=(n, 1))
            pts = v[:, 0] + u * (v[:, 1] - v[:, 0])
        else:
            u = rng.uniform(size=n)
            t = rng.uniform(size=n)
            fold = u + t > 1.0  # reflect the far half of the unit square back into the triangle
            u = np.where(fold, 1.0 - u, u)[:, None]
            t = np.where(fold, 1.0 - t, t)[:, None]
            pts = v[:, 0] + u * (v[:, 1] - v[:, 0]) + t * (v[:, 2] - v[:, 0])
        return pts, self.normals[idx]

    def sample_interior(self, n: int, rng=None, max_rounds: int = 10_000):
        """``(n, 3)`` points drawn uniformly from inside the tessellated boundary, by rejection.

        Args:
            n: number of points.
            rng: a NumPy ``Generator``; ``None`` makes a fresh unseeded one.
            max_rounds: cap on rejection rounds before giving up.

        Returns:
            The points, ``(n, 3)``.
        """
        rng = np.random.default_rng() if rng is None else rng
        n = int(n)
        if n <= 0:
            return np.zeros((0, 3))
        lo, hi = (np.asarray(v, dtype=float) for v in self.bounds())
        span = hi - lo
        free = span > 0.0
        out, have = [], 0
        for _ in range(max_rounds):
            batch = max(4 * (n - have), 256)
            cand = np.tile(lo, (batch, 1))
            cand[:, free] += rng.uniform(0.0, 1.0, size=(batch, int(free.sum()))) * span[free]
            keep = cand[self.contains(cand)]
            if len(keep):
                out.append(keep)
                have += len(keep)
            if have >= n:
                return np.concatenate(out, axis=0)[:n]
        raise RuntimeError(
            f"sample_interior drew {max_rounds} rounds without reaching {n} points (got {have}) "
            f"inside the tessellated boundary."
        )


def _edge_multiplicity(facets):
    """``{how many facets share an edge: how many edges}`` -- ``{2: n}`` on a closed manifold."""
    k = facets.shape[1]
    pairs = np.concatenate([facets[:, [i, (i + 1) % k]] for i in range(k)], axis=0)
    _e, counts = np.unique(np.sort(pairs, axis=1), axis=0, return_counts=True)
    return {int(m): int((counts == m).sum()) for m in unique_values(counts)}


def _tessellate(shape) -> BoundaryMesh:
    """Mesh ``shape``'s boundary and derive per-facet normals, outward, from first principles."""
    from .emit import boundary_tessellation

    pts, facets = boundary_tessellation(shape)
    multiplicity = _edge_multiplicity(facets)
    if set(multiplicity) != {2}:
        raise RuntimeError(
            f"the boundary mesh of this plan is not a closed manifold -- edge multiplicity "
            f"{multiplicity}, where every edge of a closed surface is shared by exactly 2 facets. "
            f"Without a closed surface there is no inside to test for, so this shape cannot be "
            f"sampled mesh-free, and refining is not the answer -- measured on a solid swept along "
            f"an arc, whose seam the mesher leaves unsewn, the count of open edges runs 7 at h=0.3 "
            f"and 24 at h=0.08. Build this one with .build() and mesh the volume."
        )
    v = pts[facets]
    if facets.shape[1] == 2:
        t = v[:, 1] - v[:, 0]
        measures = np.linalg.norm(t[:, :2], axis=1)
        raw = np.stack([t[:, 1], -t[:, 0], np.zeros(len(t))], axis=1)
    else:
        cr = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
        measures = 0.5 * np.linalg.norm(cr, axis=1)
        raw = cr
    norm = np.linalg.norm(raw, axis=1, keepdims=True)
    # A degenerate sliver carries no measure, so it is never sampled from and has no normal to
    # speak of -- but it stays in the surface used for ray casting. Removing it would punch a hole
    # in a closed surface, and the even-odd rule is only a membership test while the surface closes.
    ok = (measures > 0.0) & (norm[:, 0] > 0.0)
    raw = np.divide(raw, np.where(norm > 0.0, norm, 1.0))
    measures = np.where(ok, measures, 0.0)
    centre = v.mean(axis=1)

    # Orient each facet by asking which of its two sides is inside, rather than by trusting the
    # mesher's winding. The winding LOOKS usable -- the divergence integral over gmsh's own facet
    # order recovers the volume of a box exactly and of a sphere to a chord's accuracy -- but it is
    # not consistent for a swept solid, where the deficit from flipped facets hides inside the
    # deficit a chord already has. Asking each facet costs one ray cast per facet and cannot be
    # fooled that way.
    probe = BoundaryMesh(pts, facets, raw, measures, shape.dim)
    # Step off by a quarter of the facet's own size: past the sagitta of a chord (L^2/8R < L/4 for
    # any mesh worth the name), short of leaving a thin region.
    step = 0.25 * (measures if facets.shape[1] == 2 else np.sqrt(2.0 * measures))[:, None]
    rays = len(_RAY_ANGLES) if facets.shape[1] == 2 else len(_RAY_DIRS)
    out_side = probe._inside(centre + step * raw, rays=rays)
    in_side = probe._inside(centre - step * raw, rays=rays)
    undecided = (out_side == in_side) & ok
    if undecided.any():
        raise RuntimeError(
            f"could not orient {int(undecided.sum())} of {len(facets)} boundary facets: stepping "
            f"either way off the facet lands on the same side of the surface. The boundary mesh is "
            f"too coarse for the feature it is resolving -- give the shape a smaller .size(h)."
        )
    normals = np.where(out_side[:, None], -raw, raw)
    return BoundaryMesh(pts, facets, normals, measures, shape.dim)


def _can_sample_meshfree(shape):
    """``(can_it, why_not)`` -- whether ``shape`` hands out points without a VOLUME mesh.

    True for an analytic plan (no gmsh at all) and for one served by a boundary tessellation (gmsh
    once, on the surface only). A plan that can do neither keeps the eager meshing path rather than
    being half-served, and ``why_not`` carries the reason so the domain can say it out loud instead
    of quietly meshing.
    """
    if shape.is_analytic():
        return True, None
    try:
        shape.tessellate()
    except Exception as exc:  # noqa: BLE001 - any mesher failure means "cannot serve this plan"
        return False, str(exc).split(".")[0]
    return True, None


# `Shape` was the spelling until this rename. Kept as an alias: every existing script, the tutorials
# and any downstream code still says `jno.shape`, and breaking all of them over a capital letter is
# not a trade worth making. Prefer `shape`, which matches `jno.domain` / `jno.core` / `jno.fem`.
Shape = shape
