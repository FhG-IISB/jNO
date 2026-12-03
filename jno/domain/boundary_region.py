from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# How many vertices a facet has decides which field it belongs in. A 3-D boundary facet is a triangle
# on a tetrahedral mesh and a quadrilateral on a hexahedral one, so the store cannot be picked from
# the dimension -- which is what left every hexahedral boundary region with no entities at all.
_FIELD_BY_ARITY = {2: "edges", 3: "triangles", 4: "quads"}

# Slack on the dimensionless edge-side test for a quad, and on the barycentric one for a triangle.
# The quad slack is the looser of the two because its test runs on quantities of order h^2 rather
# than on barycentric coordinates of order 1.
_SLACK_TRI = 1e-6  # relative, and above float32 eps (~1.2e-7); see the barycentric test in `contains`
_SLACK_QUAD = 1e-6

#: Bytes one batch of :func:`map_points` may hold. A region test compares a point with EVERY facet, so a
#: batch of ``B`` points materialises ``B x n_facets`` intermediates; one vmap over all boundary nodes was
#: quadratic in the mesh size -- 6 GB of host memory at 206k DOFs on a 3-D box, the build's peak.
_POINT_BUDGET_BYTES = 256 << 20
#: Per (point, facet) pair: the triangle test keeps ~24 float64 intermediates of the facet axis alive.
_BYTES_PER_PAIR = 24 * 8


def point_chunk(n_entities: int, budget: int = None) -> int:
    """Points per batch so that ``batch x n_entities`` pairs stay within ``budget`` bytes (at least 1)."""
    budget = _POINT_BUDGET_BYTES if budget is None else int(budget)
    return max(1, budget // (max(1, int(n_entities)) * _BYTES_PER_PAIR))


def map_points(fn, pts, n_entities: int, *, with_index: bool = False, budget: int = None) -> np.ndarray:
    """``fn`` over every row of ``pts`` -- ``fn(p)`` or, ``with_index``, ``fn(p, i)`` -- in memory-bounded batches.

    One compiled ``vmap`` serves every batch: the last batch is padded to the batch size, so the program
    compiles once, and the padding rows are dropped from the result. ``n_entities`` is the number of
    facets ``fn`` tests a point against (:attr:`BoundaryRegion.n_entities`); it sizes the batch."""
    import jax
    import jax.numpy as jnp

    pts = np.asarray(pts)
    n = int(pts.shape[0])
    if n == 0:
        return np.zeros(0, dtype=bool)
    chunk = min(n, point_chunk(n_entities, budget))
    run = jax.jit(jax.vmap(fn))
    out = []
    for s in range(0, n, chunk):
        blk = pts[s : s + chunk]
        k = blk.shape[0]
        if k < chunk:
            blk = np.concatenate([blk, np.repeat(blk[-1:], chunk - k, axis=0)])
        args = (jnp.asarray(blk),) if not with_index else (jnp.asarray(blk), jnp.arange(s, s + chunk))
        out.append(np.asarray(run(*args))[:k].reshape(-1))
    return np.concatenate(out)


@dataclass
class BoundaryRegion:
    tag: str
    dim: int
    points: np.ndarray
    edges: Optional[np.ndarray] = None
    triangles: Optional[np.ndarray] = None
    quads: Optional[np.ndarray] = None
    tol: float = 1e-8

    @classmethod
    def from_facets(cls, tag: str, dim: int, points: np.ndarray, ents, tol: float = 1e-8) -> "BoundaryRegion":
        """Build a region from one facet array ``(E, k, dim)``, storing it by its vertex count ``k``.

        The three callers that build a sub-region from a parent's facets used to choose the field with
        ``edges if dim == 2 else triangles``, so a quadrilateral facet was written into ``triangles``
        and read back as a triangle. Dispatching in one place makes that impossible.

        Args:
            tag: the region's tag.
            dim: the spatial dimension.
            points: the mesh points.
            ents: the facets, ``(E, k, dim)`` vertex coordinates (``k = 2`` edges, ``3`` triangles,
                ``4`` quadrilaterals).
            tol: membership tolerance.

        Returns:
            BoundaryRegion: the region.
        """
        ents = np.asarray(ents)
        field = _FIELD_BY_ARITY.get(int(ents.shape[1])) if ents.ndim == 3 else None
        if field is None:
            raise ValueError(
                f"BoundaryRegion.from_facets({tag!r}): expected facets of shape (E, k, dim) with "
                f"k in {sorted(_FIELD_BY_ARITY)}, got {np.shape(ents)}."
            )
        return cls(tag=tag, dim=dim, points=points, tol=tol, **{field: ents})

    @property
    def n_entities(self) -> int:
        """How many entities :meth:`contains` tests a point against (its facets, else its points)."""
        f = self.facets
        return int(len(f)) if f is not None else int(len(self.points))

    def contains_points(self, pts) -> np.ndarray:
        """:meth:`contains` for every row of ``pts``, in memory-bounded batches (:func:`map_points`)."""
        from ..utils.solver._warp_geom import region_contains_points_warp, warp_available

        if warp_available():
            got = region_contains_points_warp(
                pts,
                self.dim,
                float(self.tol),
                edges=self.edges,
                triangles=self.triangles,
                quads=self.quads,
                fallback_points=self.points,
                slack_tri=_SLACK_TRI,
                slack_quad=_SLACK_QUAD,
            )
            if got is not None:
                return got
        return map_points(self.contains, pts, self.n_entities).astype(bool)

    @property
    def facets(self) -> Optional[np.ndarray]:
        """This region's facets, whatever their vertex count — the mirror of ``domain.tag_facets``."""
        for ents in (self.edges, self.triangles, self.quads):
            if ents is not None and len(ents):
                return ents
        return None

    def _in_quads(self, p):
        """Membership in a quadrilateral facet: near its plane, and inside all four edge half-planes.

        Splitting the quad into triangles instead — either along a diagonal or as a centroid fan — puts
        an interior triangle edge inside the face, and a point on one lands at a barycentric coordinate
        of exactly zero reached by cancelling two numbers of order 1/2. That is below the float32
        roundoff floor: measured on a 3x3x3 hexahedral box, the centroid fan missed **36 of 216** facet
        edge midpoints where the triangle path missed none. Testing the edges directly removes every
        interior edge, so the only near-zero left is a point on the facet's own boundary — the same case
        a triangular mesh has, at a magnitude of order h^2 rather than a cancellation.
        """
        import jax.numpy as jnp

        q = jnp.asarray(self.quads)  # (Q, 4, 3)
        # The two diagonals give the normal of a quad that need not be planar -- the same rule the
        # facet tables use (`fem_facets.compute_face_normals`).
        n = jnp.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        scale = jnp.linalg.norm(n, axis=1)  # ~ 2 * facet area: the natural size of the tests below
        n = n / jnp.maximum(scale, 1e-30)[:, None]

        plane_dist = jnp.abs(jnp.sum((p[None, :] - q[:, 0]) * n, axis=1))
        side = jnp.stack(
            [jnp.sum(jnp.cross(q[:, (i + 1) % 4] - q[:, i], p[None, :] - q[:, i]) * n, axis=1) for i in range(4)],
            axis=0,
        )  # (4, Q), positive inside for a cyclically ordered facet
        inside = jnp.all(side >= -_SLACK_QUAD * jnp.maximum(scale, 1e-30)[None, :], axis=0)
        return jnp.any((plane_dist <= self.tol) & inside)

    def contains(self, p):
        """Whether a point lies on this region (on one of its edges in 2-D, its facets in 3-D).

        Args:
            p: the point; only its first ``dim`` coordinates are used.

        Returns:
            A boolean (traceable) scalar.
        """
        import jax.numpy as jnp

        p = jnp.asarray(p)[: self.dim]

        # 2D: segment membership
        if self.dim == 2 and self.edges is not None and len(self.edges) > 0:
            a = jnp.asarray(self.edges[:, 0, :])  # (E,2)
            b = jnp.asarray(self.edges[:, 1, :])  # (E,2)

            ab = b - a
            ap = p[None, :] - a

            ab_len2 = jnp.sum(ab * ab, axis=1)
            ab_len2 = jnp.maximum(ab_len2, 1e-30)

            t = jnp.sum(ap * ab, axis=1) / ab_len2
            t = jnp.clip(t, 0.0, 1.0)

            proj = a + t[:, None] * ab
            dist2 = jnp.sum((proj - p[None, :]) ** 2, axis=1)
            return jnp.any(dist2 <= self.tol * self.tol)

        # 3D: quadrilateral membership (a hexahedral mesh's facet)
        if self.dim == 3 and self.quads is not None and len(self.quads) > 0:
            return self._in_quads(p)

        # 3D: triangle membership
        if self.dim == 3 and self.triangles is not None and len(self.triangles) > 0:
            a = jnp.asarray(self.triangles[:, 0, :])  # (T,3)
            b = jnp.asarray(self.triangles[:, 1, :])
            c = jnp.asarray(self.triangles[:, 2, :])

            ab = b - a
            ac = c - a
            ap = p[None, :] - a

            n = jnp.cross(ab, ac)
            n_norm = jnp.linalg.norm(n, axis=1)
            n_norm = jnp.maximum(n_norm, 1e-30)

            plane_dist = jnp.abs(jnp.sum(ap * n, axis=1)) / n_norm

            d00 = jnp.sum(ab * ab, axis=1)
            d01 = jnp.sum(ab * ac, axis=1)
            d11 = jnp.sum(ac * ac, axis=1)
            d20 = jnp.sum(ap * ab, axis=1)
            d21 = jnp.sum(ap * ac, axis=1)

            denom = d00 * d11 - d01 * d01
            denom = jnp.maximum(denom, 1e-30)

            v = (d11 * d20 - d01 * d21) / denom
            w = (d00 * d21 - d01 * d20) / denom
            u = 1.0 - v - w

            # The slack has to SCALE, exactly as it does for a quad facet above -- there the test
            # quantity is an area and the slack is a fraction of the facet's own area. Here the
            # barycentrics are ratios, so what the slack must track is the CANCELLATION that produced
            # them: `v` is a difference of two products divided by `denom` (~ (2*area)^2), and it loses
            # digits when those products are large and the triangle is small or thin. Scaling by their
            # magnitude is that condition number.
            #
            # The absolute 1e-8 this replaces could not work in the default float32 at all: it sits
            # BELOW float32 eps (~1.2e-7), so a point exactly on a shared edge -- where the barycentric
            # is a zero reached by cancelling two numbers of order 1/2 -- fell outside a slack that was
            # numerically indistinguishable from zero. Measured: 12 of 324 facet edge midpoints on a
            # tetrahedral box reported outside, on a test that has failed since it was written.
            cancel_v = (jnp.abs(d11 * d20) + jnp.abs(d01 * d21)) / denom
            cancel_w = (jnp.abs(d00 * d21) + jnp.abs(d01 * d20)) / denom
            slack_v = _SLACK_TRI * jnp.maximum(cancel_v, 1.0)
            slack_w = _SLACK_TRI * jnp.maximum(cancel_w, 1.0)
            inside = (u >= -(slack_v + slack_w)) & (v >= -slack_v) & (w >= -slack_w)
            return jnp.any((plane_dist <= self.tol) & inside)

        # fallback only if no explicit entities are available
        pts = jnp.asarray(self.points[:, : self.dim])
        d = jnp.linalg.norm(pts - p[None, :], axis=1)
        return jnp.any(d <= self.tol)
