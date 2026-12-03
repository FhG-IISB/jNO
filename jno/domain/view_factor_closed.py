"""Closed-form axisymmetric view factors: the azimuthal integral is evaluated analytically.

The rotational integral of the diffuse kernel has a primitive in closed form, so the 2*pi sweep never
has to be quadratured and no ``n_phi`` parameter exists. Occlusion boundaries are likewise algebraic
rather than sampled, so a shadow edge is resolved exactly instead of to an azimuthal bin width.

Reference: F. Dupret, P. Nicodeme, Y. Ryckmans, P. Wouters and M. J. Crochet, "Global modelling of
heat transfer in crystal growth furnaces", *Int. J. Heat Mass Transfer* **33**(9) 1849-1871 (1990),
section 3.2. The paper states the form of its eq. (24) but not its coefficients; they are derived
below.

Why this replaces the sampled kernel
------------------------------------
The previous path sphere-traced every element pair at every azimuth against a rasterised signed
distance field whose cell size is set by the *thinnest solid* in the scene. On the reference furnace
that made the 189-element growth cavity cost twice as much as the 477-element chamber. Measured on
that furnace: 106.3 s -> 9.0 s (11.8x), with closure error simultaneously *lower* than the kernel it
replaces (2.8e-02 against 9.2e-02 on the cavity, 3.4e-02 against 4.2e-02 on the chamber, both before
any ``enforce_closure`` normalisation).

The mathematics
---------------
With ``x = (r,0,z)`` carrying unit normal ``(n_r, n_z)``, ``x' = (r',0,z')`` carrying ``(n_r', n_z')``,
``d = z' - z``, and ``x'`` rotated to azimuth ``t``, every factor of the Lambert kernel is a rational
function of ``cos t`` alone::

    (x*-x).n   = a'  + b'  cos t      a'  =  d n_z  - r  n_r ,   b'  = r' n_r
    (x-x*).n*  = a'' + b'' cos t      a'' = -r' n_r'- d  n_z',   b'' = r  n_r'
    |x*-x|^2   = a   + b   cos t      a   = r^2 + r'^2 + d^2 ,   b   = -2 r r'

so with ``s = sqrt(a^2-b^2)``, ``S(t) = sin t/(a + b cos t)`` and
``T(t) = (2/s) atan2(sqrt(a-b) sin(t/2), sqrt(a+b) cos(t/2))``::

    G0(t) = (a T - b S)/s^2      G1(t) = (a S - b T)/s^2      G2(t) = [t - 2a T + a^2 G0]/b^2

    integral over [t0,t1] = a'a'' G0 + (a'b'' + a''b') G1 + b'b'' G2      (evaluated t1 - t0)

``G0`` and ``G1`` follow from solving the 2x2 system formed by
``d/dt[sin t/(a+b cos t)] = (a cos t + b)/(a+b cos t)^2`` and
``(a + b cos t)/(a+b cos t)^2 = 1/(a+b cos t)``. ``T`` uses ``atan2`` rather than
``atan(tan(t/2))``, which would blow up at ``t = pi``.

Numerical hazards, all of which produce plausible wrong answers rather than crashes
----------------------------------------------------------------------------------
* **Coincident points** (``r = r'``, ``d = 0`` -- the diagonal's ``q == p`` term) give ``a + b = 0``,
  so ``s = 0`` and every ``G`` diverges *individually* while their combination stays finite: numerator
  and denominator share the factor ``(1 - cos t)^2`` exactly and the kernel is the constant
  ``b'b''/b^2``. A ring genuinely sees itself around the azimuth, so this term is physical.
* **Near-axis** ``b = -2 r r' -> 0`` leaves a removable ``1/b^2`` in ``G2``, switched to its limit.
* **Grazing chords** make the intersection quadratic tangent, discriminant exactly zero -- and rounding
  lands it on either side (measured -16 against terms of order 7.6e16). Testing ``disc >= 0`` discards
  the root and can zero an entire pair.
* **Horizontal or vertical sides** have zero extent along one axis, so an on-segment window must scale
  with the side, not be an absolute epsilon.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

__all__ = ["view_factor_axisymmetric_closed", "segments_from_polygons"]


# ---------------------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------------------
def segments_from_polygons(geoms: Sequence) -> np.ndarray:
    """Flatten shapely meridian polygons to ``(S, 4)`` occluding segments ``(r_j, z_j, r_k, z_k)``.

    Interior rings are included as well as exteriors: a "leftover void" region built as
    ``scene.difference(union(solids))`` is a polygon **with holes**, and dropping its interiors
    silently removes most of the occluders.
    """
    out = []
    for poly in geoms or ():
        for g in getattr(poly, "geoms", [poly]):
            ext = getattr(g, "exterior", None)
            if ext is None:
                continue
            for ring in [ext, *list(getattr(g, "interiors", []))]:
                xy = _merge_collinear(np.asarray(ring.coords, dtype=float))
                for k in range(len(xy) - 1):
                    out.append((xy[k, 0], xy[k, 1], xy[k + 1, 0], xy[k + 1, 1]))
    return np.asarray(out, dtype=float) if out else np.zeros((0, 4))


def _merge_collinear(xy, rtol=1e-12):
    """A closed ring without its collinear interior vertices: the same outline as fewer, longer sides. A solid
    outlined by the union of its mesh cells arrives as hundreds of mesh-edge pieces per straight wall, and the
    visibility test loops over sides, so this alone takes the occluder count from thousands to the outline's
    real corners. A vertex is dropped when its two sides are parallel and point the same way (|cross| <=
    rtol |a| |b|, dot > 0): the outline is unchanged up to round-off."""
    pts = xy[:-1] if len(xy) > 1 and np.allclose(xy[0], xy[-1]) else xy
    n = len(pts)
    if n < 4:
        return xy
    a = pts - np.roll(pts, 1, axis=0)  # side into each vertex
    b = np.roll(pts, -1, axis=0) - pts  # side out of it
    cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    dot = (a * b).sum(1)
    keep = ~((np.abs(cross) <= rtol * np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)) & (dot > 0))
    if keep.sum() < 3:
        return xy
    kept = pts[keep]
    return np.vstack([kept, kept[:1]])


# ---------------------------------------------------------------------------------------
# occlusion & assembly (Warp kernels live in jno.utils.solver._warp_geom)
# ---------------------------------------------------------------------------------------
def _visible_gaps(mids, sides, max_gaps=6, chunk=64):
    """Merged visible azimuth intervals per element pair, occlusion only (symmetric)."""
    del chunk
    from ..utils.solver._warp_geom import closed_vf_visible_gaps_warp

    mids_a = np.asarray(mids, dtype=float)
    sides_a = np.asarray(sides, dtype=float) if len(sides) else np.zeros((0, 4))
    G0, G1, n_over = closed_vf_visible_gaps_warp(mids_a, sides_a, max_gaps=int(max_gaps))
    if n_over:
        import logging

        logging.getLogger(__name__).warning(
            "%d element pairs needed more than max_gaps=%d visible azimuth intervals; "
            "the excess was dropped. Raise max_gaps for strongly multiply-occluded geometry.",
            n_over,
            max_gaps,
        )
    return G0, G1


def view_factor_axisymmetric_closed(
    E0, E1, Nrm, *, occluders=(), n_quad: int = 3, max_gaps: int = 6, chunk: int = 64
) -> np.ndarray:
    """Element-to-element axisymmetric view factors, azimuth integrated in closed form.

    ``E0``/``E1`` are ``(m, 2)`` meridional endpoints ``(r, z)``; ``Nrm`` is ``(m, 2)`` unit normals
    pointing into the enclosure; ``occluders`` is an ``(S, 4)`` array of blocking segments (use
    :func:`segments_from_polygons`). ``n_quad`` is the meridional Gauss order, used on **both** sides
    of every pair so that ``A_i F_ij`` is manifestly symmetric and reciprocity holds to round-off.

    Returns ``(m, m)`` with ``F[i,j]`` the fraction of diffuse energy leaving element ``i`` that
    reaches ``j`` -- the same normalisation as the sampled kernel, ``sum_q a_q sum_p a_p K_c / sum_q
    a_q`` with ``a = r * w``. The diagonal is kept: a ring sees itself around the azimuth.
    """
    del chunk
    E0 = np.asarray(E0, dtype=float)
    E1 = np.asarray(E1, dtype=float)
    Nrm = np.asarray(Nrm, dtype=float)
    sides = np.asarray(occluders, dtype=float) if len(occluders) else np.zeros((0, 4))

    from ..utils.solver._warp_geom import view_factor_axisymmetric_closed_warp

    F_w, n_over = view_factor_axisymmetric_closed_warp(E0, E1, Nrm, sides, n_quad=int(n_quad), max_gaps=int(max_gaps))
    if n_over:
        import logging

        logging.getLogger(__name__).warning(
            "%d element pairs needed more than max_gaps=%d visible azimuth intervals; "
            "the excess was dropped. Raise max_gaps for strongly multiply-occluded geometry.",
            n_over,
            max_gaps,
        )
    return F_w
