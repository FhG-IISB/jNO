"""Per-region (sub-domain) volume integration in ``jno.fem``.

A weak term written on a *sub-region's* coordinates integrates over that sub-region's cells only,
instead of the whole domain. The region is carried by the coordinate tag (exactly like a boundary
term), and a cell belongs to a region iff its **centroid** does -- classified once at assembly build
time against a ``domain.tag`` predicate (or a geometry part). Internally the term is multiplied by a
``RegionMask`` leaf that the assembly kernel resolves from a constant per-cell ``volume_var``; because the
mask is just a scalar coefficient on the integrand, it composes with every coefficient kind
(constant / ``jno.fn`` / ``.freeze()`` / trainable) and every solve form.

These tests lock the headline behaviours:
  * the mask restricts integration **exactly** to the region's cells (a region load integrates to the
    region's cell area);
  * a region operator term **converges** to the same problem written with a ``jno.fn`` indicator
    coefficient (centroid vs quad-point differ only on interface cells -> O(h));
  * it works in **nonlinear**, **multifield**, **transient**, and **3D** forms;
  * a **scalar parameter trained on a sub-region** is recovered through ``crux``;
  * it works **second order in time** (one inertia + stiffness term per material).
"""

from __future__ import annotations

import numpy as np
import pytest

import jno

pytest.importorskip("shapely", reason="shapely required for PolygonDomain")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from shapely.geometry import box  # noqa: E402

from jno.utils.solver.newton_krylov import newton_krylov  # noqa: E402

_DISK = lambda x, y: (x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.2**2  # noqa: E731  (an interior sub-region)


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _disk_setup(mesh_size=0.08):
    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=mesh_size)
    d.tag("disk", _DISK)
    u, phi = d.fem_symbols()
    xi, yi, _ = d.variable("interior", split=True)
    xd, yd, _ = d.variable("disk", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    return (
        d,
        u,
        phi,
        (xi, yi),
        (xb, yb),
        (u.bind(x=xi, y=yi), phi.bind(x=xi, y=yi)),
        (u.bind(x=xd, y=yd), phi.bind(x=xd, y=yd)),
    )


def _solve(fem):
    return np.linalg.solve(np.asarray(fem.A), np.asarray(fem.b).reshape(-1))


def _indicator(xi, yi):
    return jno.fn(lambda x, y: jnp.where(_DISK(x, y), 1.0, 0.0), [xi, yi])


# ==========================================================================
# the mask restricts integration EXACTLY to the region's cells
# ==========================================================================
def test_region_load_integrates_over_region_cells_only():
    """A region-restricted load ``-1*v`` has ``sum(b) = area of the disk's cells (~ pi r^2)``; a
    whole-domain load over the interior sub-region equals the full area. Exact (not O(h)) because it
    is literally the integral of the per-cell indicator."""
    d, u, phi, (xi, yi), (xb, yb), (ui, vi), (ud, vd) = _disk_setup(mesh_size=0.05)
    disk = jno.fem([ui.x * vi.x + ui.y * vi.y, -1.0 * vd, u(xb, yb) - 0.0])
    area = float(np.asarray(disk.b).sum())
    assert abs(area - np.pi * 0.2**2) < 5e-3, f"disk load should integrate to ~pi r^2, got {area:.4f}"


# ==========================================================================
# region operator converges to the jno.fn-indicator coefficient form
# ==========================================================================
def test_region_operator_converges_to_indicator_reference():
    """``k1*grad over whole + dk*grad over disk`` (piecewise k) converges to ``(k1+dk*ind)*grad``
    under refinement -- they differ only on interface cells (centroid vs quad-point), measure O(h)."""
    diffs = []
    for ms in (0.08, 0.04):
        d, u, phi, (xi, yi), (xb, yb), (ui, vi), (ud, vd) = _disk_setup(mesh_size=ms)
        reg = jno.fem([ui.x * vi.x + ui.y * vi.y, 9.0 * (ud.x * vd.x + ud.y * vd.y), -1.0 * vi, u(xb, yb) - 0.0])
        ind = _indicator(xi, yi)
        ref = jno.fem([(1.0 + 9.0 * ind) * (ui.x * vi.x + ui.y * vi.y), -1.0 * vi, u(xb, yb) - 0.0])
        diffs.append(np.max(np.abs(_solve(reg) - _solve(ref))))
    assert diffs[0] < 5e-3 and diffs[1] < diffs[0], f"region operator should converge to indicator ref, got {diffs}"


def test_two_terms_on_same_region_compose():
    """Two volume terms on the same sub-region (stiffness + a reaction) both restrict correctly --
    region detection and masking are per-term, not per-fem-call."""
    d, u, phi, (xi, yi), (xb, yb), (ui, vi), (ud, vd) = _disk_setup(mesh_size=0.06)
    ind = _indicator(xi, yi)
    reg = jno.fem([ui.x * vi.x + ui.y * vi.y, 3.0 * (ud.x * vd.x + ud.y * vd.y), 5.0 * ud * vd, -1.0 * vi, u(xb, yb) - 0.0])
    ref = jno.fem([(1.0 + 3.0 * ind) * (ui.x * vi.x + ui.y * vi.y), 5.0 * ind * ui * vi, -1.0 * vi, u(xb, yb) - 0.0])
    assert np.max(np.abs(_solve(reg) - _solve(ref))) < 5e-3


# ==========================================================================
# coordinate REUSE across fem() calls keeps the region (the retag-leak guard)
# ==========================================================================
def test_region_survives_coord_reuse_across_fem_calls():
    """`_retag_coords_for_quadrature` rebinds a coord's `.tag` to the quadrature pool in place; reusing
    the SAME sub-region coord objects in a later jno.fem() call must still integrate over the region
    (recovered via `_jno_region_tag`), not silently over the whole domain. Two builds off one stored
    `ud,vd` must give the identical matrix."""
    d, u, phi, (xi, yi), (xb, yb), (ui, vi), (ud, vd) = _disk_setup(mesh_size=0.12)
    A1 = np.asarray(jno.fem([ui.x * vi.x + ui.y * vi.y, 7.0 * (ud.x * vd.x + ud.y * vd.y), -1.0 * vi, u(xb, yb) - 0.0]).A)
    A2 = np.asarray(jno.fem([ui.x * vi.x + ui.y * vi.y, 7.0 * (ud.x * vd.x + ud.y * vd.y), -1.0 * vi, u(xb, yb) - 0.0]).A)
    # allclose (not array_equal): GPU reductions are not bit-deterministic across two assemblies.
    assert np.allclose(A1, A2), "reusing sub-region coords across fem() calls changed the assembled matrix"
    # and it must NOT have collapsed to the whole-domain operator on the second build
    A_whole = np.asarray(jno.fem([8.0 * (ui.x * vi.x + ui.y * vi.y), -1.0 * vi, u(xb, yb) - 0.0]).A)
    assert not np.allclose(A2, A_whole), "second build silently integrated the region term over the whole domain"


# ==========================================================================
# from_regions geometry parts (interior_<name> tag) restrict the same as a domain.tag predicate
# ==========================================================================
def test_from_regions_per_region_conductivity_restricts():
    """``from_regions`` registers a geometry part's interior under the tag ``interior_<name>`` while the
    part is keyed *bare* in ``_source_regions``. ``_region_and_support`` must map ``interior_<name>`` back
    to the bare region so per-region terms restrict to that part.

    Regression: previously the ``interior_<name>`` tag matched neither ``_source_regions`` (bare keys) nor
    ``_tag_predicates`` (``domain.tag`` only), so the term fell through to whole-domain and every part's
    conductivity was integrated over the entire mesh -- the stiffness silently collapsed to
    ``(sum_p k_p) * K`` and per-material properties had no effect. Two-region series conduction across a
    vertical interface has interface temperature ``kL / (kL + kR)``; the buggy whole-domain assembly gives
    ``0.5`` for every ratio (the scalar ``kL + kR`` cancels)."""
    from shapely.geometry import box

    d = jno.domain.csg.from_regions({"L": box(0, 0, 0.5, 1), "R": box(0.5, 0, 1, 1)}, mesh_size=0.08, time=None)
    pts = np.asarray(d.mesh.points)[:, :2]
    u, v = d.fem_symbols()
    xl, yl, _ = d.variable("interior_L", split=True)
    xr, yr, _ = d.variable("interior_R", split=True)
    ul, vl = u.bind(x=xl, y=yl), v.bind(x=xl, y=yl)
    ur, vr = u.bind(x=xr, y=yr), v.bind(x=xr, y=yr)
    d.tag("xlo", lambda x, y: x < 1e-9)
    d.tag("xhi", lambda x, y: x > 1 - 1e-9)
    xlo, ylo, _ = d.variable("xlo", split=True)
    xhi, yhi, _ = d.variable("xhi", split=True)
    mid = np.abs(pts[:, 0] - 0.5) < 1e-9
    for kL, kR in [(1.0, 100.0), (100.0, 1.0), (1.0, 10.0)]:
        fem = jno.fem(
            [kL * (ul.x * vl.x + ul.y * vl.y), kR * (ur.x * vr.x + ur.y * vr.y), u(xlo, ylo) - 1.0, u(xhi, yhi) - 0.0]
        )
        got = float(_solve(fem)[mid].mean())
        exact = kL / (kL + kR)
        assert abs(got - exact) < 0.03, (
            f"per-region series interface {got:.3f} != kL/(kL+kR)={exact:.3f} (kL={kL}, kR={kR})"
        )


def test_from_regions_enclosed_part_load_integrates_over_its_cells():
    """A volume LOAD/source over a *fully enclosed* ``from_regions`` part (e.g. a heater island inside a
    surrounding medium) must integrate over that part's cells -- ``sum(b) ~ area``.

    Regression: ``from_regions`` also registers an enclosed part's ``interior_<name>`` tag in
    ``_boundary_regions`` (its mesh boundary is a closed internal interface), so ``_region_and_support``
    misread the volume term as a *boundary* term -- which has no boundary face, so the load silently
    assembled to **zero** (and an all-sub-region system raised "no trial fields"). The interior sub-region
    interpretation must take precedence over the boundary-region collision. The surrounding part's load
    (which touches the domain boundary) was unaffected, so this is specifically the enclosed-part case."""
    from shapely.geometry import box

    inner = box(0.3, 0.3, 0.7, 0.7)  # fully enclosed island
    outer = box(0.0, 0.0, 1.0, 1.0).difference(inner)
    d = jno.domain.csg.from_regions({"inner": inner, "outer": outer}, mesh_size=0.06, time=None)
    u, v = d.fem_symbols()
    xi, yi, _ = d.variable("interior_inner", split=True)
    xo, yo, _ = d.variable("interior_outer", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
    uo, vo = u.bind(x=xo, y=yo), v.bind(x=xo, y=yo)
    # stiffness over both parts (trial everywhere) + a unit load over the ENCLOSED part
    fem = jno.fem([ui.x * vi.x + ui.y * vi.y, uo.x * vo.x + uo.y * vo.y, -1.0 * vi, u(xb, yb) - 0.0])
    area = float(np.asarray(fem.b).sum())
    assert abs(area - 0.16) < 5e-3, f"enclosed-part load should integrate to its area (0.16), got {area:.4f}"


def test_from_regions_multi_region_residual_is_rejected():
    """A single residual that spans two ``from_regions`` parts must raise (the same single-region guard as
    for ``domain.tag`` regions) -- proves the parts are recognized as distinct regions, not silently fused
    into one whole-domain term."""
    from shapely.geometry import box

    d = jno.domain.csg.from_regions({"L": box(0, 0, 0.5, 1), "R": box(0.5, 0, 1, 1)}, mesh_size=0.15, time=None)
    u, v = d.fem_symbols()
    xl, yl, _ = d.variable("interior_L", split=True)
    xr, yr, _ = d.variable("interior_R", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ul, vl = u.bind(x=xl, y=yl), v.bind(x=xl, y=yl)
    ur, vr = u.bind(x=xr, y=yr), v.bind(x=xr, y=yr)
    with pytest.raises(ValueError, match="multiple regions|single region"):
        jno.fem([ul.x * vl.x + ul.y * vl.y + ur.x * vr.x + ur.y * vr.y, u(xb, yb) - 0.0])


# ==========================================================================
# domain.by_region: write a multi-region material as ONE equation
# ==========================================================================
def _two_region():
    from shapely.geometry import box

    d = jno.domain.csg.from_regions({"L": box(0, 0, 0.5, 1), "R": box(0.5, 0, 1, 1)}, mesh_size=0.08, time=None)
    u, v = d.fem_symbols()
    xi, yi, _ = d.variable("interior", split=True)
    xl, yl, _ = d.variable("interior_L", split=True)
    xr, yr, _ = d.variable("interior_R", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    return d, u, v, (xi, yi), (xl, yl), (xr, yr), (xb, yb)


def test_by_region_stiffness_matches_per_region_loop():
    """``k = d._by_region({L: kL, R: kR})`` used in ONE whole-``interior`` term assembles the identical
    matrix to the per-region loop (two region-bound terms). This is the whole point: one equation, not
    one term per region."""
    d, u, v, (xi, yi), (xl, yl), (xr, yr), (xb, yb) = _two_region()
    ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
    ul, vl = u.bind(x=xl, y=yl), v.bind(x=xl, y=yl)
    ur, vr = u.bind(x=xr, y=yr), v.bind(x=xr, y=yr)
    k = d._by_region({"L": 3.0, "R": 7.0})
    one_eq = np.asarray(jno.fem([k * (ui.x * vi.x + ui.y * vi.y), u(xb, yb) - 0.0]).A)
    loop = np.asarray(jno.fem([3.0 * (ul.x * vl.x + ul.y * vl.y), 7.0 * (ur.x * vr.x + ur.y * vr.y), u(xb, yb) - 0.0]).A)
    assert np.allclose(one_eq, loop), "by_region stiffness must equal the per-region loop matrix"


def test_by_region_load_and_default():
    """A source ``d._by_region({L: q}, default=d0)`` integrates ``q`` over L and ``d0`` over the unlisted R
    -- matching the explicit two-term loop; ``default=0`` (or absent regions) just contributes nothing."""
    d, u, v, (xi, yi), (xl, yl), (xr, yr), (xb, yb) = _two_region()
    ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
    vl = v.bind(x=xl, y=yl)
    vr = v.bind(x=xr, y=yr)
    stiff = ui.x * vi.x + ui.y * vi.y
    b0 = np.asarray(jno.fem([stiff, -d._by_region({"L": 2.0}, default=0.0) * vi, u(xb, yb) - 0.0]).b)
    b0_loop = np.asarray(jno.fem([stiff, -2.0 * vl, u(xb, yb) - 0.0]).b)
    assert np.allclose(b0, b0_loop), "by_region load with default=0 must equal the single-region loop load"
    bd = np.asarray(jno.fem([stiff, -d._by_region({"L": 2.0}, default=5.0) * vi, u(xb, yb) - 0.0]).b)
    bd_loop = np.asarray(jno.fem([stiff, -2.0 * vl, -5.0 * vr, u(xb, yb) - 0.0]).b)
    assert np.allclose(bd, bd_loop), "nonzero default must fill the unlisted region"


def test_by_region_trainable_value_recovers():
    """A ``by_region`` value may be a trainable ``jno.np.parameter`` -- fit a per-region conductivity from
    data through ``crux`` (the SciML payoff: one equation, per-material unknowns)."""
    import optax

    d, u, v, (xi, yi), (xl, yl), (xr, yr), (xb, yb) = _two_region()
    ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
    f = 5.0 * (xi * (1 - xi) + yi * (1 - yi))
    truth = jno.fem([d._by_region({"L": 4.0, "R": 1.0}) * (ui.x * vi.x + ui.y * vi.y) - f * vi, u(xb, yb) - 0.0]).solve()

    kL = jno.np.parameter((1,), name="kL", key=jax.random.PRNGKey(0))
    kL.initialize(jax.nn.initializers.constant(1.0))
    fem = jno.fem([d._by_region({"L": kL, "R": 1.0}) * (ui.x * vi.x + ui.y * vi.y) - f * vi, u(xb, yb) - 0.0])
    crux = jno.core([(fem.solve() - truth).mse], domain=d)
    kL.optimizer(optax.adam(3e-1))
    crux.solve(250)
    rec = float(np.asarray(crux.eval([kL])).reshape(-1)[0])
    assert abs(rec - 4.0) < 0.3, f"trainable by_region value should recover kL=4.0 (got {rec:.3f})"


def test_by_region_unknown_region_raises():
    """A region name that is neither a geometry part nor a ``domain.tag`` is a clear error (typo guard)."""
    d, *_ = _two_region()
    with pytest.raises(ValueError, match="unknown region"):
        d._by_region({"L": 1.0, "nope": 2.0})


# ==========================================================================
# composes with every solve form
# ==========================================================================
def test_region_in_nonlinear_form():
    """A nonlinear reaction ``u^3`` confined to the sub-region matches the jno.fn-indicator form."""
    d, u, phi, (xi, yi), (xb, yb), (ui, vi), (ud, vd) = _disk_setup(mesh_size=0.08)
    ind = _indicator(xi, yi)

    def nl(fem):
        return np.asarray(newton_krylov(lambda w: fem.residual(w), np.full(fem.dofs, 0.1)))

    reg = nl(jno.fem([ui.x * vi.x + ui.y * vi.y, (ud**3) * vd, -1.0 * vi, u(xb, yb) - 0.0]))
    ref = nl(jno.fem([ui.x * vi.x + ui.y * vi.y, ind * (ui**3) * vi, -1.0 * vi, u(xb, yb) - 0.0]))
    assert np.max(np.abs(reg - ref)) < 1e-6


def test_region_in_multifield_form():
    """A sub-region term in one block of a coupled (multi-field) system matches the indicator ref."""
    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=0.08)
    d.tag("disk", _DISK)
    a, qa = d.fem_symbols(names=("a", "qa"))
    b, qb = d.fem_symbols(names=("b", "qb"))
    xi, yi, _ = d.variable("interior", split=True)
    xd, yd, _ = d.variable("disk", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ai, qai = a.bind(x=xi, y=yi), qa.bind(x=xi, y=yi)
    bi, qbi = b.bind(x=xi, y=yi), qb.bind(x=xi, y=yi)
    ad, qad = a.bind(x=xd, y=yd), qa.bind(x=xd, y=yd)
    ind = _indicator(xi, yi)
    coupling = lambda A, qA, B, qB: [B.x * qB.x + B.y * qB.y, A * qB + B * qA, -1.0 * qA - 1.0 * qB]  # noqa: E731
    reg = jno.fem(
        [
            ai.x * qai.x + ai.y * qai.y,
            5.0 * (ad.x * qad.x + ad.y * qad.y),
            *coupling(ai, qai, bi, qbi),
            a(xb, yb) - 0.0,
            b(xb, yb) - 0.0,
        ]
    )
    ref = jno.fem(
        [(1.0 + 5.0 * ind) * (ai.x * qai.x + ai.y * qai.y), *coupling(ai, qai, bi, qbi), a(xb, yb) - 0.0, b(xb, yb) - 0.0]
    )
    assert np.max(np.abs(_solve(reg) - _solve(ref))) < 5e-3


def test_region_in_transient_form():
    """A sub-region stiffness on a transient diffusion matches the jno.fn-indicator trajectory."""
    from jno.utils.solver.backend_blocks import _default_transient_integrate

    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=0.1, time=(0.0, 0.05, 6))
    d.tag("disk", _DISK)
    u, phi = d.fem_symbols()
    xi, yi, ti = d.variable("interior", split=True)
    xd, yd, td = d.variable("disk", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    xi0, yi0, _ = d.variable("initial", split=True)
    ui, vi = u.bind(x=xi, y=yi, t=ti), phi.bind(x=xi, y=yi, t=ti)
    ud, vd = u.bind(x=xd, y=yd, t=td), phi.bind(x=xd, y=yd, t=td)
    ind = _indicator(xi, yi)
    ts = jnp.linspace(0.0, 0.05, 6)
    reg = jno.fem(
        [ui.t * vi + ui.x * vi.x + ui.y * vi.y, 5.0 * (ud.x * vd.x + ud.y * vd.y), u(xb, yb) - 0.0, u(xi0, yi0) - 1.0]
    )
    ref = jno.fem([ui.t * vi + (1.0 + 5.0 * ind) * (ui.x * vi.x + ui.y * vi.y), u(xb, yb) - 0.0, u(xi0, yi0) - 1.0])
    tr = np.asarray(_default_transient_integrate(reg.operator, {}, ts))
    tf = np.asarray(_default_transient_integrate(ref.operator, {}, ts))
    assert np.max(np.abs(tr - tf)) < 5e-2


def test_region_in_3d():
    """Per-region integration works in 3D (centroid-in-predicate over tetrahedra)."""
    d = jno.shape.box(0, 0, 0, 1, 1, 1, size=0.18).domain()
    assert d.dimension == 3
    ball = lambda x, y, z: (x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2 < 0.25**2  # noqa: E731
    d.tag("ball", ball)
    u, phi = d.fem_symbols()
    xi, yi, zi, _ = d.variable("interior", split=True)
    xb, yb, zb, _ = d.variable("boundary", split=True)
    xB, yB, zB, _ = d.variable("ball", split=True)
    ui, vi = u.bind(x=xi, y=yi, z=zi), phi.bind(x=xi, y=yi, z=zi)
    uB, vB = u.bind(x=xB, y=yB, z=zB), phi.bind(x=xB, y=yB, z=zB)
    ind = jno.fn(lambda x, y, z: jnp.where(ball(x, y, z), 1.0, 0.0), [xi, yi, zi])
    reg = jno.fem(
        [
            ui.x * vi.x + ui.y * vi.y + ui.z * vi.z,
            7.0 * (uB.x * vB.x + uB.y * vB.y + uB.z * vB.z),
            -1.0 * vi,
            u(xb, yb, zb) - 0.0,
        ]
    )
    ref = jno.fem([(1.0 + 7.0 * ind) * (ui.x * vi.x + ui.y * vi.y + ui.z * vi.z), -1.0 * vi, u(xb, yb, zb) - 0.0])
    assert np.max(np.abs(_solve(reg) - _solve(ref))) < 5e-3


# ==========================================================================
# train a parameter on a sub-region (the SciML payoff)
# ==========================================================================
def test_scalar_parameter_trained_on_subregion_recovers():
    """A scalar conductivity unknown that multiplies a *sub-region* stiffness is recovered from data
    through ``crux`` -- i.e. you can fit a per-material property on its own subdomain."""
    import optax

    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=0.1)
    d.tag("disk", _DISK)
    u, phi = d.fem_symbols()
    xi, yi, _ = d.variable("interior", split=True)
    xd, yd, _ = d.variable("disk", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ui, vi = u.bind(x=xi, y=yi), phi.bind(x=xi, y=yi)
    ud, vd = u.bind(x=xd, y=yd), phi.bind(x=xd, y=yd)
    f = 2.0 * (xi * (1 - xi) + yi * (1 - yi))

    truth = jno.fem([ui.x * vi.x + ui.y * vi.y, 4.0 * (ud.x * vd.x + ud.y * vd.y), -f * vi, u(xb, yb) - 0.0]).solve()

    k = jno.np.parameter((1,), name="kd", key=jax.random.PRNGKey(0))
    k.initialize(jax.nn.initializers.constant(0.5))
    fem = jno.fem([ui.x * vi.x + ui.y * vi.y, k * (ud.x * vd.x + ud.y * vd.y), -f * vi, u(xb, yb) - 0.0])

    crux = jno.core([(fem.solve() - truth).mse], domain=d)
    k.optimizer(optax.adam(3e-1))
    crux.solve(250)
    rec = float(np.asarray(crux.eval([k])).reshape(-1)[0])
    assert abs(rec - 4.0) < 0.3, f"sub-region conductivity should train toward 4.0 (got {rec:.3f})"


# ==========================================================================
# second order in time: one inertia + stiffness term per material
# ==========================================================================
def _two_material_wave():
    """A unit square split at x = 1/2 into regions ``a`` and ``b`` along cell edges, so a cell's region (its
    centroid) and a coordinate indicator at its quadrature points agree EXACTLY -- the oracle is then exact."""
    d = (
        jno.shape.regions(a=jno.shape.rect(0, 0, 0.5, 1), b=jno.shape.rect(0.5, 0, 1, 1))
        .sized(0.125)
        .domain(time=(0.0, 0.5, 11))
    )
    u, v = d.fem_symbols()

    def bound(tag):
        x, y, t = d.variable(tag, split=True)
        return (x, y), u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t)

    (xi, yi), Ui, Vi = bound("interior")
    _, Ua, Va = bound("a")
    _, Ub, Vb = bound("b")
    xb, yb, _ = d.variable("boundary", split=True)
    x0, y0, t0 = d.variable("initial", split=True)
    rest = [
        u(xb, yb) - 0.0,
        u(x0, y0) - jno.np.sin(np.pi * x0) * jno.np.sin(np.pi * y0),
        u.bind(x=x0, y=y0, t=t0).t - 0.0,
    ]
    ind = jno.fn(lambda x, y: jnp.where(x > 0.5, 1.0, 0.0), [xi, yi])
    return (Ui, Vi), (Ua, Va), (Ub, Vb), ind, rest


def _march(fem):
    # direct per-step solves: the default iterative one stops at its tolerance (~1e-9 here), and two forms
    # with a different operator nnz layout stop at different iterates
    if fem.is_linear:
        traj = fem.solve(linear=jno.solve.lu())
    else:
        traj = fem.solve(nonlinear=jno.solve.newton(rtol=1e-13, atol=1e-13, direct=True))
    return np.asarray(traj.eval() if hasattr(traj, "eval") else traj)


def _k(U, V):
    return U.x * V.x + U.y * V.y


@pytest.mark.parametrize(
    "case",
    [
        "inertia and stiffness per region",
        "inertia per region, one stiffness",
        "stiffness per region, one inertia",
        "nonlinear stiffness on one region",
    ],
)
def test_second_order_in_time_region_terms_match_the_indicator_form(case):
    """Two materials in one elastodynamic-type form, one ``rho u.tt v + k grad u . grad v`` term per region,
    against the same form with a coordinate-indicator coefficient. Exact (to round-off): the region mask
    must reach the inertia (M2) and the stiffness (K) split of each term, not one of them for both."""
    (Ui, Vi), (Ua, Va), (Ub, Vb), ind, rest = _two_material_wave()
    ra, rb, ka, kb = 1.0, 3.0, 1.0, 5.0
    rho, kk = ra + (rb - ra) * ind, ka + (kb - ka) * ind
    if case == "inertia and stiffness per region":
        reg = [ra * Ua.tt * Va + ka * _k(Ua, Va), rb * Ub.tt * Vb + kb * _k(Ub, Vb)]
        ref = [rho * Ui.tt * Vi + kk * _k(Ui, Vi)]
    elif case == "inertia per region, one stiffness":
        reg = [ra * Ua.tt * Va, rb * Ub.tt * Vb, ka * _k(Ui, Vi)]
        ref = [rho * Ui.tt * Vi + ka * _k(Ui, Vi)]
    elif case == "stiffness per region, one inertia":
        reg = [ra * Ui.tt * Vi + ka * _k(Ui, Vi), (kb - ka) * _k(Ub, Vb)]
        ref = [ra * Ui.tt * Vi + kk * _k(Ui, Vi)]
    else:
        reg = [ra * Ui.tt * Vi + ka * _k(Ui, Vi), 4.0 * Ub**3 * Vb]
        ref = [ra * Ui.tt * Vi + ka * _k(Ui, Vi) + 4.0 * ind * Ui**3 * Vi]
    a, r = _march(jno.fem(reg + rest)), _march(jno.fem(ref + rest))
    uniform = _march(jno.fem([ra * Ui.tt * Vi + ka * _k(Ui, Vi)] + rest))
    assert np.abs(r - uniform).max() > 1e-2  # the second material is felt: a vacuous match would also pass
    np.testing.assert_allclose(a, r, rtol=0, atol=1e-10 * np.abs(r).max())


# ==========================================================================
# per-region integration on the NON-NODAL (N1E) path
#
# The non-nodal assembler never threaded the per-cell region mask, so any per-region term on an
# N1E/RT form hit `fem_utils`' loud NotImplementedError. That blocked the natural way to write a
# multi-material vector-Maxwell cell (a-Si pillar / substrate / air, each with its own eps) on one
# conforming mesh.
# ==========================================================================
def _n1e_nested_box(mesh_size=0.16):
    """Three STRICTLY INTERIOR nested regions on a tet mesh. Interior matters: a region that touches the
    outer boundary also registers as a boundary region, and the shared classifier then reads a volume term
    on it as a (face-less) surface term -- a pre-existing property of `jno.fem`, unrelated to N1E."""
    c0 = (0.5, 0.5, 0.5)
    r2 = lambda x, y, z: (x - c0[0]) ** 2 + (y - c0[1]) ** 2 + (z - c0[2]) ** 2  # noqa: E731
    d = jno.shape.box(0, 0, 0, 1, 1, 1, size=mesh_size).domain()
    d.tag("core", lambda x, y, z: r2(x, y, z) < 0.22**2)
    d.tag("shell", lambda x, y, z: (r2(x, y, z) >= 0.22**2) & (r2(x, y, z) < 0.36**2))
    d.tag("both", lambda x, y, z: r2(x, y, z) < 0.36**2)
    u, v = d.fem_symbols(value_shape=(3,), names=("u", "v"), space="N1E")
    xi, yi, zi, _ = d.variable("interior", split=True)
    b = lambda s, nm: s.bind(**dict(zip("xyz", d.variable(nm, split=True)[:3])))  # noqa: E731
    return (
        (u.bind(x=xi, y=yi, z=zi), v.bind(x=xi, y=yi, z=zi)),
        {nm: (b(u, nm), b(v, nm)) for nm in ("core", "shell", "both")},
        (u.vector.curl(xi, yi, zi), v.vector.curl(xi, yi, zi)),
    )


def _dense_A(fem):
    A = fem.A
    return np.asarray(jnp.asarray(A.todense() if hasattr(A, "todense") else A))


def test_per_region_n1e_assembles_and_restricts():
    """It assembles at all -- this used to raise `NotImplementedError` from `fem_utils` because the
    non-nodal assembler never threaded the per-cell mask -- and the restriction genuinely bites."""
    inner3 = jno.np.inner
    (ui, vi), reg, (cu, cv) = _n1e_nested_box()
    uc, vc = reg["core"]
    whole = _dense_A(jno.fem([inner3(cu, cv), 1.0 * inner3(ui, vi)]))
    cored = _dense_A(jno.fem([inner3(cu, cv), 1.0 * inner3(ui, vi), 10.0 * inner3(uc, vc)]))
    assert np.all(np.isfinite(cored))
    assert np.max(np.abs(cored - whole)) > 1e-3, "per-region coefficient had no effect (mask not applied)"


def test_per_region_n1e_nested_regions_are_exactly_additive():
    """Exactness: `core` and `shell` partition `both` cell-for-cell, so the restricted MASS operators must
    add to the `both` one entry for entry -- not merely approximately. That pins the mask to exactly the
    right cells, not just to *some* cells. Assemble the shared curl-curl reference first and subtract it,
    so what is compared is purely the region-restricted part."""
    inner3 = jno.np.inner
    c0 = (0.5, 0.5, 0.5)
    r2 = lambda x, y, z: (x - c0[0]) ** 2 + (y - c0[1]) ** 2 + (z - c0[2]) ** 2  # noqa: E731
    d = jno.shape.box(0, 0, 0, 1, 1, 1, size=0.16).domain()
    d.tag("core", lambda x, y, z: r2(x, y, z) < 0.22**2)
    d.tag("shell", lambda x, y, z: (r2(x, y, z) >= 0.22**2) & (r2(x, y, z) < 0.36**2))
    d.tag("both", lambda x, y, z: r2(x, y, z) < 0.36**2)
    u, v = d.fem_symbols(value_shape=(3,), names=("u", "v"), space="N1E")
    xi, yi, zi, _ = d.variable("interior", split=True)
    cu, cv = u.vector.curl(xi, yi, zi), v.vector.curl(xi, yi, zi)

    K = _dense_A(jno.fem([inner3(cu, cv)]))  # the shared whole-domain reference
    M = {}
    for nm in ("core", "shell", "both"):
        c = d.variable(nm, split=True)
        ur, vr = u.bind(x=c[0], y=c[1], z=c[2]), v.bind(x=c[0], y=c[1], z=c[2])
        M[nm] = _dense_A(jno.fem([inner3(cu, cv), 1.0 * inner3(ur, vr)])) - K

    assert np.max(np.abs(M["both"])) > 0.0, "the union region contributed nothing -- mask is empty"
    np.testing.assert_allclose(M["core"] + M["shell"], M["both"], atol=1e-10)


def test_an_integral_of_a_region_attached_coefficient_integrates_by_region():
    """``fem.eval`` of a test-free integrand that reads an ``.attach``-ed coefficient restricts each
    region's value to its own cells, as the weak form does. The functional used to reach the
    per-region integrand with no masks and raise. Oracles: the area-weighted constant, and the same
    integral of ``k u`` with ``k`` written as a coordinate function (the mesh conforms at x = 0.4)."""
    R = jno.shape.rect
    d = (R(0, 0, 0.4, 1).name("a").attach(k=3.0) + R(0, 0, 1, 1).name("b").attach(k=1.0)).sized(0.2).domain()
    u, v = d.fem_symbols(names=("u", "v"))
    xi, yi = d.variable("interior", split=True)[:2]
    ub, vb = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
    fem = jno.fem([d.k * (ub.x * vb.x + ub.y * vb.y) - vb, u(*d.variable("boundary", split=True)[:2]) - 0.0])
    sol = np.asarray(fem.solve()).reshape(-1)
    assert float(np.asarray(fem.eval(d.k + 0.0 * ub, sol)).reshape(-1)[0]) == pytest.approx(3 * 0.4 + 1 * 0.6, rel=1e-12)
    k_fn = jno.fn(lambda x, y: jnp.where(x < 0.4, 3.0, 1.0), [xi, yi])
    by_region = float(np.asarray(fem.eval(d.k * ub, sol)).reshape(-1)[0])
    assert abs(by_region) > 1e-3
    assert by_region == pytest.approx(float(np.asarray(fem.eval(k_fn * ub, sol)).reshape(-1)[0]), rel=1e-12)
