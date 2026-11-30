"""Comprehensive tests for adaptive resampling strategies and solve() integration."""

from __future__ import annotations

from types import SimpleNamespace

import foundax
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jno
import jno.jnp_ops as jnn
from jno import LearningRateSchedule as lrs
from jno import sampler
from jno.utils.adaptive.resampling import (
    CR3,
    HA,
    R3,
    RAD,
    RARD,
    PINNFluence,
    RandomResampling,
    ResamplingStrategy,
)


def _points_1d(n: int = 24) -> jnp.ndarray:
    return jnp.linspace(0.0, 1.0, n).reshape(n, 1)


def _points_xt(n: int = 24) -> jnp.ndarray:
    x = jnp.linspace(0.0, 1.0, n)
    t = jnp.linspace(0.0, 1.0, n)
    return jnp.stack([x, t], axis=1)


def _residuals(n: int = 24) -> jnp.ndarray:
    return jnp.linspace(0.01, 1.0, n)


def _domain_stub(points: jnp.ndarray, tag: str = "interior"):
    """Minimal domain stub exposing the draw_candidates() interface."""

    class _Stub:
        def draw_candidates(self, t):
            return (np.asarray(points), None) if t == tag else (None, None)

    return _Stub()


class CountingStrategy(ResamplingStrategy):
    """Test strategy used to verify solve() integration paths."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.call_count = 0

    def resample(self, points, residuals, domain, tag, epoch, rng_key, candidates=None):
        self.call_count += 1
        return points


def _build_solver(strategy: ResamplingStrategy, *, time: tuple[float, float, int] | None = None):
    if time is None:
        domain = 1 * jno.domain(constructor=jno.domain.line(mesh_size=0.05))
    else:
        domain = 1 * jno.domain(constructor=jno.domain.line(mesh_size=0.05), time=time)

    x, *_ = domain.variable(
        "interior",
        sample=(64, None),
        resampling_strategy=strategy,
    )

    key = jax.random.PRNGKey(0)
    u_net = jnn.nn.wrap(foundax.mlp(1, hidden_dims=16, num_layers=2, key=key))
    u = u_net(x) * x * (1.0 - x)
    pde = jnn.laplacian(u, [x]) - jnn.sin(jnn.pi * x)

    # Keep this pointwise (not .mse) so solve()'s resampling pipeline can
    # consume per-point residual geometry.
    solver = jno.core([pde])
    u_net.optimizer(optax.adam).scale(lrs.constant(1e-3))
    return solver, domain


def _build_solver_nd(
    strategy: ResamplingStrategy,
    *,
    spatial_dim: int,
    time: tuple[float, float, int] | None = None,
):
    if spatial_dim == 2:
        shape = jno.shape.rect(0, 0, 1, 1, size=0.2)
    elif spatial_dim == 3:
        shape = jno.shape.box(0, 0, 0, 1, 1, 1, size=0.6)
    else:
        raise ValueError("spatial_dim must be 2 or 3")

    if time is None:
        domain = 1 * shape.domain()
    else:
        domain = 1 * shape.domain(time=time)

    vars_all = domain.variable(
        "interior",
        sample=(48, None),
        resampling_strategy=strategy,
    )
    coords = vars_all[:spatial_dim]

    key = jax.random.PRNGKey(7)
    u_net = jnn.nn.wrap(foundax.mlp(spatial_dim, hidden_dims=16, num_layers=2, key=key))
    u = u_net(*coords)
    for c in coords:
        u = u * c * (1.0 - c)

    pde = jnn.laplacian(u, list(coords)) - jnn.sin(jnn.pi * coords[0])
    solver = jno.core([pde])
    u_net.optimizer(optax.adam).scale(lrs.constant(1e-3))
    return solver, domain


def test_sampler_factory_types():
    assert isinstance(sampler.random(), RandomResampling)
    assert isinstance(sampler.rad(), RAD)
    assert isinstance(sampler.rard(), RARD)
    assert isinstance(sampler.ha(), HA)
    assert isinstance(sampler.cr3(), CR3)
    assert isinstance(sampler.pinnfluence(), PINNFluence)


def test_sampler_factory_has_r3():
    assert isinstance(sampler.r3(), R3)


def test_base_should_resample_cadence_and_start_epoch():
    s = RandomResampling(resample_every=3, resample_fraction=0.2, start_epoch=5)

    # Before start_epoch -> never resamples.
    assert s.should_resample(0) is False
    assert s.should_resample(4) is False

    # At start_epoch -> due.
    assert s.should_resample(5) is True
    s.update_epoch(5)

    # Next due only after 3 epochs.
    assert s.should_resample(6) is False
    assert s.should_resample(7) is False
    assert s.should_resample(8) is True


@pytest.mark.parametrize(
    "strategy, points",
    [
        (
            RandomResampling(resample_every=1, resample_fraction=0.25, start_epoch=0),
            _points_1d(),
        ),
        (
            RAD(resample_every=1, resample_fraction=0.25, start_epoch=0, k=3),
            _points_1d(),
        ),
        (
            RARD(resample_every=1, resample_fraction=0.25, start_epoch=0, power=2.0),
            _points_1d(),
        ),
        (HA(resample_every=1, resample_fraction=0.5, start_epoch=0), _points_1d()),
        (R3(resample_every=1, resample_fraction=0.5, start_epoch=0), _points_1d()),
        (CR3(resample_every=1, resample_fraction=0.5, start_epoch=0), _points_xt()),
        (
            PINNFluence(
                resample_every=1,
                resample_fraction=0.25,
                start_epoch=0,
                candidate_factor=2.0,
            ),
            _points_1d(),
        ),
    ],
)
def test_strategy_resample_preserves_shape_and_finite_values(strategy, points):
    n = points.shape[0]
    residuals = _residuals(n)
    domain = _domain_stub(points, tag="interior")

    out = strategy.resample(points, residuals, domain, "interior", epoch=0, rng_key=jax.random.PRNGKey(0))

    assert out.shape == points.shape
    assert jnp.all(jnp.isfinite(out))


def test_strategy_residual_shape_mismatch_returns_input():
    points = _points_1d(16)
    wrong_residuals = _residuals(8)
    domain = _domain_stub(points)

    for strategy in [RAD(), RARD(), R3(), CR3(), PINNFluence()]:
        out = strategy.resample(
            points,
            wrong_residuals,
            domain,
            "interior",
            epoch=0,
            rng_key=jax.random.PRNGKey(0),
        )
        assert jnp.array_equal(out, points)


def test_random_resampling_without_candidates_returns_input():
    points = _points_1d(16)
    residuals = _residuals(16)
    domain = SimpleNamespace()  # no draw_candidates

    s = RandomResampling(resample_every=1, resample_fraction=0.5, start_epoch=0)
    out = s.resample(points, residuals, domain, "interior", epoch=0, rng_key=jax.random.PRNGKey(0))
    assert jnp.array_equal(out, points)


def test_cr3_updates_gamma_history_on_resample():
    points = _points_xt(20)
    residuals = _residuals(20)
    domain = _domain_stub(points)

    s = CR3(resample_every=1, resample_fraction=0.5, start_epoch=0, gamma0=-0.5)
    old_gamma = s.gamma
    _ = s.resample(points, residuals, domain, "interior", epoch=0, rng_key=jax.random.PRNGKey(0))

    assert len(s.gamma_history) == 1
    assert s.gamma != old_gamma


def test_ha_alternating_phase_counter_advances():
    points = _points_1d(20)
    residuals = _residuals(20)
    domain = _domain_stub(points)

    s = HA(
        resample_every=1,
        resample_fraction=0.5,
        start_epoch=0,
        alternate=True,
        random_first=True,
    )
    _ = s.resample(points, residuals, domain, "interior", epoch=0, rng_key=jax.random.PRNGKey(0))
    _ = s.resample(points, residuals, domain, "interior", epoch=1, rng_key=jax.random.PRNGKey(1))

    assert s._apply_count == 2


@pytest.mark.integration
def test_solve_invokes_resampling_strategy_each_epoch():
    strategy = CountingStrategy(resample_every=1, resample_fraction=0.5, start_epoch=0)
    solver, _ = _build_solver(strategy)

    stats = solver.solve(epochs=3)

    assert strategy.call_count > 0
    assert strategy._last_resample_epoch == 2
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])


@pytest.mark.integration
def test_solve_resampling_with_offload_data():
    strategy = CountingStrategy(resample_every=1, resample_fraction=0.5, start_epoch=0)
    solver, _ = _build_solver(strategy)

    stats = solver.solve(epochs=4, offload_data=True, points=16)

    assert strategy.call_count > 0
    assert strategy._last_resample_epoch == 3
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])


@pytest.mark.integration
def test_time_dependent_resampling_fires_for_1d_domain():
    strategy = CountingStrategy(resample_every=1, resample_fraction=0.5, start_epoch=0)
    solver, domain = _build_solver(strategy, time=(0.0, 1.0, 3))

    stats = solver.solve(epochs=2)

    assert strategy.call_count > 0
    assert strategy._last_resample_epoch == 1
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])

    # Spatial coordinates must be identical across all T timesteps after resampling.
    ctx = domain.context.get("interior")
    if ctx is not None and ctx.ndim == 4:
        T = ctx.shape[1]
        for t in range(1, T):
            assert np.allclose(ctx[:, 0, :, :], ctx[:, t, :, :], atol=1e-6)


@pytest.mark.integration
def test_unmapped_resampling_tag_does_not_crash_training():
    strategy_used = CountingStrategy(resample_every=1, resample_fraction=0.5, start_epoch=0)
    strategy_unused = CountingStrategy(resample_every=1, resample_fraction=0.5, start_epoch=0)

    solver, domain = _build_solver(strategy_used)
    domain._resampling_strategies["unused_tag"] = strategy_unused

    stats = solver.solve(epochs=3)

    assert strategy_used.call_count > 0
    assert strategy_unused.call_count == 0
    assert strategy_unused._last_resample_epoch == -1
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])


@pytest.mark.integration
def test_solve_resampling_works_for_2d_steady_domain():
    strategy = CountingStrategy(resample_every=1, resample_fraction=0.3, start_epoch=0)
    solver, _ = _build_solver_nd(strategy, spatial_dim=2)

    stats = solver.solve(epochs=3)

    assert strategy.call_count > 0
    assert strategy._last_resample_epoch == 2
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])


@pytest.mark.integration
def test_solve_resampling_works_for_3d_steady_domain():
    strategy = CountingStrategy(resample_every=1, resample_fraction=0.3, start_epoch=0)
    solver, _ = _build_solver_nd(strategy, spatial_dim=3)

    stats = solver.solve(epochs=3)

    assert strategy.call_count > 0
    assert strategy._last_resample_epoch == 2
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])


@pytest.mark.integration
def test_time_dependent_2d_domain_resampling_fires():
    strategy = CountingStrategy(resample_every=1, resample_fraction=0.3, start_epoch=0)
    solver, domain = _build_solver_nd(strategy, spatial_dim=2, time=(0.0, 1.0, 3))

    stats = solver.solve(epochs=2)

    assert strategy.call_count > 0
    assert strategy._last_resample_epoch == 1
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])

    # Spatial coordinates identical across T.
    ctx = domain.context.get("interior")
    if ctx is not None and ctx.ndim == 4:
        T = ctx.shape[1]
        for t in range(1, T):
            assert np.allclose(ctx[:, 0, :, :], ctx[:, t, :, :], atol=1e-6)


def test_solve_resampling_works_with_adaptive_weight_wrapped_losses():
    """Resampling should work when constraints are ``w * loss.mse``.

    Adaptive weight balancers wrap the raw loss in a ``BinaryOp(*)`` which
    previously prevented ``_strip_reduction_for_resampling`` from reaching
    the inner ``.mse`` reduction to recover pointwise residuals.
    """
    strategy = CountingStrategy(resample_every=1, resample_fraction=0.3, start_epoch=0)

    domain = 1 * jno.domain(constructor=jno.domain.line(mesh_size=0.05))
    x, *_ = domain.variable(
        "interior",
        sample=(64, None),
        resampling_strategy=strategy,
    )

    key = jax.random.PRNGKey(0)
    u_net = jnn.nn.wrap(foundax.mlp(1, hidden_dims=16, num_layers=2, key=key))
    u = u_net(x) * x * (1.0 - x)

    pde = (jnn.laplacian(u, [x]) - jnn.sin(jnn.pi * x)).mse
    bcs = (u - 0).mse

    w0, w1 = jno.fn.adaptive.relobralo([pde, bcs])

    solver = jno.core([w0 * pde, w1 * bcs, w0.tracker(), w1.tracker()])
    u_net.optimizer(optax.adam).scale(lrs.constant(1e-3))

    stats = solver.solve(epochs=3)

    assert strategy.call_count > 0
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])


def test_merged_domain_draw_candidates_covers_both_subdomains():
    """draw_candidates on a merged domain should return points from both sub-domains."""
    d1 = 1 * jno.domain(constructor=jno.domain.line(mesh_size=0.05, x_range=(0.0, 0.5)))
    d2 = 1 * jno.domain(constructor=jno.domain.line(mesh_size=0.05, x_range=(0.5, 1.0)))

    # Sample interior from each so _mesh_pool is populated.
    d1.variable("interior", sample=(40, None))
    d2.variable("interior", sample=(40, None))

    # Measure individual pool sizes BEFORE merge (__add__ mutates d1 in-place).
    pool1_pre, _ = d1.draw_candidates("interior")
    pool2_pre, _ = d2.draw_candidates("interior")
    n1, n2 = len(pool1_pre), len(pool2_pre)

    merged = d1 + d2  # d1 is now the merged domain

    pts, _ = merged.draw_candidates("interior")
    assert pts is not None
    assert len(pts) >= n1 + n2


def test_domain_draw_candidates_returns_spatial_slice_for_time_dep():
    """For a time-dependent domain the candidate pool should be (N, D_spatial)."""
    domain = 1 * jno.domain(constructor=jno.domain.line(mesh_size=0.05), time=(0.0, 1.0, 4))
    domain.variable("interior", sample=(50, None))

    pts, nrm = domain.draw_candidates("interior")
    assert pts is not None
    # Spatial coordinates only — should be (N, D_spatial), not (T, N, D_spatial).
    assert pts.ndim == 2, f"Expected 2-D spatial slice, got shape {pts.shape}"
    # normals may or may not be present depending on domain type; shape must match pts.
    if nrm is not None:
        assert nrm.shape == pts.shape


def test_merged_domain_resampling_draws_from_union():
    """Resampling on a merged domain can select points from either sub-domain.

    Two line domains cover non-overlapping x intervals ([0, 0.4] and [0.6, 1.0]).
    After merging, draw_candidates returns a pool that spans both intervals.
    Replacing all working-set points via RandomResampling must yield points from
    the second interval — proving the full merged pool is used, not just the first
    sub-domain's nodes.
    """
    d1 = 1 * jno.domain(constructor=jno.domain.line(mesh_size=0.05, x_range=(0.0, 0.4)))
    d2 = 1 * jno.domain(constructor=jno.domain.line(mesh_size=0.05, x_range=(0.6, 1.0)))
    d1.variable("interior", sample=(20, None))
    d2.variable("interior", sample=(20, None))
    merged = d1 + d2

    pool, _ = merged.draw_candidates("interior")
    assert pool is not None
    assert np.any(pool[:, 0] <= 0.45), "pool should cover left interval"
    assert np.any(pool[:, 0] >= 0.55), "pool should cover right interval"

    # Batch 0 starts entirely in [0.1, 0.35] — the left sub-domain.
    batch0_pts = jnp.array(merged.context["interior"][0, 0])
    assert float(batch0_pts[:, 0].max()) < 0.45, "batch 0 should start in left interval"

    strategy = RandomResampling(resample_every=1, resample_fraction=1.0, start_epoch=0)
    new_pts = strategy.resample(
        batch0_pts,
        jnp.ones(batch0_pts.shape[0]),
        merged,
        "interior",
        epoch=0,
        rng_key=jax.random.PRNGKey(42),
        candidates=pool,
    )
    # With full replacement from a balanced pool covering both halves, at least one
    # point from [0.6, 1.0] must appear; P(failure) < 0.1% per seed.
    assert np.any(np.asarray(new_pts[:, 0]) >= 0.55), (
        "After full-fraction resampling from merged pool, points from the right "
        f"sub-domain must appear; got max x = {float(new_pts[:, 0].max()):.3f}"
    )


def test_polygon_draw_candidates_exceeds_sample_size():
    """PolygonDomain.draw_candidates returns more candidates than the working sample.

    For a unit-square domain with 50 interior points, draw_candidates should
    generate max(10*50, 1000) = 1000 candidates so resampling strategies have
    genuine exploration room.
    """
    pytest.importorskip("shapely")
    SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    dom = jno.domain.csg(SQUARE, name="sq")
    dom.variable("interior", sample=(50, None))

    pts, nrm = dom.draw_candidates("interior")

    assert pts is not None, "draw_candidates must return a point array"
    assert len(pts) > 50, f"candidate pool ({len(pts)}) must exceed sample size (50)"
    assert nrm is None, "interior tags carry no normals"


def test_polygon_draw_candidates_returns_fresh_points():
    """Consecutive calls to PolygonDomain.draw_candidates produce different samples.

    Each call samples the geometry afresh (not from a fixed cached set), so two
    independent calls are extremely unlikely to be identical.
    """
    pytest.importorskip("shapely")
    SQUARE = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    dom = jno.domain.csg(SQUARE, name="sq")
    dom.variable("interior", sample=(50, None))

    pts1, _ = dom.draw_candidates("interior")
    pts2, _ = dom.draw_candidates("interior")

    assert not np.allclose(pts1, pts2), (
        "Two consecutive draw_candidates calls returned identical arrays; "
        "the implementation should sample fresh points on each call."
    )


@pytest.mark.integration
def test_boundary_normals_updated_after_resample():
    """After resampling a boundary tag, n_{tag} normals stay consistent with new points.

    Samples the boundary with normals and attaches an RAD strategy to it.
    After solve(), the stored normals must:
      1. Have the same shape as the boundary-point array.
      2. All be unit vectors (‖n‖ ≈ 1.0), since they are recovered from the
         candidate pool where all normals are already normalised.
    """
    strategy = RAD(resample_every=1, resample_fraction=0.5, start_epoch=0, k=3)

    # mesh_size=0.1 → ~40 boundary nodes in pool, working set = 20 → 2× ratio.
    domain = 1 * jno.shape.rect(0, 0, 1, 1, size=0.1).domain()
    b_vars = domain.variable("boundary", sample=(20, None), normals=True, split=True, resampling_strategy=strategy)
    xb, yb = b_vars[0], b_vars[1]

    xi, yi = domain.variable("interior", sample=(40, None))[:2]

    key = jax.random.PRNGKey(0)
    u_net = jnn.nn.wrap(foundax.mlp(2, hidden_dims=8, num_layers=2, key=key))

    pde = jnn.laplacian(u_net(xi, yi), [xi, yi])
    bc = (u_net(xb, yb) - 0.0).mse

    solver = jno.core([pde, bc])
    u_net.optimizer(optax.adam).scale(lrs.constant(1e-3))
    solver.solve(epochs=3)

    pts = np.asarray(domain.context["boundary"])  # (B, T, N, 2)
    nrm = np.asarray(domain.context["n_boundary"])  # (B, T, N, 2)

    assert nrm.shape == pts.shape, f"Normal shape {nrm.shape} must match point shape {pts.shape}"
    magnitudes = np.linalg.norm(nrm.reshape(-1, 2), axis=-1)
    assert np.allclose(magnitudes, 1.0, atol=1e-4), (
        f"Normals must be unit vectors after resampling; magnitudes range {magnitudes.min():.6f} – {magnitudes.max():.6f}"
    )


# ---------------------------------------------------------------------------
# Physics-motivated resampling tests
# ---------------------------------------------------------------------------
# The Burgers benchmark provides a ground truth for WHERE points should move:
# the steep spatial gradient near x=0 is the hardest region to satisfy,
# so residual-based strategies should migrate interior points there.
#
# Two levels of testing:
#   1. Oracle tests (no training): synthetic Gaussian residuals peaked at a
#      known location verify the concentration mechanism in isolation.
#   2. Integration test: a real Burgers solve confirms the mechanism fires
#      during training and points end up near the expected region.
# ---------------------------------------------------------------------------

_BURGERS_NU = 0.01 / np.pi  # classical PINN benchmark value


def _make_burgers_domain(strategy=None, mesh_size=0.15, n_sample=60):
    """Rectangle [-1,1] × [0,1]; x is spatial, y acts as time."""
    domain = 1 * jno.shape.rect(-1.0, 0.0, 1.0, 1.0, size=mesh_size).domain()
    if strategy is not None:
        domain.variable("interior", sample=(n_sample, None), resampling_strategy=strategy)
    else:
        domain.variable("interior", sample=(n_sample, None))
    return domain


@pytest.mark.parametrize(
    "strategy",
    [
        pytest.param(
            RAD(resample_every=1, resample_fraction=0.2, start_epoch=0, k=5),
            id="rad",
        ),
        pytest.param(
            RARD(resample_every=1, resample_fraction=0.2, start_epoch=0, power=2.0),
            id="rard",
        ),
    ],
)
def test_oracle_residuals_concentrate_points_toward_burgers_shock(strategy):
    """RAD/RARD should concentrate points at a known high-residual strip.

    Uses Gaussian oracle residuals peaked at x=0 — the location where the
    Burgers solution develops its steepest gradient — to verify the
    concentration mechanism in isolation without any neural-network training.
    """
    domain = _make_burgers_domain()
    pts = jnp.array(np.asarray(domain.context["interior"])[0, 0])  # (N, 2)
    cand_pts, _ = domain.draw_candidates("interior")

    SHOCK_X = 0.0  # steep-gradient location for Burgers with IC = -sin(πx)
    HALF_WIDTH = 0.3  # |x| < 0.3 is the "shock strip"

    initial_frac = float(jnp.mean(jnp.abs(pts[:, 0] - SHOCK_X) < HALF_WIDTH))

    rng = jax.random.PRNGKey(0)
    for step in range(25):
        x_coords = pts[:, 0]
        # Oracle: mimics Burgers PDE residual — largest near x=0 where the
        # steep gradient lives, decaying smoothly toward the boundaries.
        residuals = jnp.exp(-8.0 * x_coords**2)
        rng, key = jax.random.split(rng)
        pts = strategy.resample(pts, residuals, domain, "interior", step, key, candidates=cand_pts)
        strategy.update_epoch(step)

    final_frac = float(jnp.mean(jnp.abs(pts[:, 0] - SHOCK_X) < HALF_WIDTH))

    assert final_frac > initial_frac + 0.10, (
        f"{type(strategy).__name__}: expected ≥10 pp more points in |x|<{HALF_WIDTH} "
        f"(initial {initial_frac:.2f} → final {final_frac:.2f})"
    )


@pytest.mark.integration
def test_burgers_rad_resampling_concentrates_near_steep_gradient():
    """After training on viscous Burgers, RAD interior points cluster near x≈0.

    Solves ∂u/∂t + u·∂u/∂x = ν·∂²u/∂x² on [-1,1]×[0,1] with ν = 0.01/π.
    A hard-constraint architecture exactly satisfies:
        u(x, 0) = −sin(πx)   (initial condition)
        u(±1, t) = 0          (Dirichlet boundary conditions)

    The solution develops a steep spatial gradient near x = 0 at late times.
    Because that region is hardest to satisfy, PDE residuals concentrate there
    during training — so RAD should migrate collocation points toward |x| < 0.25.

    Mesh parameters are chosen so the candidate pool (421 nodes, mesh_size=0.08)
    is ~7× larger than the working set (60 points), giving RAD genuine room to
    move points into the high-residual strip.
    """
    strategy = RAD(resample_every=20, resample_fraction=0.25, start_epoch=0, k=5)

    domain = 1 * jno.shape.rect(-1.0, 0.0, 1.0, 1.0, size=0.08).domain()
    vars_all = domain.variable("interior", sample=(60, None), resampling_strategy=strategy)
    x, t = vars_all[0], vars_all[1]

    key = jax.random.PRNGKey(0)
    u_net = jnn.nn.wrap(foundax.mlp(2, hidden_dims=20, num_layers=3, key=key))

    # Hard-constraint lift: satisfies IC and BCs analytically.
    #   u(x,0) = 0 - sin(πx)·1 = -sin(πx)   ✓
    #   u(±1,t) = 0 - sin(±π)·(1-t) = 0     ✓
    u = u_net(x, t) * (1.0 - x * x) * t - jnn.sin(jnn.pi * x) * (1.0 - t)

    # Use .mse so the optimizer minimises squared residuals (loss ≥ 0),
    # which ensures _strip_reduction_for_resampling can recover pointwise values
    # with correct spatial structure for the RAD scoring step.
    pde = (u.d(t) + u * u.d(x) - _BURGERS_NU * jnn.laplacian(u, [x])).mse

    solver = jno.core([pde])
    u_net.optimizer(optax.adam).scale(lrs.constant(1e-3))

    initial_pts = np.asarray(domain.context["interior"])[0, 0]  # (N, 2)
    # Mean |x| for a uniform distribution on [-1,1] ≈ 0.5.
    # As RAD clusters points near x=0 (the steep-gradient strip), mean |x| drops.
    initial_mean_abs_x = np.mean(np.abs(initial_pts[:, 0]))

    stats = solver.solve(epochs=120)

    final_pts = np.asarray(domain.context["interior"])[0, 0]  # (N, 2)
    final_mean_abs_x = np.mean(np.abs(final_pts[:, 0]))

    assert strategy._last_resample_epoch >= 0, "RAD was never triggered"
    # Consistently drops by ≥0.10 across different network seeds and mesh
    # realizations: stable physics-based signal.
    assert final_mean_abs_x < initial_mean_abs_x - 0.10, (
        f"Expected mean |x| to drop by ≥0.10 as RAD concentrates near the shock "
        f"(initial {initial_mean_abs_x:.3f} → final {final_mean_abs_x:.3f})"
    )
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])


@pytest.mark.integration
def test_temporal_derivative_with_mixed_spatial_tag_counts():
    """Temporal derivative must not crash when interior and initial have different N.

    Regression test for a bug where the fallback N-determination in the temporal
    derivative evaluator took max(N_interior, N_initial) and then sliced only the
    larger tag, leaving the smaller tag unsliced — so the network saw all points at
    once instead of one point at a time, producing a shape mismatch ValueError.

    Fix: scope N to the expression's own spatial tags via collect_tags(), not max
    over all context tags (jno/trace_evaluator.py, issue #48).
    """
    domain = jno.domain(constructor=jno.domain.line(mesh_size=0.1), time=(0.0, 1.0, 4))

    # Deliberately different sample sizes: the mismatch is what triggered the bug.
    x, t = domain.variable("interior", sample=(6, None))
    x0, t0 = domain.variable("initial", sample=(8, None))

    key = jax.random.PRNGKey(0)
    net = jnn.nn.wrap(foundax.mlp(1, hidden_dims=8, num_layers=2, key=key))
    u = net(x) * x * (1.0 - x)

    u_t = jnn.grad(u, t)
    u_xx = jnn.laplacian(u, [x])
    pde = u_t - 0.05 * u_xx
    ini = net(x0) * x0 * (1.0 - x0) - jnn.sin(jnn.pi * x0)

    solver = jno.core([pde.mse, ini.mse])
    net.optimizer(optax.adam).scale(lrs.constant(1e-3))

    stats = solver.solve(epochs=2)
    assert jnp.isfinite(stats.training_logs[-1]["total_loss"][-1])


# --------------------------------------------------------------------------- normals survive a resample


@pytest.mark.parametrize(
    "strategy",
    [sampler.rad(1, 0.5, 0), sampler.rard(1, 0.5, 0, 2.0), sampler.r3(1, start_epoch=0), sampler.random(1, 1.0, 0)],
    ids=["rad", "rard", "r3", "random"],
)
def test_a_resampled_boundary_point_keeps_its_own_normal(strategy):
    """Resampling a boundary tag must not corrupt the normals that travel with the points.

    A strategy returns a MIX -- points freshly drawn from the candidate pool, and points RETAINED
    from the previous set -- so recovering the normals by looking every point up in the pool alone
    is only correct while the pool is frozen. A mesh-free domain redraws its pool every event, so a
    retained point is in it by accident at best and otherwise snaps to whichever pool point is
    nearest: measured 3e-3 on this circular hole before the union lookup, and a full 90 degrees
    across an edge of a box, where the nearest sample sits on the adjoining face.

    The oracle is the closed-form normal of the hole, which points at its centre.
    """
    d = (jno.shape.rect(0.0, 0.0, 1.0, 1.0) - jno.shape.disk(0.5, 0.5, 0.2)).domain()
    d.variable("arc", sample=(400, None), normals=True, split=True)
    pts = np.asarray(d.context["arc"])[0, 0]
    nrm = np.asarray(d.context["n_arc"])[0, 0]

    for epoch in range(4):
        pool, pool_n = (np.asarray(a) for a in d.draw_candidates("arc"))
        moved = np.asarray(
            strategy.resample(
                jnp.asarray(pts),
                jnp.asarray(np.where(pts[:, 1] > 0.5, 1.0, 1e-3)),  # residual high on the upper half
                d,
                "arc",
                epoch,
                jax.random.PRNGKey(epoch),
                candidates=pool,
            )
        )
        # exactly what core.solve() does to carry the normals across
        ref_p = np.concatenate([pts, pool], axis=0)
        ref_n = np.concatenate([nrm, pool_n], axis=0)
        nearest = np.argmin(((moved[:, None, :] - ref_p[None]) ** 2).sum(-1), axis=-1)
        pts, nrm = moved, ref_n[nearest]
        strategy.update_epoch(epoch)

    radius = np.hypot(pts[:, 0] - 0.5, pts[:, 1] - 0.5)
    exact = np.stack([(0.5 - pts[:, 0]) / radius, (0.5 - pts[:, 1]) / radius], axis=1)
    # The context is float32 (jNO enables x64 for FEM, not for a PINN's sampling), so "exact" here
    # means to single precision. That still separates the two outcomes by two orders of magnitude:
    # the union lookup lands at ~1e-7, looking the points up in the redrawn pool alone gave 3e-3.
    assert np.abs(radius - 0.2).max() < 1e-6, "resampled points must stay on the hole"
    assert np.abs(nrm - exact).max() < 1e-5, "each point must keep the normal belonging to IT"


class _Recording(CountingStrategy):
    """Records the epoch of every resampling event on itself."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.events = []

    def update_epoch(self, epoch):
        self.events.append(epoch)
        super().update_epoch(epoch)


def _resample_epochs(chunks):
    solver, _ = _build_solver(_Recording(resample_every=4, resample_fraction=0.2, start_epoch=6))
    for n in chunks:
        solver.solve(epochs=n)
    return solver.domain._resampling_strategies["interior"].events  # the solver's own copy of the strategy


def test_resampling_counts_epochs_across_solve_calls():
    """Training split into solve() calls resamples at the same epochs as one call: the schedule counts epochs
    cumulatively, as the learning-rate schedules do. Chunks shorter than start_epoch used to never resample."""
    one_call = _resample_epochs([20])
    assert one_call == [6, 10, 14, 18]
    assert _resample_epochs([5, 5, 5, 5]) == one_call
    assert _resample_epochs([3, 9, 8]) == one_call
