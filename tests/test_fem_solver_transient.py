"""Solver slots threaded into the transient stepper: ``fem.solve(linear=, precond=, nonlinear=)``
now configures the per-step solves of the default theta-method integrator.

Pins: on a linear transient block the slot solvers reproduce the default backward-Euler
trajectory (Krylov+jacobi, sparse-direct, flexible-Krylov with an iterative inner, and AMG —
whose hierarchy is built ONCE on the step operator ``M + θ·dt·A`` and reused by every step);
a nonlinear transient block takes the composed Newton driver; the **second-order-in-time**
(augmented ``[u, v]``) block flows through the same machinery unchanged; a **parametric**
transient inverse stays differentiable through slot solvers (per-step materialization path,
``operator_fn(t, args)``); and the guard rails (``x0`` on transient; ``nonlinear=`` on a linear
block).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("shapely", reason="shapely required for the box domain")
from shapely.geometry import box  # noqa: E402

import jno  # noqa: E402

PI = np.pi


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _heat(nonlinear=False, mesh_size=0.2, time=(0.0, 0.2, 21)):
    """Transient heat (optionally + u^3 reaction), homogeneous Dirichlet, sine-bump IC."""
    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=mesh_size, time=time)
    u, v = d.fem_symbols()
    xi, yi, ti = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ci = d.variable("initial", split=True)
    ui, vi = u.bind(x=xi, y=yi, t=ti), v.bind(x=xi, y=yi, t=ti)
    ic = jno.np.sin(PI * ci[0]) * jno.np.sin(PI * ci[1])
    terms = [ui.t * vi + ui.x * vi.x + ui.y * vi.y, u(xb, yb) - 0.0, u(ci[0], ci[1]) - ic]
    if nonlinear:
        terms[0] = ui.t * vi + ui.x * vi.x + ui.y * vi.y + ui**3 * vi
    return jno.fem(terms)


def test_linear_transient_slots_match_default():
    fem = _heat()
    ref = np.asarray(fem.solve().fn())
    for name, kw in [
        ("cg+jacobi", dict(linear=jno.solve.cg(tol=1e-10), precond=jno.precond.jacobi())),
        ("lu", dict(linear=jno.solve.lu())),
        (
            "fgmres+inner",  # iterative preconditioner per step -> flexible outer required
            dict(linear=jno.solve.fgmres(tol=1e-10), precond=jno.precond.inner(jno.solve.cg(tol=1e-2, maxiter=30))),
        ),
    ]:
        sol = np.asarray(fem.solve(**kw).fn())
        assert np.abs(sol - ref).max() < 1e-8, f"{name} trajectory deviates from the default"


def test_linear_transient_amg_built_once_on_step_operator(monkeypatch):
    pytest.importorskip("pyamg", reason="pyamg required for the AMG setup (optional dep)")
    import jno.utils.solver.amg as amgmod

    fem = _heat(mesh_size=0.1)
    ref = np.asarray(fem.solve().fn())
    builds = []
    orig = amgmod.build_hierarchy
    monkeypatch.setattr(amgmod, "build_hierarchy", lambda A, **kw: (builds.append(1), orig(A, **kw))[1])
    sol = np.asarray(fem.solve(linear=jno.solve.cg(tol=1e-10), precond=jno.precond.amg()).fn())
    assert np.abs(sol - ref).max() < 1e-8
    # the hierarchy is set up ONCE for the whole run (constant step operator M + θ·dt·A), before the scan —
    # not per step (amg() no longer self-caches; the transient compose materialises it once up front)
    assert len(builds) == 1


def test_nonlinear_transient_slots_match_default():
    fem = _heat(nonlinear=True)
    ref = np.asarray(fem.solve().fn())
    sol = np.asarray(fem.solve(nonlinear=jno.solve.newton(), linear=jno.solve.fgmres(tol=1e-11)).fn())
    assert np.abs(sol - ref).max() < 1e-8


def test_nonlinear_transient_direct_newton_matches_default():
    """A sparse-DIRECT Newton drives each implicit step of the nonlinear transient march: the step
    tangent ``M/dt + J(u)`` is assembled and factorized (sparse LU) rather than solved matrix-free.
    It must survive the ``lax.scan`` time-march and match the matrix-free default trajectory --
    proving ``jno.solve.newton(direct=True)`` composes through the transient stepper."""
    fem = _heat(nonlinear=True)
    ref = np.asarray(fem.solve().fn())
    sol = np.asarray(fem.solve(nonlinear=jno.solve.newton(direct=True)).fn())
    assert np.abs(sol - ref).max() < 1e-8


def test_nonlinear_transient_direct_newton_inverse():
    """Reverse-mode adjoint through the nonlinear transient inverse with the DIRECT Newton: each
    per-step ``custom_root`` uses a direct, transposable tangent solve (``sparse_lu_solve`` on ``J``
    and ``Jᵀ``), and those chain through the time-march ``lax.scan`` to recover the parameter."""
    import optax

    alpha = jno.np.parameter((1,), key=jax.random.PRNGKey(2), name="alpha_dt")
    alpha.initialize(jax.nn.initializers.constant(2.0))
    alpha.dtype(jnp.float64)
    alpha.optimizer(optax.adam(5e-2))

    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=0.25, time=(0.0, 0.2, 11))
    u, v = d.fem_symbols()
    xi, yi, ti = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ci = d.variable("initial", split=True)
    ui, vi = u.bind(x=xi, y=yi, t=ti), v.bind(x=xi, y=yi, t=ti)
    ic = jno.np.sin(PI * ci[0]) * jno.np.sin(PI * ci[1])
    fem = jno.fem([ui.t * vi + ui.x * vi.x + ui.y * vi.y + alpha * ui**3 * vi, u(xb, yb) - 0.0, u(ci[0], ci[1]) - ic])
    u_obs = jnp.asarray(_heat(nonlinear=True, mesh_size=0.25, time=(0.0, 0.2, 11)).solve().fn())  # alpha_true = 1

    node = fem.solve(nonlinear=jno.solve.newton(direct=True))
    dummy = jno.domain.from_array({"_": np.zeros((1, 1))})
    crux = jno.core([(node - u_obs).mse], domain=dummy)
    crux.solve(120)
    a = float(np.asarray(crux.eval([alpha])).reshape(-1)[0])
    assert abs(a - 1.0) < 0.05, f"alpha not recovered through the transient DIRECT Newton adjoint: {a}"


@pytest.mark.parametrize(
    "make_nonlinear",
    [
        lambda: jno.solve.newton(),
        # the lagged-Jacobian loop runs its step solve in its own while_loop body: it must suspend the slot's
        # residual gate there too, or rematerialising the checkpointed march fails in JAX's loop rules
        lambda: jno.solve.newton(direct=True, reuse=True),
    ],
    ids=["newton", "newton-direct-reuse"],
)
def test_nonlinear_transient_inverse_through_slots(make_nonlinear):
    """Reverse-mode adjoint through a NONLINEAR transient inverse with a *slot* inner solver.

    Regression for the transient-nonlinear adjoint: each per-step Newton solve reuses the inner
    linear solver as ``custom_root``'s implicit-diff tangent/adjoint solve. A raw slot solver
    (``jno.solve.gmres``) has no transpose rule of its own, so *chaining* these solves through the
    time-march ``lax.scan`` used to raise ``NotImplementedError`` in JAX's ``custom_linear_solve``
    transpose rule. ``newton_krylov`` now firewalls the slot in ``custom_linear_solve`` with an
    explicit ``A^T`` transpose solve, so the transient nonlinear gradient reaches the parameter and
    recovers it (steady nonlinear + linear transient already worked; this covers their intersection).
    """
    import optax

    alpha = jno.np.parameter((1,), key=jax.random.PRNGKey(1), name="alpha")
    alpha.initialize(jax.nn.initializers.constant(2.0))  # start far from truth = 1
    alpha.dtype(jnp.float64)
    alpha.optimizer(optax.adam(5e-2))

    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=0.25, time=(0.0, 0.2, 11))
    u, v = d.fem_symbols()
    xi, yi, ti = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ci = d.variable("initial", split=True)
    ui, vi = u.bind(x=xi, y=yi, t=ti), v.bind(x=xi, y=yi, t=ti)
    ic = jno.np.sin(PI * ci[0]) * jno.np.sin(PI * ci[1])
    # NONLINEAR reaction alpha*u^3 -> each step is a Newton solve (backward-Euler custom_root)
    fem = jno.fem([ui.t * vi + ui.x * vi.x + ui.y * vi.y + alpha * ui**3 * vi, u(xb, yb) - 0.0, u(ci[0], ci[1]) - ic])
    assert not fem.is_linear
    u_obs = jnp.asarray(_heat(nonlinear=True, mesh_size=0.25, time=(0.0, 0.2, 11)).solve().fn())  # alpha_true = 1

    node = fem.solve(nonlinear=make_nonlinear(), linear=jno.solve.gmres(maxiter=2000))
    dummy = jno.domain.from_array({"_": np.zeros((1, 1))})
    crux = jno.core([(node - u_obs).mse], domain=dummy)
    crux.solve(120)
    a = float(np.asarray(crux.eval([alpha])).reshape(-1)[0])
    assert abs(a - 1.0) < 0.05, f"alpha not recovered through transient NONLINEAR slot adjoint: {a}"


def test_second_order_time_slots():
    """The u_tt (wave) path builds an augmented [u, v] linear block — the slots apply unchanged."""
    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=0.25, time=(0.0, 0.3, 31))
    u, phi = d.fem_symbols()
    xi, yi, ti = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    xi0, yi0, ti0 = d.variable("initial", split=True)
    ui, vi = u.bind(x=xi, y=yi, t=ti), phi.bind(x=xi, y=yi, t=ti)
    ui0 = u.bind(x=xi0, y=yi0, t=ti0)
    weak = ui.tt * vi + (ui.x * vi.x + ui.y * vi.y)
    u0 = u(xi0, yi0) - jno.fn(lambda x, y: jnp.sin(PI * x) * jnp.sin(PI * y), [xi0, yi0])
    fem = jno.fem([weak, u(xb, yb) - 0.0, u0, ui0.t - 0.0])
    ref = np.asarray(fem.solve().fn())
    sol = np.asarray(fem.solve(linear=jno.solve.gmres(tol=1e-11), precond=jno.precond.jacobi()).fn())
    assert np.abs(sol - ref).max() < 1e-7


def test_parametric_transient_inverse_through_slots():
    """The per-step materialization path: a runtime parameter makes the operator
    ``operator_fn(t, args)``, so the step system is re-formed per step — the slot solver +
    jacobi (exact step diagonal via diag_fn) must stay differentiable through the scan."""
    import optax

    alpha = jno.np.parameter((1,), key=jax.random.PRNGKey(1), name="alpha")
    alpha.initialize(jax.nn.initializers.constant(2.0))
    alpha.dtype(jnp.float64)
    alpha.optimizer(optax.adam(5e-2))

    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=0.25, time=(0.0, 0.2, 11))
    u, v = d.fem_symbols()
    xi, yi, ti = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ci = d.variable("initial", split=True)
    ui, vi = u.bind(x=xi, y=yi, t=ti), v.bind(x=xi, y=yi, t=ti)
    ic = jno.np.sin(PI * ci[0]) * jno.np.sin(PI * ci[1])
    fem = jno.fem([ui.t * vi + alpha * (ui.x * vi.x + ui.y * vi.y), u(xb, yb) - 0.0, u(ci[0], ci[1]) - ic])
    # observations at alpha_true = 1
    obs_fem = _heat(mesh_size=0.25, time=(0.0, 0.2, 11))
    u_obs = jnp.asarray(obs_fem.solve().fn())

    node = fem.solve(linear=jno.solve.bicgstab(tol=1e-12), precond=jno.precond.jacobi())
    dummy = jno.domain.from_array({"_": np.zeros((1, 1))})
    crux = jno.core([(node - u_obs).mse], domain=dummy)
    crux.solve(120)
    a = float(np.asarray(crux.eval([alpha])).reshape(-1)[0])
    assert abs(a - 1.0) < 0.05, f"alpha not recovered through transient slot solvers: {a}"


def test_transient_guards():
    fem = _heat()
    # x0= starts the march from a given state (a window of a coupled march); a state of the wrong size says so
    with pytest.raises(ValueError, match="this march needs"):
        fem.solve(x0=jnp.zeros(4))
    with pytest.raises(ValueError, match="linear"):
        fem.solve(nonlinear=jno.solve.newton())


def test_nonlinear_transient_direct_linear_slot_matches_default():
    """The failure that motivated this: ``fem.solve(linear=jno.solve.lu(...))`` over a nonlinear
    transient block raised ``LinearOperator.dense(): a matvec-only operator cannot densify`` from
    inside the per-step Krylov loop. A direct linear slot now selects the driver that assembles the
    step tangent, and the trajectory matches the matrix-free default."""
    fem = _heat(nonlinear=True)
    ref = np.asarray(fem.solve().fn())
    for spec in (jno.solve.lu(), jno.solve.lu(host=True)):
        sol = np.asarray(fem.solve(linear=spec).fn())
        assert np.abs(sol - ref).max() < 1e-8, f"{spec.name} diverged from the default trajectory"


def test_nonlinear_transient_direct_linear_slot_is_the_solver_that_runs():
    """Per-step: the requested factorization must be the one that actually runs on every step of the
    march, not just be accepted at compose time."""
    from jno.utils.solver import linear as linear_mod

    calls = []
    original = linear_mod.host_lu_solve
    linear_mod.host_lu_solve = lambda A, b: calls.append(1) or original(A, b)
    try:
        sol = np.asarray(_heat(nonlinear=True).solve(linear=jno.solve.lu(host=True)).fn())
    finally:
        linear_mod.host_lu_solve = original
    assert calls, "lu(host=True) was requested but the host factorization never ran"
    assert np.abs(sol - np.asarray(_heat(nonlinear=True).solve().fn())).max() < 1e-8


def test_a_constant_operator_march_factorizes_once_not_once_per_step(monkeypatch):
    """The reason the factorization cache exists. ``solver_api`` forms ``M + theta*dt*A`` once for a
    constant-operator block and hands the SAME matrix to every step, so a direct solver that
    re-factored per call did N identical factorizations for one matrix."""
    import scipy.sparse.linalg as spla

    from jno.utils.solver.linear import _FACTOR_CACHE

    _FACTOR_CACHE.clear()
    calls = []
    original = spla.splu
    monkeypatch.setattr(spla, "splu", lambda *a, **kw: calls.append(1) or original(*a, **kw))
    try:
        steps = 41
        fem = _heat(time=(0.0, 0.2, steps))
        sol = np.asarray(fem.solve(linear=jno.solve.lu(host=True)).fn())
        ref = np.asarray(_heat(time=(0.0, 0.2, steps)).solve().fn())
    finally:
        _FACTOR_CACHE.clear()

    assert np.abs(sol - ref).max() < 1e-8, "reuse changed the trajectory"
    assert len(calls) == 1, f"{steps - 1} steps on one operator took {len(calls)} factorizations"


def test_a_time_dependent_operator_still_refactors_each_step(monkeypatch):
    """The other side of the guard: when the step matrix genuinely CHANGES, every step must get its
    own factorization rather than a stale one. Checked on the answer, not just the count."""
    import scipy.sparse.linalg as spla

    from jno.utils.solver.linear import _FACTOR_CACHE, host_lu_solve

    _FACTOR_CACHE.clear()
    calls = []
    original = spla.splu
    monkeypatch.setattr(spla, "splu", lambda *a, **kw: calls.append(1) or original(*a, **kw))
    try:
        import jax.experimental.sparse as jsp

        base = np.diag([4.0, 5.0, 6.0]) + np.diag([1.0, 1.0], 1)
        rhs = jnp.asarray([1.0, 2.0, 3.0])
        for k in range(1, 5):  # a "march" whose operator changes every step
            M = jnp.asarray(base * float(k))
            got = host_lu_solve(jsp.BCOO.fromdense(M), rhs)
            np.testing.assert_allclose(np.asarray(got), np.asarray(jnp.linalg.solve(M, rhs)), rtol=1e-10)
    finally:
        _FACTOR_CACHE.clear()
    assert len(calls) == 4, f"a changing operator was factored {len(calls)}x for 4 distinct matrices"


def test_transient_adjoint_checkpoint_gradient_matches_finite_differences():
    """The default march's scan body is ``jax.checkpoint``-ed (8.6x peak-memory cut, measured), which
    must not move the gradient: reverse-mode through the rematerialized step has to agree with central
    finite differences — and with itself run twice (determinism of the recompute)."""
    from jno.utils.solver.backend_blocks import _block_time_grid, _default_transient_integrate

    d = jno.domain(box(0.0, 0.0, 1.0, 1.0), mesh_size=0.2, time=(0.0, 0.2, 21))
    u, p = d.fem_symbols(names=("ck", "ckp"))
    xi, yi, ti = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ci = d.variable("initial", split=True)
    ui, pi = u.bind(x=xi, y=yi, t=ti), p.bind(x=xi, y=yi, t=ti)
    alpha = jno.np.parameter((1,), name="ck_alpha")
    ic = jno.np.sin(PI * ci[0]) * jno.np.sin(PI * ci[1])
    fem = jno.fem([ui.t * pi + alpha * (ui.x * pi.x + ui.y * pi.y), u(xb, yb) - 0.0, u(ci[0], ci[1]) - ic])
    block = fem.operator
    ts = jnp.asarray(_block_time_grid(block))

    def loss(a):
        ys = _default_transient_integrate(block, {"ck_alpha": a}, ts)
        return jnp.sum(ys[-1] ** 2)

    a0 = jnp.asarray([1.3])
    g1 = float(jax.grad(loss)(a0)[0])
    g2 = float(jax.grad(loss)(a0)[0])
    # repeatability to float noise (GPU scatter reductions are not bitwise deterministic, with or
    # without the checkpoint — only the rematerialization must not add anything beyond that)
    assert abs(g1 - g2) <= 1e-12 * abs(g1)
    h = 1e-4
    fd = float((loss(jnp.asarray([1.3 + h])) - loss(jnp.asarray([1.3 - h]))) / (2 * h))
    assert abs(g1 - fd) / abs(fd) < 1e-6, f"checkpointed adjoint {g1:.3e} vs FD {fd:.3e}"


def test_theta_scheme_with_linear_slots_uses_its_own_step_matrix():
    """A composed linear solve pre-builds the step matrix M + scale·A. θ-schemes did not declare their
    scale, so only the block's default (θ = 1) was built and a Crank–Nicolson step was solved with the
    backward-Euler matrix: error 0.83 against 0.025 for the default path. Both must now agree."""
    fem = _heat(mesh_size=0.1, time=(0.0, 0.2, 21))
    a = np.asarray(fem.solve(time=jno.solve.theta(0.5)).fn())
    b = np.asarray(fem.solve(time=jno.solve.theta(0.5), linear=jno.solve.cg(), precond=jno.precond.jacobi()).fn())
    assert np.abs(a - b).max() < 1e-7 * np.abs(a).max()


def test_a_nonlinear_surface_term_makes_a_first_order_march_nonlinear():
    """Radiation ``c u^4`` on the boundary of a fast-conducting square, u(0) = 1.

    The first-order route judged linearity on the VOLUME terms only, so this form was assembled linear at
    u = 0, where ``u^4`` has no value and no slope: the march stayed at u = 1 whatever ``c`` was. Oracle:
    for k -> oo the field is uniform and ``|Ω| u' = -|∂Ω| c u^4``, here ``u' = -4 c u^4``, stepped with the
    same backward Euler; the march's distance to it is O(1/k) (1.3e-3, 1.3e-4, 1.3e-5 at k = 1e2, 1e3, 1e4)."""
    from scipy.optimize import brentq

    t_end, nt, c, k = 0.2, 21, 2.0, 1.0e4
    d = jno.shape.rect(0, 0, 1, 1).sized(0.25).domain(time=(0.0, t_end, nt))
    u, v = d.fem_symbols()
    x, y, t = d.variable("interior", split=True)
    xb, yb, tb = d.variable("boundary", split=True)
    x0, y0, _ = d.variable("initial", split=True)
    U, V = u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t)
    grad = lambda w: jno.np.grad(w, [x, y])  # noqa: E731
    radiation = c * u.bind(x=xb, y=yb, t=tb) ** 4 * v.bind(x=xb, y=yb, t=tb)
    fem = jno.fem([U.t * V + k * jno.np.inner(grad(U), grad(V)), radiation, u(x0, y0) - 1.0])
    assert not fem.is_linear

    traj = fem.solve()
    traj = np.asarray(traj.eval() if hasattr(traj, "eval") else traj)
    dt, w = t_end / (nt - 1), [1.0]
    for _ in range(nt - 1):
        w.append(brentq(lambda z, _w=w[-1]: z + dt * 4 * c * z**4 - _w, 0.0, 1.0))
    np.testing.assert_allclose(traj.mean(axis=1), w, rtol=1e-4)
