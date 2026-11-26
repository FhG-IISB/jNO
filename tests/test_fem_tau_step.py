"""``tau.i(-1)``: the previous step's pseudo-time, so a form can write its own step size ``tau - tau.i(-1)``.

A rate law (Perzyna viscoplasticity), a heat equation or inertia written on the load-path march needs the
step it is taking. A constant typed into the form is right only on a uniform declared grid; under an explicit
schedule or ``jno.solve.adaptive`` the march takes other steps, and the constant is silently wrong.

Oracle: a homogeneous linear decay ``(v - v.i(-1)) / (tau - tau.i(-1)) + lam v = s(tau)``, with a diffusion
term that a uniform state does not feel. Every node then follows the scalar backward-Euler recurrence

    v_k = (v_{k-1} + dt_k s(tau_k)) / (1 + lam dt_k),   dt_k = tau_k - tau_{k-1},

exactly (no spatial error; the 1e-9 bounds are the per-step linear solve's tolerance), over whichever schedule the march takes. The first step solves at ``tau_0`` from
the zero state with ``tau.i(-1) = tau_0 - (tau_1 - tau_0)`` (one declared grid step back).
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _x64():
    """Float64 for the 1e-12 comparisons; the session default is x64-off (tests/conftest.py)."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


import jno
from jno.utils.solver.newton_krylov import exact_steps

LAM = 2.0
T_END = 1.0


def _source(tau):
    return 1.0 + 3.0 * tau**2


def _decay(nstep):
    """The decay form on a ``tau=(0, T_END, nstep)`` march, and its step-size node."""
    grad, inner = jno.np.grad, jno.np.inner
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain(tau=(0.0, T_END, nstep))
    x, y, tau = d.variable("interior", split=True)
    v, q = d.fem_symbols()
    dtau = tau - tau.i(-1)
    fem = jno.fem(
        [
            (v - v.i(-1)) / dtau * q
            + 0.1 * inner(grad(v, [x, y]), grad(q, [x, y]), 1)
            + LAM * v * q
            - (1.0 + 3.0 * tau**2) * q,
        ]
    )
    return fem


def _recurrence(schedule, tau_prev0):
    out, v, prev = [], 0.0, tau_prev0
    for t in schedule:
        dt = t - prev
        v = (v + dt * _source(t)) / (1.0 + LAM * dt)
        out.append(v)
        prev = t
    return np.asarray(out)


def test_previous_tau_is_one_node_per_coordinate():
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain(tau=(0.0, 1.0, 3))
    _x, _y, tau = d.variable("interior", split=True)
    assert tau.i(-1) is tau.i(-1)
    assert tau.i(-1) is not tau


def test_uniform_grid_follows_backward_euler():
    n = 6
    fem = _decay(n)
    assert fem._op.reads_previous_tau
    with exact_steps():
        traj = np.asarray(fem.solve())
    grid = np.linspace(0.0, T_END, n)
    want = _recurrence(grid, grid[0] - (grid[1] - grid[0]))
    assert traj.shape[0] == n
    np.testing.assert_allclose(traj, np.broadcast_to(want[:, None], traj.shape), rtol=0, atol=1e-9)


def test_explicit_nonuniform_schedule_uses_the_steps_actually_taken():
    """The case a hand-typed constant step gets wrong: the march takes the schedule's steps, not the grid's."""
    n = 5
    fem = _decay(n)
    sched = np.asarray([0.0, 0.05, 0.15, 0.4, 0.7, 1.0])
    with exact_steps():
        traj = np.asarray(fem.solve(tau=sched))
    grid = np.linspace(0.0, T_END, n)
    v_sched = _recurrence(sched, grid[0] - (grid[1] - grid[0]))
    want = np.interp(grid, sched, v_sched)  # the march resamples onto the declared grid
    np.testing.assert_allclose(traj, np.broadcast_to(want[:, None], traj.shape), rtol=0, atol=1e-9)
    # and a constant dt = 1/(n-1) would have been visibly wrong on this schedule
    v_const = []
    v = 0.0
    for t in sched:
        v = (v + 0.25 * _source(t)) / (1.0 + LAM * 0.25)
        v_const.append(v)
    assert np.abs(np.interp(grid, sched, v_const) - want).max() > 1e-2


def test_adaptive_schedule_uses_the_steps_actually_taken():
    n = 5
    fem = _decay(n)
    with exact_steps():
        traj = np.asarray(fem.solve(tau=jno.solve.adaptive(limit=0.05)))
    sched = np.asarray(fem._tau_schedule)
    assert len(sched) > n, "the limit should force more steps than the declared grid"
    grid = np.linspace(0.0, T_END, n)
    v_sched = _recurrence(sched, grid[0] - (grid[1] - grid[0]))
    want = np.interp(grid, sched, v_sched)
    np.testing.assert_allclose(traj, np.broadcast_to(want[:, None], traj.shape), rtol=0, atol=1e-10)


def test_scan_is_compiled_once_across_schedules():
    """The previous-tau column is a scan INPUT, not a captured constant: a second solve over a different
    schedule of the same length runs the compiled march again without a new XLA compilation."""
    from jax._src import monitoring

    count = {"n": 0, "on": False}

    def _hear(name, _duration, **_kw):
        if count["on"] and "backend_compile" in name:
            count["n"] += 1

    monitoring.register_event_duration_secs_listener(_hear)
    fem = _decay(4)
    a = np.asarray(fem.solve(tau=np.asarray([0.0, 0.2, 0.5, 1.0])))
    count["on"] = True
    try:
        b = np.asarray(jax.block_until_ready(fem.solve(tau=np.asarray([0.0, 0.4, 0.6, 1.0]))))
    finally:
        count["on"] = False
    assert not np.allclose(a, b)
    assert count["n"] == 0, f"{count['n']} new compilations for a second schedule of the same length"


def test_other_offsets_on_tau_fail_loud():
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain(tau=(0.0, 1.0, 3))
    _x, _y, tau = d.variable("interior", split=True)
    with pytest.raises(ValueError, match=r"only `tau.i\(-1\)`"):
        tau.i(-2)


def test_previous_tau_off_a_march_fails_loud():
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.5).domain(time=(0.0, 1.0, 3))
    x, y, t = d.variable("interior", split=True)
    ci = d.variable("initial", split=True)
    v, q = d.fem_symbols()
    vi, qi = v.bind(x=x, y=y, t=t), q.bind(x=x, y=y, t=t)
    with pytest.raises(ValueError, match="pseudo-time grid"):
        jno.fem([vi.t * qi + vi * qi - (t - t.i(-1)) * qi, v(ci[0], ci[1]) - 0.0])


def test_previous_tau_refuses_arclength():
    fem = _decay(4)
    with pytest.raises(NotImplementedError, match="arclength"):
        fem.solve(tau=jno.solve.arclength(ds=0.1))
