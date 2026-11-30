"""An essential value g(x, t) on a boundary that a moving-mesh march holds still.

A ramped profile on an inflow, ``u(xl, yl) - yl * t``, next to a moving body: the inflow side is held by a
zero-velocity geometry term (``xl.d(tl) - 0``), so its nodes stay where they were and g is read there each step,
as on a fixed mesh. On a side that moves (a free side here moves with the extension), the value is still refused.
"""

import jax
import numpy as np
import pytest

import jno


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _march(hold_left):
    d = jno.shape.rect(0.0, 0.0, 2.0, 1.0, size=0.2).domain(time=(0.0, 0.1, 6))
    u = d.unknown()
    v = u.test()
    xi, yi, ti = d.variable("interior", split=True)
    xl, yl, tl = d.variable("left", split=True)
    xr, _yr, tr = d.variable("right", split=True)
    ci = d.variable("initial", split=True)
    ui, vi = u.bind(x=xi, y=yi, t=ti), v.bind(x=xi, y=yi)
    terms = [ui.t * vi + 0.05 * (ui.x * vi.x + ui.y * vi.y), u(xl, yl, tl) - yl * tl, u(ci[0], ci[1]) - 0.0]
    terms += [xr.d(tr) - 0.5] + ([xl.d(tl) - 0.0] if hold_left else [])
    return d, jno.fem(terms).solve()


def test_a_position_and_time_value_on_a_held_side_marches():
    d, traj = _march(hold_left=True)
    p0, p1 = traj.meshes[0][0], traj.meshes[-1][0]
    left = np.abs(p0[:, 0]) < 1e-9
    np.testing.assert_allclose(p1[left], p0[left], atol=1e-12)  # held
    assert np.abs(p1[:, 0] - p0[:, 0]).max() > 0.04  # the right side moved
    t_end, u_end = float(traj.times[-1]), np.asarray(traj.states[-1]).reshape(-1)
    np.testing.assert_allclose(u_end[left], p0[left, 1] * t_end, atol=1e-10)  # g(y, t) at the end time


def test_the_same_value_on_a_side_that_moves_is_still_refused():
    with pytest.raises(NotImplementedError, match="depends on both position and time"):
        _march(hold_left=False)
