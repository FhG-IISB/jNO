"""``jno.np.parameter(field)`` with a ``d.unknown()`` field: a coefficient sized to that field's space.

A first-order ``d.unknown()`` is a valued nodal field that stands for its trial symbol; the parameter must be
sized and placed exactly as for that symbol (one value per node, per element for P0, per DOF for P2).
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


@pytest.mark.parametrize("kw", [{}, {"order": 2}, {"space": "P0"}])
def test_a_parameter_takes_the_size_of_a_d_unknown_field(kw):
    d = jno.shape.rect(0, 0, 1, 1, size=0.25).domain()
    ref = jno.np.parameter(d.variational_symbols(**kw)[0], name="ref")
    got = jno.np.parameter(d.unknown(**kw), name="got")
    assert np.shape(got.model.module.value) == np.shape(ref.model.module.value)


def test_a_boundary_flux_given_as_a_parameter_on_a_d_unknown_field():
    d = jno.shape.rect(0, 0, 1, 1, size=0.25).domain()
    x, y, _ = d.variable("interior", split=True)
    xl, yl, _ = d.variable("left", split=True)
    xr, yr, _ = d.variable("right", split=True)
    u = d.unknown()
    v = u.test()
    g = jno.np.parameter(d.unknown(), name="g")
    ui, vi = u.bind(x=x, y=y), v.bind(x=x, y=y)
    fem = jno.fem([ui.x * vi.x + ui.y * vi.y, -g * v.bind(x=xr, y=yr), u(xl, yl) - 0.0])
    pts = np.asarray(d.mesh.points)[:, 0]
    sol = np.asarray(fem.solve(g=np.ones(len(pts)))).ravel()  # the data field's values, given at the solve
    np.testing.assert_allclose(sol, pts, atol=1e-10)  # u = x: unit flux on the right
