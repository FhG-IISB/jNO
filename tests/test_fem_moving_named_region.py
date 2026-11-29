"""A moving-mesh march on a domain of named shape regions, with a geometry term on one region.

``(a.name("left") + b.name("right")).domain()`` names two bodies; ``xr.d(tr) - v`` on the right one moves it. The
march must return its trajectory and leave the region names resolvable on the final mesh, as boundary and
interior tags are.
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


def test_a_geometry_term_on_one_named_region_marches_and_returns_its_trajectory():
    left = jno.shape.rect(0.0, 0.0, 1.0, 1.0).name("left")
    right = jno.shape.rect(1.0, 0.0, 2.0, 1.0).name("right")
    d = (left + right).sized(0.25).domain(time=(0.0, 0.1, 6))
    u = d.unknown()
    v = u.test()
    xi, yi, ti = d.variable("interior", split=True)
    xb, yb, _ = d.variable("boundary", split=True)
    ci = d.variable("initial", split=True)
    xr, _yr, tr = d.variable("right", split=True)
    ui, vi = u.bind(x=xi, y=yi, t=ti), v.bind(x=xi, y=yi)
    right_ids = np.asarray(jno.trace.Variable._region_vertex_ids(d, "right", np.asarray(d.mesh.points)), dtype=int)
    assert right_ids.size > 0

    fem = jno.fem([ui.t * vi + 0.05 * (ui.x * vi.x + ui.y * vi.y), u(xb, yb) - 0.0, u(ci[0], ci[1]) - 1.0, xr.d(tr) - 0.5])
    traj = fem.solve()
    p0, p1 = traj.meshes[0][0], traj.meshes[-1][0]
    np.testing.assert_allclose(p1[right_ids, 0] - p0[right_ids, 0], 0.5 * 0.1, atol=1e-9)
    xs, _, _ = d.variable("right", split=True)  # still a name of the domain on the final mesh
    assert xs.tag == "right"
