"""An interface condition between ``jno.fem`` problems whose fields are made with ``d.unknown()``.

Two slabs in series, [0, 1] with conductivity k_a and [1, 2] with k_b, held at 0 and 1 on the far ends: the
temperature is piecewise linear and P1 holds it exactly. A condition built from two ``d.unknown`` fields, one per
problem, is the same condition as one built from ``d.fem_symbols()``, and must couple to the same answer.
"""

import jax
import numpy as np
import pytest

import jno

KA, KB = 1.0, 10.0
Q = 1.0 / (1.0 / KA + 1.0 / KB)


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.read("jax_enable_x64")
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _exact(x):
    return np.where(x <= 1.0, Q * x / KA, Q / KA + Q * (x - 1.0) / KB)


def _slab(x0, k, h, outer_tag, outer_value, iface_tag, spelling):
    d = jno.shape.rect(x0, 0.0, x0 + 1.0, 1.0, size=h).domain()
    if spelling == "unknown":
        u = d.unknown()
        v = u.test()
    else:
        u, v = d.fem_symbols()
    xi, yi, _ = d.variable("interior", split=True)
    xo, yo, _ = d.variable(outer_tag, split=True)
    ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
    xs, ys, _ = d.variable(iface_tag, split=True)
    ub = u.bind(x=xs, y=ys)
    prob = jno.fem([k * (ui.x * vi.x + ui.y * vi.y), u(xo, yo) - outer_value])
    return prob, ub, ub.d(d.variable(iface_tag, normals=True)), d


@pytest.mark.parametrize("left, right", [("unknown", "unknown"), ("unknown", "symbols"), ("symbols", "unknown")])
def test_two_fem_slabs_made_with_d_unknown_couple_to_the_series_resistance(left, right):
    pa, ua, fa, da = _slab(0.0, KA, 0.1, "left", 0.0, "right", left)
    pb, ub, fb, db = _slab(1.0, KB, 0.07, "right", 1.0, "left", right)
    core = jno.core([pa, pb, ua - ub, KA * fa + KB * fb])
    sa, sb = core.solve(coupling=jno.solve.coupling(tol=1e-8))
    np.testing.assert_allclose(np.ravel(sa), _exact(np.asarray(da.mesh_connectivity["points"])[:, 0]), atol=1e-7)
    np.testing.assert_allclose(np.ravel(sb), _exact(np.asarray(db.mesh_connectivity["points"])[:, 0]), atol=1e-7)
