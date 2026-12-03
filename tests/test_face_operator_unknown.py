"""A face operator applied to a ``d.unknown()`` field of any order, as to a ``fem_symbols`` trial function (#464).

``jno.np.sqrtm(k^2 + d_xx)`` is the exact open boundary of a periodic cell. On a first-order field ``d.unknown()``
is a valued nodal field that stands for its trial symbol; the face operator must find that symbol and give the
same solution as the older ``fem_symbols`` spelling.
"""

import jax
import numpy as np
import pytest

import jno

K0 = 2 * np.pi


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _solve(spelling, order):
    d = jno.shape.rect(0, 0, 1.5, 1.0, size=0.2).domain()
    if spelling == "unknown":
        u = d.unknown(order=order)
        v = u.test()
    else:
        u, v = d.fem_symbols(order=order) if order > 1 else d.fem_symbols()
    xi, yi, _ = d.variable("interior", split=True)
    xt, yt, _ = d.variable("top", split=True)
    ui, vi = u.bind(x=xi, y=yi), v.bind(x=xi, y=yi)
    ut, vt = u.bind(x=xt, y=yt), v.bind(x=xt, y=yt)
    S = jno.np.sqrtm(lambda w: K0**2 * w + w.x.x)
    fem = jno.fem([ui.x * vi.x + ui.y * vi.y - K0**2 * ui * vi - vi, -1j * S(ut) * vt])
    return np.asarray(fem.solve())


@pytest.mark.parametrize("order", [1, 2])
def test_a_face_operator_takes_a_d_unknown_field(order):
    got, ref = _solve("unknown", order), _solve("fem_symbols", order)
    assert np.abs(ref).max() > 1e-3
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-14)
