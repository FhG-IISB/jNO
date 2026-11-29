"""An axisymmetric deformation gradient stacked into one 3x3 tensor, its hoop entry ``1 + u_r / r``.

The hoop entry divides a field value by a coordinate, which in the kernel carries the coordinate's trailing axis;
stacked with the derivative entries it used to give rows of different rank. The first Piola stress from
``jno.np.diff(psi, F)`` with ``F`` a tensor must give the same solution as the same energy written per component.
"""

import jax
import numpy as np
import pytest

import jno

C1, C2 = 1.0, 0.5


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _solve(spelling):
    d = jno.shape.rect(0.5, 0.0, 1.5, 1.0, size=0.25).domain()
    r, z, _ = d.variable("interior", split=True)
    bottom, top = d.variable("bottom", split=True), d.variable("top", split=True)
    u = d.unknown.vector(2, order=2)
    v = u.test()
    ub, vb = u.bind(x=r, y=z), v.bind(x=r, y=z)
    S = jno.np.stack

    def grad3(w, one):  # the 3x3 axisymmetric gradient (r, z, theta), hoop entry w_r / r
        zero = 0.0 * w[0].x
        return one + S([S([w[0].x, w[0].y, zero], -1), S([w[1].x, w[1].y, zero], -1), S([zero, zero, w[0] / r], -1)], -2)

    if spelling == "tensor":
        F, dF = grad3(ub, jno.np.identity(3)), grad3(vb, 0.0)
        i1 = jno.np.trace(jno.np.einsum("...ki,...kj->...ij", F, F))
        P = jno.np.diff(C1 * (i1 - 3) + C2 * (i1 - 3) ** 2, F)
        work = jno.np.sum(P * dF, axis=(-2, -1))
    else:
        f = [1 + ub[0].x, ub[0].y, ub[1].x, 1 + ub[1].y, 1 + ub[0] / r]  # F_rr, F_rz, F_zr, F_zz, F_tt
        df = [vb[0].x, vb[0].y, vb[1].x, vb[1].y, vb[0] / r]
        i1 = sum(c * c for c in f)
        psi = C1 * (i1 - 3) + C2 * (i1 - 3) ** 2
        work = sum(jno.np.diff(psi, c) * w for c, w in zip(f, df))
    fem = jno.fem([work * r, u(*bottom) - (0.0, 0.0), u(*top) - (0.0, 0.1)])
    return np.asarray(fem.solve())


def test_a_tensor_F_with_the_hoop_entry_matches_the_component_form():
    tensor, comps = _solve("tensor"), _solve("components")
    assert np.abs(comps).max() > 1e-2
    np.testing.assert_allclose(tensor, comps, rtol=1e-9, atol=1e-11)
