"""Newton on a load-path step that yields or stretches far: where it starts, and how far each step goes.

Two things decide whether the per-step Newton of a plastic or finite-strain march converges in a handful of
steps or wanders:

* **where it starts.** A step from the previous solution with the new boundary values written into the Dirichlet
  DOFs alone puts the whole increment in the first layer of cells. The march now starts each step from the
  linearised response to the increment (``dirichlet_lift_start``, the lift the steady solve already took from
  rest). Oracle: a neo-Hookean bar moved far in ONE load step reaches the state the steady solve reaches.
* **how far each step goes.** ``newton(line_search="exact")`` moves to the minimum of the energy along the
  Newton direction; the residual-norm Armijo (``True``) accepts full steps that climb past it. Oracle: on a
  perfectly plastic notched strip the exact search converges within a step budget the Armijo search exceeds,
  to the same root.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import numpy as np
import pytest

import jno

pytest.importorskip("basix", reason="native Lagrange assembler needs basix")


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


n = jno.np
jac, inner, trace, sqrt, maximum, einsum = n.jacobian, n.inner, n.trace, n.sqrt, n.maximum, n.einsum
I2 = n.identity(2)
dev = lambda A: A - 0.5 * trace(A) * I2  # noqa: E731
sym = lambda A: 0.5 * (A + einsum("...ij->...ji", A))  # noqa: E731
nrm = lambda A: sqrt(maximum(inner(A, A, 2), 0) + 1e-30)  # noqa: E731

E, NU = 200.0, 0.3
MU, LAM = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))


def _notched_strip(max_steps, line_search):
    """A perfectly plastic (2-D J2) strip with a notch, its end pulled 0.06 (a strain of 2 %, 26x the yield
    strain) in ONE load step."""
    d = (jno.shape.rect(0, 0, 3, 1) - jno.shape.disk(1.5, 1.0, 0.3)).sized(0.1).domain(tau=(0.0, 1.0, 2))
    d.tag("left", lambda x, y: x < 1e-9)
    d.tag("right", lambda x, y: x > 3 - 1e-9)
    co = d.variable("interior", split=True)
    X, tau = [co[0], co[1]], co[-1]
    left, right = d.variable("left", split=True), d.variable("right", split=True)
    u, phi = d.fem_symbols(value_shape=(2,), order=2)
    ep, _ = d.fem_symbols(value_shape=(2, 2))
    eps = sym(jac(u, X))
    s_tr = 2 * MU * (dev(eps) - ep.i(-1))
    dg = maximum(nrm(s_tr) - 1.0, 0.0) / (2 * MU)
    nd = s_tr / nrm(s_tr)
    sig = (LAM + MU) * trace(eps) * I2 + s_tr - 2 * MU * dg * nd
    fem = jno.fem(
        [
            inner(sig, jac(phi, X), 2),
            ep.evolves(ep.i(-1) + dg * nd),
            u(*left[:2]) - (0.0, 0.0),
            u(*right[:2])[0] - 0.06 * tau,
            u(*right[:2])[1] - 0.0,
        ]
    )
    newton = jno.solve.newton(line_search=line_search, direct=True, max_steps=max_steps)
    return np.asarray(fem.solve(nonlinear=newton, linear=jno.solve.lu()))


def test_the_exact_line_search_converges_a_plastic_step_that_armijo_does_not():
    """Measured on the loaded step: 18 Newton steps with "exact", 42 with Armijo, NaN with none."""
    exact = _notched_strip(25, "exact")
    with pytest.raises(RuntimeError, match="did not converge"):
        _notched_strip(25, True)
    armijo = _notched_strip(60, True)
    np.testing.assert_allclose(exact[-1], armijo[-1], rtol=0, atol=1e-7)  # the same root


def test_a_line_search_that_is_not_one_is_named():
    with pytest.raises(ValueError, match='"exact"'):
        jno.solve.newton(line_search="armijo")


def _neo_hookean_bar(drop, tau=None):
    """Neo-Hookean bar [0,4]x[0,1]^2, clamped at x=0, its x=4 face moved by (0, 0, -drop) -- or, on a
    ``tau=(0, 1, 2)`` load path, by ``-drop * tau``: the whole drop in one load step."""
    trace3, grad, det, log = n.trace, n.grad, n.det, n.log
    box = jno.shape.box(0.0, 0.0, 0.0, 4.0, 1.0, 1.0, size=0.5)
    d = box.domain(tau=(0.0, 1.0, 2)) if tau else box.domain()
    d.tag("root", lambda x, y, z: x < 1e-6)
    d.tag("tip", lambda x, y, z: x > 4 - 1e-6)
    u, phi = d.fem_symbols(value_shape=(3,))
    co = d.variable("interior", split=True)
    X = [co[0], co[1], co[2]]
    F = n.identity(3) + grad(u, X)
    C = einsum("...ki,...kj->...ij", F, F)
    J = det(F)
    psi = MU / 2 * (trace3(C) - 3.0) - MU * log(J) + LAM / 2 * log(J) ** 2
    weak = inner(n.diff(psi, F), grad(phi, X), 2)
    if tau:
        weak = weak + 0.0 * inner(u.i(-1), phi, 1)  # a history read: what makes the form a load-path march
    g = -drop * co[-1] if tau else -drop
    return jno.fem(
        [
            weak,
            u(*d.variable("root", split=True)[:3]) - (0.0, 0.0, 0.0),
            u(*d.variable("tip", split=True)[:3])[0] - 0.0,
            u(*d.variable("tip", split=True)[:3])[1] - 0.0,
            u(*d.variable("tip", split=True)[:3])[2] - g,
        ]
    )


def test_a_load_step_carries_its_boundary_increment_into_the_interior():
    """Without the per-step lift the march started its one loaded step at the projected state (the tip face at
    -drop, its neighbours at 0), which inverts the cells next to the face: the step's Newton turned NaN. Oracle:
    the steady solve, which lifts from rest the same way (`test_fem_finite_strain`)."""
    newton = jno.solve.newton(direct=True, rtol=1e-10, atol=1e-12, max_steps=30)
    lu = jno.solve.lu()
    steady = np.asarray(_neo_hookean_bar(0.4).solve(nonlinear=newton, linear=lu))
    traj = np.asarray(_neo_hookean_bar(0.4, tau=True).solve(nonlinear=newton, linear=lu))
    assert np.isfinite(traj).all()
    np.testing.assert_allclose(traj[-1], steady, rtol=0, atol=1e-9)
