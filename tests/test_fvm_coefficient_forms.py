"""A diffusion coefficient written in any of its equivalent forms gives the same finite-volume solution.

``nu*(u.xx + u.yy)``, ``(u.xx + u.yy)/k``, ``(u.xx + u.yy)*nu`` and a coefficient held in a parameter are the same
operator. A quotient by a number used to be read as a coefficient *expression* rather than a number, which took a
different route through the term split; on a vector equation that route returned NaN (Stokes) or a wrong field
(Stokes with a convected scalar, ~7500x the outlet temperature the energy balance allows).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("shapely")

import jno  # noqa: E402

NU = 0.1


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


@pytest.fixture(scope="module")
def duct():
    d = jno.shape.box(0, 0, 0, 4, 1, 1).structured(n=(8, 2, 2)).quad().domain()
    return d


def _nu_param(d):
    n = np.asarray(d.mesh_connectivity["points"]).shape[0]
    p = jno.np.parameter((n,), name="nu_field")
    p.model.module = eqx.tree_at(lambda m: m.value, p.model.module, jnp.full(n, NU))
    return p


FORMS = {
    "literal times": lambda lap, d: -NU * lap,
    "times literal": lambda lap, d: -(lap * NU),
    "quotient": lambda lap, d: -lap / (1.0 / NU),
    "negated quotient": lambda lap, d: -(lap) / (1.0 / NU),
    "parameter field": lambda lap, d: -_nu_param(d) * lap,
}


def _stokes_heat(d, form):
    """Stokes flow through the duct with a convected, uniformly heated scalar; returns (solution, centroids)."""
    x, y, z = d.variable("interior", split=True)[:3]
    inl = d.variable("left", split=True)[:3]
    out = d.variable("right", split=True)[:3]
    walls = [d.variable(t, split=True)[:3] for t in ("front", "back", "bottom", "top")]
    s = jno.fv()
    U, P, T = d.unknown.vector(3), d.unknown(), d.unknown()
    Ui, pi, Ti = U.bind(x=x, y=y, z=z), P.bind(x=x, y=y, z=z), T.bind(x=x, y=y, z=z)
    mom = FORMS[form](Ui.xx + Ui.yy + Ui.zz, d) + jno.np.stack([pi.x, pi.y, pi.z], axis=-1)
    heat = (
        (Ui[0] * Ti).d(x, scheme=s)
        + (Ui[1] * Ti).d(y, scheme=s)
        + (Ui[2] * Ti).d(z, scheme=s)
        - 0.01 * (Ti.xx + Ti.yy + Ti.zz)
        - 1.0
    )
    cons = [mom, Ui[0].x + Ui[1].y + Ui[2].z, heat, U(*inl) - (1.0, 0.0, 0.0), *[U(*w) - 0.0 for w in walls]]
    p = jno.fvm(cons + [P(*out) - 0.0, T(*inl) - 0.0])
    return np.asarray(p.solve(linear=jno.solve.lu())), p.centroids


@pytest.fixture(scope="module")
def reference(duct):
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        return _stokes_heat(duct, "literal times")
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_the_reference_satisfies_the_energy_balance(reference):
    """Oracle independent of the forms: in steady state the outlet carries out all the heat put in, so the
    flow-weighted outlet temperature is source * volume / flow = 1 * 4 / 1 = 4 (to the scheme's O(h) outflow
    reading on this coarse grid)."""
    sol, c = reference
    o = c[:, 0] > 3.75
    mixed = np.sum(sol[0][o] * sol[4][o]) / np.sum(sol[0][o])
    assert mixed == pytest.approx(4.0, rel=2e-2)


@pytest.mark.parametrize("form", [f for f in FORMS if f != "literal times"])
def test_every_coefficient_form_gives_the_same_solution(duct, reference, form):
    sol, _ = _stokes_heat(duct, form)
    assert np.all(np.isfinite(sol))
    np.testing.assert_allclose(sol, reference[0], rtol=1e-9, atol=1e-9)
