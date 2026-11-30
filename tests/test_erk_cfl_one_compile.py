"""``jno.solve.erk(cfl=)`` compiles one advance for the whole march, whatever substep counts the CFL limit asks for.

An inviscid Burgers sine steepens into a shock and then decays, so the fastest wave, and with it the number of
substeps of each saved interval, changes over the run. Each new count used to compile its own advance.
"""

import jax
import numpy as np
import pytest

pytest.importorskip("shapely")

import jno  # noqa: E402
import jno.jnp_ops as jnn  # noqa: E402
from jno.utils.solver import timeschemes  # noqa: E402


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _burgers():
    d = jno.Path(0.0, 0.0).line_to(1.0, 0.0).curve(size=0.01).domain(time=(0.0, 1.0, 26))
    x, t = d.variable("interior", split=True)[:2]
    xl, xr = d.variable("left", split=True)[0], d.variable("right", split=True)[0]
    xi = d.variable("initial", split=True)[0]
    u = d.unknown()
    ui = u.bind(x=x, t=t)
    s = jno.fv(limiter="minmod")
    return jno.fvm([ui.t + (ui * ui / 2).d(x, scheme=s), u(xl) - u(xr), u(xi) - (0.5 + jnn.sin(2 * np.pi * xi))])


def test_the_cfl_march_compiles_one_advance_and_follows_the_wave(monkeypatch):
    blocks, counts = [], []
    integrate = timeschemes._ERKScheme.integrate

    def spy(self, block, *a, **k):
        blocks.append(block)
        return integrate(self, block, *a, **k)

    monkeypatch.setattr(timeschemes._ERKScheme, "integrate", spy)
    p = _burgers()
    traj = np.asarray(p.solve(time=jno.solve.erk("ssprk3", cfl=0.5)))
    block = blocks[-1]
    cfl_of = block.metadata["cfl_dt"]
    dt = float(block.dt)
    for state in traj[:-1]:
        counts.append(max(1, int(np.ceil(dt / float(cfl_of(jax.numpy.asarray(state), 0.5)) - 1e-12))))
    assert len(set(counts)) > 1, "the test needs a march whose substep count changes"
    runs = [k for k in block.__dict__.get("_erk_compiled", {}) if k[0] == "run"]
    assert len(runs) == 1
    # mass is conserved and the solution stays bounded by its initial range (a TVD march)
    assert abs((traj[-1] - traj[0]) @ p.volumes) < 1e-12
    assert traj.min() > -0.5 - 1e-9 and traj.max() < 1.5 + 1e-9
