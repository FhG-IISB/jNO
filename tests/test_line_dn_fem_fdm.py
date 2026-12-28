"""A FEM and an FDM subdomain meeting on a line: the interface flux of the FDM side is the P1 reaction, so the
coupled solve matches a single FEM solve for any coefficient. Runs in float64."""

import numpy as np
import pytest

pytest.importorskip("shapely", reason="shapely required for the box domain")

import jax  # noqa: E402
from shapely.geometry import box  # noqa: E402

import jno  # noqa: E402


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _two_halves(size=0.1):
    """The unit square split at x = 0.5, with ``fem(k)`` / ``fdm(k)`` builders for ``-k Δu = 1 + 4x`` on a half
    and a single-domain FEM reference for a coefficient that jumps at the split."""
    import jno.jnp_ops as jnn

    regions = {"L": box(0.0, 0.0, 0.5, 1.0), "R": box(0.5, 0.0, 1.0, 1.0)}
    d = jno.domain(box(0.0, 0.0, 1.0, 1.0))
    for tag, region in regions.items():
        d.region(tag, region)
    d.build_mesh(mesh_size=size)
    xb, yb, _ = d.variable("boundary", split=True)

    def fem(tag, k):
        x, y, _ = d.variable(tag, split=True)
        u = d.unknown()
        a, w = u.bind(x=x, y=y), u.test().bind(x=x, y=y)
        kx = jnn.where(x < 0.5, *k) if isinstance(k, tuple) else k
        return jno.fem([kx * (a.x * w.x + a.y * w.y) - (1.0 + 4.0 * x) * w, u(xb, yb) - 0.0])

    def fdm(tag, k, sign=1.0):
        x, y, _ = d.variable(tag, split=True)
        u = d.unknown()
        a = u.bind(x=x, y=y)
        return jno.fdm([sign * (-k * (a.xx + a.yy) - (1.0 + 4.0 * x)), u(xb, yb) - 0.0])

    def reference(k_left, k_right):
        return np.asarray(fem("interior", (k_left, k_right)).solve()).reshape(-1)

    return regions, fem, fdm, reference


def _rel(u, ref):
    return float(np.linalg.norm(np.asarray(u).reshape(-1) - ref) / np.linalg.norm(ref))


@pytest.mark.parametrize("k_left, k_right, sign", [(1.0, 1.0, 1.0), (5.0, 5.0, 1.0), (5.0, 1.0, 1.0), (4.0, 2.0, -1.0)])
def test_line_dn_fem_fdm_matches_one_solve_for_any_coefficient(k_left, k_right, sign):
    """The flux an FDM side hands over carries its coefficient, whichever sign the equation is written with. It
    was ``∂u/∂n``: 9% off at k = 5 on both sides, 12% at 5 | 1."""
    from jno.dd import couple

    regions, fem, fdm, reference = _two_halves()
    pair = [(fem("L", k_left), regions["L"]), (fdm("R", k_right, sign), regions["R"])]
    assert _rel(couple(pair).solve(), reference(k_left, k_right)) < 5e-3


def test_line_dn_fem_fdm_keeps_the_outer_boundary_value():
    """The ends of the interface lie on the outer boundary: prescribed there, not loaded with the flux."""
    from jno.dd import couple

    regions, fem, fdm, _ = _two_halves()
    pair = [(fem("L", 2.0), regions["L"]), (fdm("R", 2.0), regions["R"])]
    u = np.asarray(couple(pair).solve()).reshape(-1)
    p = np.asarray(pair[0][0].domain.mesh_connectivity["points"])
    ends = (np.abs(p[:, 0] - 0.5) < 1e-9) & ((p[:, 1] < 1e-9) | (p[:, 1] > 1 - 1e-9))
    assert ends.sum() == 2
    np.testing.assert_allclose(u[ends], 0.0, atol=1e-10)
