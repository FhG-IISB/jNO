"""A mass matrix with no inertia in the normal direction on a contact surface.

With mass on the contact nodes the semi-discrete impact problem is ill-posed (Khenous, Laborde & Renard,
Eur. J. Mech. A/Solids 27, 2008, §3), and a Crank-Nicolson march -- jNO's `u.tt` trapezoidal rule --
oscillates in the contact stress and gains energy at each impact, also with Nitsche contact (Chouly, Hild &
Renard, ESAIM M2AN 49, 2015, part 2, §4.1.2). KLR's requirements on the modified mass: zero rows and columns
for the contact-normal DOFs, total mass, centre of gravity and inertia conserved, and the change local and
vanishing with h.

The construction is ``M_r = T^T M T`` (a velocity discretised differently from the displacement, the frame
of Renard's singular dynamic method, J. Comput. Appl. Math. 234, 2010): ``T`` replaces each contact node's
normal velocity by an affine-exact extrapolation from nearby non-contact nodes. ``M_r`` is then positive
semidefinite by construction, its kernel holds the contact-normal DOFs, and every affine velocity field --
translations, rotations, stretches -- keeps its kinetic energy exactly. (KLR's own Frobenius-closest matrix
is not PSD in general: with the affine moments as constraints it had 2 negative eigenvalues on a P1 disk.)
"""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

import jno

inner, symgrad, tr = jno.np.inner, jno.np.symgrad, jno.np.trace


@pytest.fixture(autouse=True)
def _x64():
    import jax

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


def _dense(A):
    return np.asarray(A.todense() if hasattr(A, "todense") else A)


def _body(shape, order, h):
    """``(d, M, K, pts, cells, normals)``: a vector P``order`` mass and stiffness on a free body, and the
    contact nodes' outward normals on its tagged face ``"bot"``."""
    from jno._fem import _region_node_normals

    if shape == "rect":
        d = jno.shape.rect(0.0, 0.0, 1.0, 0.5, size=h).domain()
        _ = d.built_mesh
        d.tag("bot", lambda x, y: y < 1e-9)
    else:
        d = jno.shape.disk(0.0, 1.0, 1.0, size=h).domain()
        _ = d.built_mesh
        d.tag("bot", lambda x, y: y < 0.3)
    x, y = d.variable("interior", split=True)[:2]
    u, v = d.fem_symbols(value_shape=(2,), order=order)
    U, V, X = u.bind(x=x, y=y), v.bind(x=x, y=y), [x, y]
    fm = jno.fem([inner(U, V, n_contract=1)])
    M = _dense(fm.A)
    K = _dense(jno.fem([inner(symgrad(U, X), symgrad(V, X), n_contract=2) + 0.5 * tr(symgrad(U, X)) * tr(symgrad(V, X))]).A)
    pts = np.asarray(d._fem_native_dof_points_all[0])[:, :2]
    cells = np.asarray(d._fem_native_assembly_cells_all[0])
    normals = _region_node_normals(d, pts, cells, order, "bot")
    return d, M, K, pts, cells, normals


def _affine(pts):
    P = np.zeros((2 * len(pts), 6))
    for a in range(2):
        P[a::2, 3 * a], P[a::2, 3 * a + 1], P[a::2, 3 * a + 2] = 1.0, pts[:, 0], pts[:, 1]
    return P


@pytest.mark.parametrize("shape,order,h", [("rect", 1, 0.1), ("rect", 2, 0.1), ("disk", 1, 0.15), ("disk", 2, 0.2)])
def test_the_redistributed_mass_has_the_properties_klr_ask_for(shape, order, h):
    from jno.utils.solver.mass_redistribution import contact_normal_extrapolation

    _d, M, _K, pts, cells, normals = _body(shape, order, h)
    assert len(normals) >= 5, "the contact face must carry several nodes"
    T = contact_normal_extrapolation(pts, cells, normals, vec=2)
    Mr = np.asarray(T.T @ (M @ T.toarray()))
    scale = np.abs(M).max()

    np.testing.assert_allclose(Mr, Mr.T, atol=1e-14 * scale)
    ev = np.linalg.eigvalsh(Mr)
    assert ev.min() > -1e-12 * ev.max(), f"M_r has a negative eigenvalue {ev.min():.3e}"

    N = np.zeros((2 * len(pts), len(normals)))
    for k, (i, n_) in enumerate(sorted(normals.items())):
        N[2 * i : 2 * i + 2, k] = n_
    assert np.abs(Mr @ N).max() < 1e-13 * scale, "a contact-normal DOF still carries inertia"
    assert np.sum(ev < 1e-12 * ev.max()) == len(normals), "the kernel must be exactly the contact-normal DOFs"

    P = _affine(pts)
    np.testing.assert_allclose(P.T @ Mr @ P, P.T @ M @ P, atol=1e-13 * np.abs(P.T @ M @ P).max())


@pytest.mark.parametrize("order", [1, 2])
def test_the_change_is_local_and_vanishes_with_h(order):
    """The lowest free-vibration frequencies with M_r approach those with M as h -> 0 (contact-normal DOFs
    condensed statically, since they carry no mass). Measured on the 1 x 0.5 block, flat face:
    P1 1.2 % -> 0.2 %, P2 0.03 % -> 0.009 % at h = 0.1 -> 0.05."""
    from jno.utils.solver.mass_redistribution import contact_normal_extrapolation

    errs = []
    for h in (0.1, 0.05):
        _d, M, K, pts, cells, normals = _body("rect", order, h)
        T = contact_normal_extrapolation(pts, cells, normals, vec=2)
        Mr = np.asarray(T.T @ (M @ T.toarray()))
        c = np.array([2 * i + 1 for i in normals])  # the flat face's normal is -y
        k = np.setdiff1d(np.arange(len(M)), c)
        Kc = K[np.ix_(k, k)] - K[np.ix_(k, c)] @ np.linalg.solve(K[np.ix_(c, c)], K[np.ix_(c, k)])
        w0 = np.sqrt(np.abs(sla.eigh(K, M, eigvals_only=True)))[3:8]
        w1 = np.sqrt(np.abs(sla.eigh(Kc, Mr[np.ix_(k, k)], eigvals_only=True)))[3:8]
        errs.append(np.abs(w1 / w0 - 1).max())
    assert errs[0] < (0.02 if order == 1 else 1e-3), f"P{order}: frequencies moved {errs[0]:.2%} at h = 0.1"
    assert errs[1] < 0.5 * errs[0], f"P{order}: not vanishing with h: {errs[0]:.2e} -> {errs[1]:.2e}"


# ----------------------------------------------------------------------------------------------
# `inertia.redistribute(tag)` in a `u.tt` form
# ----------------------------------------------------------------------------------------------
def _falling_block(redistribute=True, nonlinear=False, h=0.2, n=3, density=1.0, shear=0.0):
    d = jno.shape.rect(0.0, 0.0, 1.0, 0.5, size=h).domain(time=(0.0, 0.1, n))
    _ = d.built_mesh
    d.tag("bot", lambda x, y: y < 1e-9)
    x, y, t = d.variable("interior", split=True)
    xb, yb, tb = d.variable("bot", split=True)
    x0, y0, t0 = d.variable("initial", split=True)
    u, v = d.fem_symbols(value_shape=(2,))
    U, V, X = u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t), [x, y]
    inertia = density * inner(U.tt, V, n_contract=1)
    stiff = inner(symgrad(U, X), symgrad(V, X), n_contract=2)
    terms = [inertia.redistribute("bot") if redistribute else inertia, stiff]
    if nonlinear:
        Ub, Vb = u.bind(x=xb, y=yb, t=tb), v.bind(x=xb, y=yb, t=tb)
        terms.append(jno.np.minimum(100.0 * (yb + Ub[1]), 0.0) * Vb[1])
    v0 = (0.0, -1.0) if not shear else jno.np.vector(shear * y0, -1.0 + 0.0 * y0)  # a shear flow deforms it
    terms += [u(x0, y0) - (0.0, 0.0), u.bind(x=x0, y=y0, t=t0).t - v0]
    return d, jno.fem(terms)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_the_velocity_block_carries_the_redistributed_mass_and_the_kinematic_block_the_full_one(nonlinear):
    from jno._fem import _region_node_normals
    from jno.utils.solver.mass_redistribution import contact_normal_extrapolation

    d, fem = _falling_block(nonlinear=nonlinear)
    _d0, plain = _falling_block(redistribute=False, nonlinear=nonlinear)
    assert fem.is_linear is not nonlinear
    Ma, M0 = _dense(fem.M), _dense(plain.M)
    n = Ma.shape[0] // 2
    M = M0[:n, :n]
    pts = np.asarray(d._fem_native_dof_points_all[0])[:, :2]
    cells = np.asarray(d._fem_native_assembly_cells_all[0])
    T = contact_normal_extrapolation(pts, cells, _region_node_normals(d, pts, cells, 1, "bot"), vec=2)
    np.testing.assert_allclose(Ma[:n, :n], M, atol=1e-15)
    np.testing.assert_allclose(Ma[n:, n:], np.asarray(T.T @ (M @ T.toarray())), atol=1e-14)
    np.testing.assert_allclose(Ma[:n, n:], 0.0)


@pytest.mark.parametrize("redistribute", [True, False])
@pytest.mark.parametrize("nonlinear", [False, True])
def test_a_trainable_density_is_reformed_every_step(nonlinear, redistribute):
    """A density that is a trainable parameter: the (redistributed) mass is re-formed from it each step, so the
    march at rho = r is the march of the form with r written in, and the gradient reaches rho. A nonlinear
    form (a contact penalty) used to build its mass once at the placeholder and never register rho, with or
    without redistribution."""
    import jax
    import jax.numpy as jnp

    from jno.utils.solver.backend_blocks import _default_transient_integrate
    from jno.utils.solver.solver_api import compose_transient_step_solvers

    def solvers(fem):
        # direct per-step solves: the default iterative one leaves ~1e-7 on the massless rows, which a finite
        # difference of step 1e-5 reads as a 2 % error in the gradient
        nl = jno.solve.newton(direct=True, rtol=1e-13, atol=1e-13) if nonlinear else None
        lin, nls = compose_transient_step_solvers(nl, None if nonlinear else jno.solve.lu(), None, fem, fem.operator, None)
        return {"linear_solve": lin, "nonlinear_solve": nls}

    rho = jno.np.parameter((1,), name="rho")
    _, fem = _falling_block(redistribute, nonlinear=nonlinear, n=6, density=rho, shear=2.0)
    blk, kw = fem.operator, solvers(fem)
    assert "rho" in (blk.runtime_parameter_exprs or {})
    ts = jnp.linspace(0.0, 0.1, 6)

    def march(r):
        return _default_transient_integrate(blk, {"rho": r}, ts, **kw)

    for r in (0.5, 2.0):
        _, ref = _falling_block(redistribute, nonlinear=nonlinear, n=6, density=r, shear=2.0)
        want = np.asarray(_default_transient_integrate(ref.operator, {}, ts, **solvers(ref)))
        np.testing.assert_allclose(np.asarray(march(r)), want, rtol=1e-10, atol=1e-12 * np.abs(want).max())

    def loss(r):
        return jnp.sum(march(r) ** 2)

    g, h = float(jax.grad(loss)(1.5)), 1e-5
    fd = float((loss(1.5 + h) - loss(1.5 - h)) / (2 * h))
    assert abs(fd) > 1e-6 and abs(g - fd) <= 1e-6 * abs(fd), f"AD {g:.6e} vs FD {fd:.6e}"


def test_a_coupled_form_redistributes_the_marked_field_only():
    """Two fields with inertia, the displacement's marked: its velocity block is T^T M T, the other field's
    mass and the kinematic block are untouched."""
    from jno._fem import _region_node_normals
    from jno.utils.solver.mass_redistribution import contact_normal_extrapolation

    def build(redistribute):
        d = jno.shape.rect(0.0, 0.0, 1.0, 0.5, size=0.2).domain(time=(0.0, 0.1, 3))
        _ = d.built_mesh
        d.tag("bot", lambda x, y: y < 1e-9)
        x, y, t = d.variable("interior", split=True)
        x0, y0, t0 = d.variable("initial", split=True)
        u, v = d.fem_symbols(value_shape=(2,), names=("u", "v"))
        w, q = d.fem_symbols(names=("w", "q"))
        U, V, W, Q, X = u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t), w.bind(x=x, y=y, t=t), q.bind(x=x, y=y, t=t), [x, y]
        inertia = inner(U.tt, V, n_contract=1)
        fem = jno.fem(
            [
                inertia.redistribute("bot") if redistribute else inertia,
                inner(symgrad(U, X), symgrad(V, X), n_contract=2) + 0.1 * W * V[1],
                W.tt * Q + inner(jno.np.grad(W, X), jno.np.grad(Q, X)) + 0.1 * U[1] * Q,
                u(x0, y0) - (0.0, 0.0),
                u.bind(x=x0, y=y0, t=t0).t - (0.0, 0.0),
                w(x0, y0) - 0.0,
            ]
        )
        return d, fem

    d, fem = build(True)
    _, plain = build(False)
    o = fem.offsets  # [u, w | u', w']
    n = o[2]
    Ma, M0 = _dense(fem.M), _dense(plain.M)
    fi = [k for k in range(2) if o[k + 1] - o[k] == 2 * len(d._fem_native_dof_points_all[k])][0]
    lo, hi = o[fi], o[fi + 1]
    pts = np.asarray(d._fem_native_dof_points_all[fi])[:, :2]
    cells = np.asarray(d._fem_native_assembly_cells_all[fi])
    T = contact_normal_extrapolation(pts, cells, _region_node_normals(d, pts, cells, 1, "bot"), vec=2).toarray()
    want = M0[n:, n:].copy()
    want[lo:hi, lo:hi] = T.T @ M0[n + lo : n + hi, n + lo : n + hi] @ T
    np.testing.assert_allclose(Ma[:n, :n], M0[:n, :n], atol=1e-15)
    np.testing.assert_allclose(Ma[n:, n:], want, atol=1e-14)
    assert np.abs(want[lo:hi, lo:hi] - M0[n + lo : n + hi, n + lo : n + hi]).max() > 1e-3  # it did change


def test_redistribute_off_an_inertia_term_is_refused():
    d = jno.shape.rect(0.0, 0.0, 1.0, 0.5, size=0.25).domain()
    _ = d.built_mesh
    d.tag("bot", lambda x, y: y < 1e-9)
    x, y = d.variable("interior", split=True)[:2]
    u, v = d.fem_symbols(value_shape=(2,))
    U, V = u.bind(x=x, y=y), v.bind(x=x, y=y)
    with pytest.raises(ValueError, match="no second time derivative"):
        jno.fem([inner(symgrad(U, [x, y]), symgrad(V, [x, y]), n_contract=2).redistribute("bot")])


def test_redistribute_on_an_unknown_tag_is_refused():
    d = jno.shape.rect(0.0, 0.0, 1.0, 0.5, size=0.25).domain(time=(0.0, 0.1, 3))
    _ = d.built_mesh
    x, y, t = d.variable("interior", split=True)
    x0, y0, t0 = d.variable("initial", split=True)
    d.tag("top", lambda x, y: y > 0.5 - 1e-9)
    d.tag("nowhere", lambda x, y: x > 5.0)
    u, v = d.fem_symbols(value_shape=(2,))
    U, V = u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t)
    with pytest.raises(ValueError, match="matched no boundary facets"):
        jno.fem(
            [
                inner(U.tt, V, n_contract=1).redistribute("nowhere"),
                inner(symgrad(U, [x, y]), symgrad(V, [x, y]), n_contract=2),
                u(x0, y0) - (0.0, 0.0),
            ]
        )


def test_a_start_out_of_equilibrium_on_the_massless_rows_is_refused():
    """A body load on the contact nodes at t0 violates the (now algebraic) contact-normal rows; the
    trapezoidal rule would flip that error's sign every step. The same form without the load builds."""
    d = jno.shape.rect(0.0, 0.0, 1.0, 0.5, size=0.25).domain(time=(0.0, 0.1, 3))
    _ = d.built_mesh
    d.tag("bot", lambda x, y: y < 1e-9)
    x, y, t = d.variable("interior", split=True)
    x0, y0, t0 = d.variable("initial", split=True)
    u, v = d.fem_symbols(value_shape=(2,))
    U, V, X = u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t), [x, y]

    def build(g):
        return jno.fem(
            [
                inner(U.tt, V, n_contract=1).redistribute("bot"),
                inner(symgrad(U, X), symgrad(V, X), n_contract=2) + g * V[1],
                u(x0, y0) - (0.0, 0.0),
            ]
        )

    build(0.0)
    with pytest.raises(ValueError, match="algebraic"):
        build(9.81)


# ----------------------------------------------------------------------------------------------
# The impact benchmark: an elastic bar dropped on a rigid flat (KLR 2008 §5, as a 2-D bar in uniaxial strain)
# ----------------------------------------------------------------------------------------------
def _bar_impact(redistribute, thN, nt=301, h=0.05, gam0=10.0, T=3.0):
    """Bar ``W x L`` falling at ``V0`` onto ``y = 0``, roller sides (uniaxial strain), Nitsche contact.
    Exact: it stays in contact for ``2 L / c`` and leaves with its velocity reversed; energy conserved.
    Returns ``(ts, E / E0, gap_min, 2 L / c)``."""
    E, nu, rho, L, W, V0 = 1.0, 0.3, 1.0, 1.0, 0.1, 0.1
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    d = jno.shape.rect(0.0, 0.0, W, L, size=h).domain(time=(0.0, T, nt))
    _ = d.built_mesh
    d.tag("bot", lambda x, y: y < 1e-9)
    d.tag("sides", lambda x, y: (x < 1e-9) | (x > W - 1e-9))
    x, y, t = d.variable("interior", split=True)
    xb, yb, tb = d.variable("bot", split=True)
    xs, ys = d.variable("sides", split=True)[:2]
    x0, y0, t0 = d.variable("initial", split=True)
    n = d.variable("bot", normals=True)
    u, v = d.fem_symbols(value_shape=(2,))
    U, V, Ub, Vb = u.bind(x=x, y=y, t=t), v.bind(x=x, y=y, t=t), u.bind(x=xb, y=yb, t=tb), v.bind(x=xb, y=yb, t=tb)
    Id = jno.np.identity(2)
    ε = lambda w, Z: symgrad(w, Z)  # noqa: E731
    σ = lambda e: lam * tr(e) * Id + 2 * mu * e  # noqa: E731
    σn = lambda w: jno.np.einsum("...i,...ij,...j->...", n, σ(ε(w, [xb, yb])), n)  # noqa: E731
    γ = gam0 * E / h
    g, δg = yb + Ub[1], Vb[1]
    inertia = rho * inner(U.tt, V, n_contract=1)
    contact = -(thN / γ) * σn(Ub) * σn(Vb) + (1 / γ) * jno.np.minimum(σn(Ub) + γ * g, 0.0) * (thN * σn(Vb) + γ * δg)
    fem = jno.fem(
        [
            inertia.redistribute("bot") if redistribute else inertia,
            inner(σ(ε(U, [x, y])), ε(V, [x, y]), n_contract=2),
            contact,
            u(xs, ys)[0] - 0.0,
            u(x0, y0) - (0.0, 0.0),
            u.bind(x=x0, y=y0, t=t0).t - (0.0, -V0),
        ]
    )
    traj = np.asarray(fem.solve(nonlinear=jno.solve.newton(direct=True)).eval())
    N = fem.offsets[1]
    Mk = _dense(fem.M)[N:, N:]  # the equation-of-motion mass
    xi, yi = d.variable("interior", split=True)[:2]
    K = _dense(jno.fem([inner(σ(ε(u.bind(x=xi, y=yi), [xi, yi])), ε(v.bind(x=xi, y=yi), [xi, yi]), n_contract=2)]).A)
    uu, vv = traj[:, :N], traj[:, N:]
    En = 0.5 * np.einsum("ti,ij,tj->t", vv, Mk, vv) + 0.5 * np.einsum("ti,ij,tj->t", uu, K, uu)
    pts = np.asarray(fem.points)[:, :2]
    bot = np.abs(pts[:, 1]) < 1e-9
    gap = (pts[bot, 1][None, :] + uu[:, 1::2][:, bot]).min(1)
    return np.linspace(0.0, T, len(traj)), En / En[0], gap, 2 * L / np.sqrt((lam + 2 * mu) / rho)


def test_without_redistribution_the_contact_face_chatters_and_the_energy_drifts():
    """Measured (dt = 0.01, thN = 0): the face first lifts off at t = 0.27 instead of 2L/c = 1.72, the
    energy swings -1.4 .. +2.0 % and the penetration reaches 1.2e-3. With the mass redistributed: it lifts
    off at 1.74, the energy stays within -0.12 .. +0.03 %, the penetration is 8e-5."""
    for red, ok in ((False, False), (True, True)):
        ts, En, gap, tc = _bar_impact(red, 0.0)
        lift = ts[np.argmax((ts > 0.1) & (gap > 1e-4))]
        swing = np.abs(En - 1).max()
        if ok:
            assert abs(lift / tc - 1) < 0.02, f"redistributed: lifts off at {lift:.3f}, exact {tc:.3f}"
            assert swing < 2e-3, f"redistributed: energy moved by {swing:.2%}"
            assert -gap.min() < 2e-4
        else:
            assert lift < 0.5 * tc and swing > 1e-2, (
                f"the plain mass no longer chatters (lift {lift:.3f}, swing {swing:.2%}): "
                "then this test no longer shows what the redistribution is for"
            )


@pytest.mark.parametrize("thN", [-1.0, 1.0])
def test_redistributed_impact_conserves_energy_for_either_nitsche_variant(thN):
    """Measured (dt = 0.01): energy range -0.17 .. 0.00 % (thN = -1, slightly dissipative, as Chouly, Hild &
    Renard's Thm 2.10 predicts for Theta != 1) and -0.04 .. +0.13 % (thN = +1)."""
    ts, En, gap, tc = _bar_impact(True, thN)
    assert np.abs(En - 1).max() < 2e-3
    assert abs(ts[np.argmax((ts > 0.1) & (gap > 1e-4))] / tc - 1) < 0.02
