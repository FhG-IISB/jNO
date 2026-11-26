"""Finite-strain J2 plasticity written as formulas: the multiplicative split, an exponential-map return in
logarithmic strain, Voce / Armstrong-Frederick hardening, Perzyna rate dependence and adiabatic heating.

Everything is a formula of the term list; the three pieces the library supplies are ``jno.np.root`` (the
plastic multiplier has no closed form), ``tau - tau.i(-1)`` (the step of a rate law) and ``.initialize`` (the
inverse plastic metric starts at the identity). The model (Simo, CMAME 99, 1992; Simo & Hughes 1998, ch. 9):

    be_tr = F Cp^-1_prev F^T,   eps_tr = 1/2 logm(be_tr),   tau_tr = K tr(eps_tr) I + 2 mu dev(eps_tr)
    f(g)  = |dev tau_tr - X| - 2 mu g - sqrt(2/3) sigma_y(alpha + sqrt(2/3) g)          (radial, isotropic)
    eps   = eps_tr - g n,   Cp^-1 = F^-1 expm(2 eps) F^-T,   P = tau F^-T

Oracle: a unit cube in homogeneous uniaxial STRAIN, F = diag(lam, 1, 1), which P1 reproduces exactly. The
loading is coaxial, so in principal log strains the model IS small-strain J2 applied to ln(lam); an independent
numpy recurrence on diagonal tensors (no logm, scipy brentq for the multiplier) gives the reference Kirchhoff
stress step by step. Plastic incompressibility is checked as det(Cp^-1) = 1.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq


@pytest.fixture(autouse=True)
def _x64():
    """Float64, restored afterwards (the session default is x64-off, see tests/conftest.py)."""
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


import jno
from jno.utils.solver.newton_krylov import exact_steps

n = jno.np
jac, inner, trace, sqrt, exp, maximum, where = n.jacobian, n.inner, n.trace, n.sqrt, n.exp, n.maximum, n.where
inv, det, logm, expm, einsum, root = n.inv, n.det, n.logm, n.expm, n.einsum, n.root
I = n.identity(3)  # noqa: E741 -- the identity tensor, as written on paper
mm = lambda A, B: einsum("...ij,...jk->...ik", A, B)  # noqa: E731
tp = lambda A: einsum("...ij->...ji", A)  # noqa: E731
dev = lambda A: A - trace(A) / 3 * I  # noqa: E731
nrm = lambda A: sqrt(maximum(inner(A, A, 2), 0) + 1e-30)  # noqa: E731
ddot = lambda A, B: inner(A, B, 2)  # noqa: E731
rt = (2.0 / 3.0) ** 0.5

E_, NU = 200.0, 0.3
MU = E_ / (2 * (1 + NU))
K = E_ / (3 * (1 - 2 * NU))
SY0, Q, B = 1.0, 0.5, 20.0  # Voce
C_K, G_K = 20.0, 10.0  # Armstrong-Frederick
RHO_C, BETA, OMEGA = 50.0, 0.9, 0.02  # adiabatic heating with thermal softening


def _cube(nstep, t_end=1.0):
    d = jno.shape.box(0, 0, 0, 1, 1, 1, size=0.6).domain(tau=(0.0, t_end, nstep))
    for name, pred in {
        "x0": lambda x, y, z: x < 1e-9,
        "x1": lambda x, y, z: x > 1 - 1e-9,
        "y01": lambda x, y, z: (y < 1e-9) | (y > 1 - 1e-9),
        "z01": lambda x, y, z: (z < 1e-9) | (z > 1 - 1e-9),
    }.items():
        d.tag(name, pred)
    co = d.variable("interior", split=True)
    X, tau = [co[0], co[1], co[2]], co[-1]
    faces = {k: d.variable(k, split=True) for k in ("x0", "x1", "y01", "z01")}
    return d, X, tau, faces


def _uniaxial_strain_bcs(u, faces, stretch):
    f = faces
    return [
        u(*f["x0"][:3])[0] - 0.0,
        u(*f["x1"][:3])[0] - (stretch - 1.0),
        u(*f["y01"][:3])[1] - 0.0,
        u(*f["z01"][:3])[2] - 0.0,
    ]


def _model(nstep, stretch_of_tau, *, kinematic=False, rate=None, heat=False, sy0=SY0, t_end=1.0):
    """The finite-strain form on the uniaxial-strain cube. Returns (fem, block index of s = tau_11, of w = det Cp^-1)."""
    d, X, tau, faces = _cube(nstep, t_end)
    u, phi = d.fem_symbols(value_shape=(3,), names=("u", "phi"))
    s, qs = d.fem_symbols(names=("s", "qs"))  # tau_11 of the step, projected (exact: it is homogeneous)
    w, qw = d.fem_symbols(names=("w", "qw"))  # det Cp^-1 of the previous step
    cpi, _ = d.fem_symbols(value_shape=(3, 3))
    al, _ = d.fem_symbols()
    cpi.initialize(I)  # the inverse plastic metric starts at the identity
    F = I + jac(u, X)
    Fi = inv(F)
    be = mm(mm(F, cpi.i(-1)), tp(F))
    eps_tr = 0.5 * logm(be)
    theta = None
    if heat:
        theta, qt = d.fem_symbols(names=("theta", "qt"))
    soft = (1.0 - OMEGA * theta) if heat else 1.0
    sy = lambda a: (sy0 + Q * (1 - exp(-B * a))) * soft  # noqa: E731
    tau_tr = K * trace(eps_tr) * I + 2 * MU * dev(eps_tr)
    if kinematic:
        Xb, _ = d.fem_symbols(value_shape=(3, 3))
        xi = lambda g: dev(tau_tr) - Xb.i(-1) / (1 + G_K * g)  # noqa: E731
        f = lambda g: nrm(xi(g)) - (2 * MU + C_K / (1 + G_K * g)) * g - rt * sy(al.i(-1) + rt * g)  # noqa: E731
    else:
        xi = lambda g: dev(tau_tr)  # noqa: E731
        f = lambda g: nrm(xi(g)) - 2 * MU * g - rt * sy(al.i(-1) + rt * g)  # noqa: E731
    if rate is None:
        dg = where(f(0.0) > 0, root(f, x0=0.0), 0.0)
    else:
        gdot0, m = rate
        dtau = tau - tau.i(-1)
        dg = root(lambda g: g - gdot0 * dtau * maximum(f(g) / sy0, 0.0) ** m, x0=0.0)
    nd = xi(dg) / nrm(xi(dg))
    tau_s = tau_tr - 2 * MU * dg * nd
    eps = eps_tr - dg * nd
    P = mm(tau_s, tp(Fi))
    terms = [
        ddot(P, jac(phi, X)),
        (s - tau_s[..., 0, 0]) * qs,
        (w - det(cpi.i(-1))) * qw,
        cpi.evolves(mm(mm(Fi, expm(2 * eps)), tp(Fi))),
        al.evolves(al.i(-1) + rt * dg),
        *_uniaxial_strain_bcs(u, faces, stretch_of_tau(tau)),
    ]
    if kinematic:
        terms.append(Xb.evolves((Xb.i(-1) + C_K * dg * nd) / (1 + G_K * dg)))
    if heat:
        # adiabatic: rho c (theta - theta.i(-1)) = beta tau : (dg n)  (the step size cancels)
        terms.append((RHO_C * (theta - theta.i(-1)) - BETA * ddot(tau_s, dg * nd)) * qt)
    fem = jno.fem(terms)
    return fem, fem.block_index(s), fem.block_index(w), (fem.block_index(theta) if heat else None)


def _block(fem, traj, idx):
    offs = list(fem.offsets)
    return np.asarray(traj)[:, offs[idx] : offs[idx + 1]]


# ---- the independent reference: diagonal tensors, principal log strains ----------------------------
def _reference(stretches, taus=None, *, kinematic=False, rate=None, heat=False, sy0=SY0):
    """tau_11 per step (and theta), from the small-strain J2 recurrence in log strains, multiplier by brentq."""
    ep = np.zeros(3)  # principal plastic log strains (deviatoric)
    al, xb, th = 0.0, np.zeros(3), 0.0
    out_s, out_t = [], []
    tprev = None
    for k, lam in enumerate(stretches):
        e = np.array([np.log(lam), 0.0, 0.0])
        ee = e - ep
        tr = ee.sum()
        tau_tr = K * tr + 2 * MU * (ee - tr / 3)  # principal values
        s_tr = tau_tr - tau_tr.mean()

        def parts(g):
            xi = s_tr - (xb / (1 + G_K * g) if kinematic else 0.0)
            q = np.linalg.norm(xi)
            hard = (2 * MU + (C_K / (1 + G_K * g) if kinematic else 0.0)) * g
            th_k = th + (BETA * (q - 2 * MU * g) * g / RHO_C if heat else 0.0)  # tau : n = q - 2 mu g (isotropic)
            soft = (1 - OMEGA * th_k) if heat else 1.0
            sy = (sy0 + Q * (1 - np.exp(-B * (al + rt * g)))) * soft
            return q - hard - rt * sy, xi, q, th_k

        if rate is None:
            g = brentq(lambda g: parts(g)[0], 0.0, 1.0) if parts(0.0)[0] > 0 else 0.0
        else:
            gdot0, m = rate
            dt = taus[k] - (tprev if tprev is not None else taus[0] - (taus[1] - taus[0]))
            res = lambda g: g - gdot0 * dt * max(parts(g)[0] / sy0, 0.0) ** m  # noqa: E731
            g = brentq(res, 0.0, 1.0) if parts(0.0)[0] > 0 else 0.0
            tprev = taus[k]
        _f, xi, q, th_k = parts(g)
        nd = xi / q if q > 0 else np.zeros(3)
        tau = tau_tr - 2 * MU * g * nd
        ep = ep + g * nd
        al = al + rt * g
        if kinematic:
            xb = (xb + C_K * g * nd) / (1 + G_K * g)
        if heat:
            th = th_k
        out_s.append(tau[0])
        out_t.append(th)
    return np.asarray(out_s), np.asarray(out_t)


def test_voce_uniaxial_strain_matches_the_log_strain_recurrence():
    nstep = 9
    stretch = lambda t: 1.0 + 0.3 * t  # noqa: E731  -- up to a 30 % stretch, far past small strain
    fem, i_s, i_w, _ = _model(nstep, stretch)
    with exact_steps():
        traj = fem.solve()
    s = _block(fem, traj, i_s)
    want, _ = _reference(1.0 + 0.3 * np.linspace(0, 1, nstep))
    np.testing.assert_allclose(s, np.broadcast_to(want[:, None], s.shape), rtol=1e-7, atol=1e-8)
    assert want[-1] > 2 * SY0, "the path should go well into the plastic range"
    # plastic flow keeps volume: det Cp^-1 = 1 at every step (read at .i(-1))
    np.testing.assert_allclose(_block(fem, traj, i_w), 1.0, rtol=0, atol=1e-10)


def test_kinematic_hardening_reverses_early():
    """Armstrong-Frederick back stress: pull, then push back -- reverse yield comes before -sigma_y (Bauschinger)."""
    nstep = 13
    lam = lambda t: 1.0 + 0.08 * (1.0 - jno.np.abs(2.0 * t - 1.0)) - 0.04 * t  # noqa: E731
    lam_np = lambda t: 1.0 + 0.08 * (1.0 - np.abs(2.0 * t - 1.0)) - 0.04 * t  # noqa: E731
    fem, i_s, _i_w, _ = _model(nstep, lam, kinematic=True)
    with exact_steps():
        traj = fem.solve()
    s = _block(fem, traj, i_s)
    want, _ = _reference(lam_np(np.linspace(0, 1, nstep)), kinematic=True)
    np.testing.assert_allclose(s, np.broadcast_to(want[:, None], s.shape), rtol=1e-7, atol=1e-8)


def test_perzyna_on_a_nonuniform_schedule_uses_the_steps_taken():
    nstep = 6
    lam = lambda t: 1.0 + 0.05 * jno.np.minimum(t / 0.4, 1.0)  # noqa: E731  -- ramp, then hold (relaxation)
    lam_np = lambda t: 1.0 + 0.05 * np.minimum(t / 0.4, 1.0)  # noqa: E731
    rate = (5.0, 3.0)
    fem, i_s, _i_w, _ = _model(nstep, lam, rate=rate)
    sched = np.asarray([0.0, 0.1, 0.2, 0.4, 0.5, 0.65, 0.8, 1.0])
    with exact_steps():
        traj = fem.solve(tau=sched)
    s = _block(fem, traj, i_s)
    want_s, _ = _reference(lam_np(sched), sched, rate=rate)
    want = np.interp(np.linspace(0, 1, nstep), sched, want_s)
    np.testing.assert_allclose(s, np.broadcast_to(want[:, None], s.shape), rtol=1e-7, atol=1e-8)


def test_adiabatic_heating_and_thermal_softening():
    nstep = 7
    stretch = lambda t: 1.0 + 0.2 * t  # noqa: E731
    fem, i_s, _i_w, i_t = _model(nstep, stretch, heat=True)
    with exact_steps():
        traj = fem.solve()
    want_s, want_t = _reference(1.0 + 0.2 * np.linspace(0, 1, nstep), heat=True)
    s, th = _block(fem, traj, i_s), _block(fem, traj, i_t)
    np.testing.assert_allclose(th, np.broadcast_to(want_t[:, None], th.shape), rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(s, np.broadcast_to(want_s[:, None], s.shape), rtol=1e-7, atol=1e-8)
    assert want_t[-1] > 0.0


def test_gradient_to_the_initial_yield_stress():
    """Material identification: d(final tau_11)/d(sigma_y0) through the whole finite-strain march (root, logm,
    expm and the history scan), against central finite differences of the reference recurrence."""
    nstep = 6
    sy0 = jno.np.reshape(jno.np.parameter((1,), name="sy0"), ())
    fem, i_s, _i_w, _ = _model(nstep, lambda t: 1.0 + 0.1 * t, sy0=sy0)
    node = fem.solve()
    offs = list(fem.offsets)

    def final_s(v):
        traj = node.fn(jnp.reshape(v, (1,)))
        return jnp.mean(traj[-1, offs[i_s] : offs[i_s + 1]])

    with exact_steps():
        g = float(jax.grad(final_s)(SY0))
    stretches = 1.0 + 0.1 * np.linspace(0, 1, nstep)
    h = 1e-5
    fd = (_reference(stretches, sy0=SY0 + h)[0][-1] - _reference(stretches, sy0=SY0 - h)[0][-1]) / (2 * h)
    assert np.isfinite(g) and abs(fd) > 0.1, (g, fd)
    assert np.isclose(g, fd, rtol=1e-5), (g, fd)
