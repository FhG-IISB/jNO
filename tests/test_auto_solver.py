"""Tests for automatic linear solver and preconditioner selection (``jno.utils.solver.auto``)."""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.experimental.sparse as jsp
import jax.numpy as jnp
import numpy as np
import pytest

import jno
from jno.utils.solver.auto import (
    MatrixProfile,
    auto_solver_enabled,
    probe_matrix,
    select_solver,
    set_auto_solver,
)


@pytest.fixture(autouse=True)
def _x64_and_auto():
    prev_x64 = jax.config.jax_enable_x64
    prev_auto = auto_solver_enabled()
    jax.config.update("jax_enable_x64", True)
    set_auto_solver(True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev_x64)
        set_auto_solver(prev_auto)


def _rect(size: float = 0.08):
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=size).domain()
    d.tag("bdry", lambda x, y: (x < 1e-9) | (x > 1 - 1e-9) | (y < 1e-9) | (y > 1 - 1e-9))
    co, cb = d.variable("interior", split=True), d.variable("bdry", split=True)
    return d, [co[0], co[1]], cb


def _get_A(fem):
    op = fem._op
    return op[0] if isinstance(op, tuple) else op.A


# ---------------------------------------------------------------------------
# 1. Matrix probing accuracy
# ---------------------------------------------------------------------------


def test_probe_classifies_real_fem_operators():
    inner, grad, trace = jno.np.inner, jno.np.grad, jno.np.trace

    # SPD Poisson
    d, X, cb = _rect(0.06)
    u = d.unknown()
    v = u.test()
    f_spd = jno.fem([inner(grad(u, X), grad(v, X), 1) - 1.0 * v, u(*cb) - 0.0])
    p_spd = probe_matrix(_get_A(f_spd), dim=2)
    assert p_spd is not None
    assert p_spd.is_symmetric and p_spd.is_spd
    assert not p_spd.has_zero_diag and not p_spd.has_mixed_diag_sign
    assert p_spd.lam_min_est is not None and p_spd.lam_min_est > 0

    # Negative-definite (-A) must NOT be classified as SPD (CG requires +A SPD)
    A_spd = _get_A(f_spd)
    A_neg = jsp.BCOO((-A_spd.data, A_spd.indices), shape=A_spd.shape)
    p_neg = probe_matrix(A_neg, dim=2)
    assert p_neg is not None
    assert p_neg.is_symmetric and not p_neg.is_spd

    # Symmetric indefinite Helmholtz
    f_helm = jno.fem([inner(grad(u, X), grad(v, X), 1) - (20.0**2) * u * v - 1.0 * v, u(*cb) - 0.0])
    p_helm = probe_matrix(_get_A(f_helm), dim=2)
    assert p_helm is not None
    assert p_helm.is_symmetric and not p_helm.is_spd
    assert p_helm.lam_min_est is not None and p_helm.lam_min_est < 0

    # Nonsymmetric convection-diffusion
    f_cd = jno.fem(
        [
            0.05 * inner(grad(u, X), grad(v, X), 1) + 50.0 * u.d(X[0]) * v - 1.0 * v,
            u(*cb) - 0.0,
        ]
    )
    p_cd = probe_matrix(_get_A(f_cd), dim=2)
    assert p_cd is not None
    assert not p_cd.is_symmetric and not p_cd.is_spd

    # Complex symmetric damped Helmholtz
    f_cplx = jno.fem([inner(grad(u, X), grad(v, X), 1) + (5.0 + 40.0j) * u * v - 1.0 * v, u(*cb) - 0.0])
    p_cplx = probe_matrix(_get_A(f_cplx), dim=2, complex_n=f_cplx._complex_n)
    assert p_cplx is not None
    assert p_cplx.is_complex_symmetric and not p_cplx.is_symmetric

    # Saddle-point Stokes (zero diagonal block)
    d_st, Xs, cbs = _rect(0.15)
    vel = d_st.unknown.vector(2, order=2, name="vel")
    qv = vel.test()
    p = d_st.unknown(order=1, name="p")
    qp = p.test()
    f_st = jno.fem(
        [inner(grad(vel, Xs), grad(qv, Xs), 2) - p * trace(grad(qv, Xs)) - trace(grad(vel, Xs)) * qp]
        + [vel(*cbs)[i] - 0.0 for i in range(2)]
    )
    p_st = probe_matrix(_get_A(f_st), dim=2)
    assert p_st is not None
    assert p_st.has_zero_diag and not p_st.is_spd


# ---------------------------------------------------------------------------
# 2. Decision table rules across sizes, regimes, and hardware profiles
# ---------------------------------------------------------------------------


def _prof(**kw) -> MatrixProfile:
    defaults = dict(
        n=5_000,
        nnz=35_000,
        nnz_per_row=7.0,
        dim=2,
        complex_n=None,
        is_symmetric=True,
        is_complex_symmetric=False,
        is_spd=True,
        has_zero_diag=False,
        has_mixed_diag_sign=False,
        diag_dominance=1.0,
        lam_min_est=1e-2,
        lam_max_est=1.8,
        kappa_est=180.0,
        probe_ms=0.5,
    )
    defaults.update(kw)
    return MatrixProfile(**defaults)


def test_select_solver_rules():
    gpu_all = dict(platform="gpu", x64=True, cudss=True, pardiso=True, amg=True, vram_bytes=8 << 30)
    cpu_only = dict(platform="cpu", x64=True, cudss=False, pardiso=False, amg=True, vram_bytes=None)

    # Small 2-D SPD -> deferred lu() (resolves via _preferred_direct_backend)
    lin, pre, _ = select_solver(_prof(n=120, nnz=800), backends=gpu_all)
    assert lin.name == "lu" and pre is None

    # Well-behaved transient step -> left to the driver default (its own Jacobi-preconditioned Krylov)
    lin, pre, _ = select_solver(_prof(n=5_000, diag_dominance=2.2, kappa_est=1.8), mode="transient_const", backends=gpu_all)
    assert lin is None and pre is None

    # Transient saddle-point step (zero diagonal: Jacobi divides by zero) -> deferred lu()
    lin, pre, _ = select_solver(_prof(n=5_000, has_zero_diag=True, is_spd=False), mode="transient_const", backends=gpu_all)
    assert lin.name == "lu" and pre is None

    # Small well-conditioned steady SPD -> direct, not Krylov (rule 1 needs n > 2000)
    lin, pre, _ = select_solver(_prof(n=300, nnz=2_000, diag_dominance=2.2, kappa_est=1.8), backends=gpu_all)
    assert lin.name == "lu" and pre is None

    # Saddle-point -> deferred lu()
    lin, pre, _ = select_solver(_prof(n=10_000, has_zero_diag=True, is_spd=False), backends=gpu_all)
    assert lin.name == "lu" and pre is None

    # Complex symmetric on GPU -> deferred lu() (cuDSS LDL^T via _preferred_direct_backend)
    lin, pre, _ = select_solver(
        _prof(n=8_000, complex_n=4_000, is_symmetric=False, is_complex_symmetric=True, is_spd=False),
        backends=gpu_all,
    )
    assert lin.name == "lu" and pre is None

    # Large 3-D SPD -> cg + amg
    lin, pre, _ = select_solver(_prof(n=80_000, nnz=2_160_000, dim=3, kappa_est=500.0), backends=gpu_all)
    assert lin.name == "cg" and type(pre).__name__ == "_AMG"

    # Large 3-D nonlinear -> conservative gmres + amg
    lin, pre, _ = select_solver(
        _prof(n=80_000, nnz=2_160_000, dim=3, kappa_est=500.0),
        mode="nonlinear",
        backends=gpu_all,
    )
    assert lin.name == "gmres" and type(pre).__name__ == "_AMG"

    # Large 3-D nonsymmetric convection-dominated -> gmres + ilu
    lin, pre, _ = select_solver(
        _prof(n=80_000, nnz=2_160_000, dim=3, is_symmetric=False, is_spd=False, diag_dominance=0.1),
        backends=cpu_only,
    )
    assert lin.name == "gmres" and type(pre).__name__ == "_ILU"

    # Multi-device sharded -> iterative + jacobi (never direct)
    lin, pre, _ = select_solver(_prof(n=5_000), sharded=True, backends=gpu_all)
    assert lin.name == "cg" and type(pre).__name__ == "_Jacobi"

    # User-supplied precond= -> pick matching Krylov only
    user_pre = jno.precond.jacobi()
    lin, pre, _ = select_solver(_prof(n=5_000, is_symmetric=True, is_spd=True), precond=user_pre, backends=gpu_all)
    assert lin.name == "cg" and pre is user_pre

    # Explicit linear= -> untouched
    user_lin = jno.solve.gmres()
    lin, pre, reason = select_solver(_prof(n=5_000), linear=user_lin, precond=None, backends=gpu_all)
    assert lin is user_lin and pre is None and reason is None


# ---------------------------------------------------------------------------
# 3. End-to-end default solves + differentiability (FEM, FDM, FVM)
# ---------------------------------------------------------------------------


def test_fem_default_solves_saddle_and_indefinite_and_complex():
    inner, grad, trace = jno.np.inner, jno.np.grad, jno.np.trace

    # Stokes saddle-point: works with bare fem.solve() (no manual linear=lu())
    d_st, Xs, cbs = _rect(0.2)
    vel = d_st.unknown.vector(2, order=2, name="vel")
    qv = vel.test()
    p = d_st.unknown(order=1, name="p")
    qp = p.test()
    f_st = jno.fem(
        [
            inner(grad(vel, Xs), grad(qv, Xs), 2) - p * trace(grad(qv, Xs)) - trace(grad(vel, Xs)) * qp - 1.0 * qv[0],
            vel(*cbs)[0] - 0.0,
            vel(*cbs)[1] - 0.0,
        ]
    )
    sol_st = f_st.solve()
    assert jnp.all(jnp.isfinite(sol_st))
    assert float(jnp.max(jnp.abs(sol_st))) > 1e-4

    # Indefinite Helmholtz
    d, X, cb = _rect(0.1)
    u = d.unknown()
    v = u.test()
    f_helm = jno.fem([inner(grad(u, X), grad(v, X), 1) - (12.0**2) * u * v - 1.0 * v, u(*cb) - 0.0])
    sol_h = f_helm.solve()
    assert jnp.all(jnp.isfinite(sol_h))
    assert float(jnp.max(jnp.abs(sol_h))) > 1e-4

    # Complex symmetric
    f_cplx = jno.fem([inner(grad(u, X), grad(v, X), 1) + (5.0 + 20.0j) * u * v - 1.0 * v, u(*cb) - 0.0])
    sol_c = f_cplx.solve()
    assert jnp.iscomplexobj(sol_c) and jnp.all(jnp.isfinite(sol_c))


def test_fem_default_transient_and_nonlinear():
    inner, grad = jno.np.inner, jno.np.grad

    # Transient heat with small dt (well-behaved step -> the driver default)
    d_tr = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.12).domain(time=(0.0, 0.002, 6))
    d_tr.tag("bdry", lambda x, y: (x < 1e-9) | (x > 1 - 1e-9) | (y < 1e-9) | (y > 1 - 1e-9))
    cot, cbt, cit = (
        d_tr.variable("interior", split=True),
        d_tr.variable("bdry", split=True),
        d_tr.variable("initial", split=True),
    )
    ut = d_tr.unknown()
    vt = ut.test()
    f_tr = jno.fem(
        [
            ut.d(cot[2]) * vt + inner(grad(ut, [cot[0], cot[1]]), grad(vt, [cot[0], cot[1]]), 1) - 1.0 * vt,
            ut(*cbt) - 0.0,
            ut(*cit) - 0.0,
        ]
    )
    traj_node = f_tr.solve()
    traj = traj_node.fn() if hasattr(traj_node, "fn") else traj_node
    assert jnp.all(jnp.isfinite(traj))
    assert float(jnp.max(traj[-1])) > 0.0

    # Nonlinear Poisson
    d, X, cb = _rect(0.15)
    u = d.unknown()
    v = u.test()
    f_nl = jno.fem([inner(grad(u, X), grad(v, X), 1) + 0.5 * u * u * v - 4.0 * v, u(*cb) - 0.1])
    sol_nl = f_nl.solve()
    assert jnp.all(jnp.isfinite(sol_nl))
    assert float(jnp.max(sol_nl)) > 0.1


def test_fem_parametric_grad_with_auto_solver():
    inner, grad = jno.np.inner, jno.np.grad
    d, X, cb = _rect(0.18)
    u = d.unknown()
    v = u.test()
    k = jno.np.parameter((1,), name="k")
    fem = jno.fem([k * inner(grad(u, X), grad(v, X), 1) - 1.0 * v, u(*cb) - 0.0])

    def loss(val):
        sol = fem.solve(k=val)
        return jnp.sum(sol**2)

    g = float(jax.grad(loss)(jnp.array([2.0]))[0])
    # u ~ 1/k => sum(u^2) ~ 1/k^2 => d/dk = -2/k * sum(u^2)
    u0 = fem.solve(k=jnp.array([2.0]))
    expected = -float(jnp.sum(u0**2))
    assert np.isclose(g, expected, rtol=1e-4)


def test_fdm_and_fvm_default_solve():
    # FDM 2-D Poisson
    d = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.15).structured().domain()
    u = d.unknown()
    co = d.variable("interior", split=True)
    cb = d.variable("boundary", split=True)
    ui = u(*co)
    fdm = jno.fdm([-ui.d2(co[0]) - ui.d2(co[1]) - 1.0, u(*cb) - 0.0])
    sol_fdm = fdm.solve()
    assert jnp.all(jnp.isfinite(sol_fdm))
    assert float(jnp.max(sol_fdm)) > 0.0

    # FVM 2-D diffusion
    df = jno.shape.rect(0.0, 0.0, 1.0, 1.0, size=0.15).structured().domain()
    uf = df.unknown()
    cof = df.variable("interior", split=True)
    cbf = df.variable("boundary", split=True)
    ufi = uf(*cof)
    fvm = jno.fvm([-ufi.d2(cof[0]) - ufi.d2(cof[1]) - 1.0, uf(*cbf) - 0.0])
    sol_fvm = fvm.solve()
    assert jnp.all(jnp.isfinite(sol_fvm))
    assert float(jnp.max(sol_fvm)) > 0.0
