"""Terms of DIFFERENT test fields that read the same costly node are assembled in ONE element kernel.

The assembler builds one element kernel per test field (and region mask), each differentiated on its own, so a
return map read by the force balance AND the heat equation -- its per-point ``root``, its ``logm`` -- was traced
in each kernel: in a coupled finite-strain march the force balance, the heat equation and the damage smoothing
each ran it. Kernels of terms that share such a node are now merged: one per-cell evaluation, one memo scope,
one ``jacfwd`` over the union of the columns they read.

Oracles:
* structural: a two-field form whose two equations read one per-point ``root`` traces ONE ``while`` loop in its
  residual and in its tangent;
* the merge changes no number: residual and tangent equal those of the per-field kernels;
* a form whose equations share no costly node keeps one kernel per field (no union-column waste).
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend.core import ClosedJaxpr, Jaxpr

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
jac, grad, inner, trace, sqrt, maximum = n.jacobian, n.grad, n.inner, n.trace, n.sqrt, n.maximum
I2 = n.identity(2)
sym = lambda A: 0.5 * (A + n.einsum("...ij->...ji", A))  # noqa: E731
dev = lambda A: A - 0.5 * trace(A) * I2  # noqa: E731


def _count(jaxpr, name):
    """Equations named ``name``, every call site of a sub-jaxpr counted (what XLA receives)."""
    total = 0
    for e in jaxpr.eqns:
        total += e.primitive.name == name
        for v in e.params.values():
            for s in v if isinstance(v, (tuple, list)) else (v,):
                j = s.jaxpr if isinstance(s, ClosedJaxpr) else s if isinstance(s, Jaxpr) else None
                if j is not None:
                    total += _count(j, name)
    return total


def _thermo_viscoplastic(heat_reads_the_return_map=True):
    """A plane viscoplastic plate (displacement u) with a temperature theta heated by the plastic multiplier
    ``dg``, a per-point ``root``. With ``heat_reads_the_return_map=False`` the heat source is a constant."""
    d = jno.shape.rect(0.0, 0.0, 2.0, 1.0, size=0.34).domain()
    x, y = d.variable("interior", split=True)[:2]
    left, right = d.variable("left", split=True)[:2], d.variable("right", split=True)[:2]
    u, phi = d.fem_symbols(value_shape=(2,), names=("u", "phi"))
    th, q = d.fem_symbols(names=("th", "q"))
    eps = sym(jac(u, [x, y]))
    s_tr = 2.0 * dev(eps) * (1.0 - 0.01 * th)  # thermal softening: the force balance reads theta too
    nrm = sqrt(inner(s_tr, s_tr, 2) + 1e-30)
    dg = n.root(lambda g: g - 0.5 * maximum(nrm - 2.0 * g - 0.01, 0.0) ** 2, x0=0.0)
    sig = 3.0 * trace(eps) * I2 + s_tr - 2.0 * dg * s_tr / nrm
    src = dg if heat_reads_the_return_map else 0.05
    fem = jno.fem(
        [
            inner(sig, jac(phi, [x, y]), 2),
            th * q + 0.1 * inner(grad(th, [x, y]), grad(q, [x, y]), 1) - src * q,
            u(*left) - (0.0, 0.0),
            u(*right) - (0.03, 0.01),
            th(*left) - 0.0,
        ]
    )
    return fem


def _probe_state(op):
    rng = np.random.default_rng(0)
    return jnp.asarray(0.02 * rng.standard_normal(int(op.size)))


def test_two_equations_reading_one_root_trace_it_once():
    op = _thermo_viscoplastic()._op
    u0 = _probe_state(op)
    res = _count(jax.make_jaxpr(lambda u: op.residual(u))(u0).jaxpr, "while")
    tan = _count(jax.make_jaxpr(lambda u: op.jacobian(u))(u0).jaxpr, "while")
    assert (res, tan) == (1, 1), f"while loops (residual, tangent): {(res, tan)}; one root read by two equations"


def test_the_merged_kernel_changes_no_number(monkeypatch):
    import jno.utils.solver.fem_native as fn

    op = _thermo_viscoplastic()._op
    u0 = _probe_state(op)
    r1, J1 = np.asarray(op.residual(u0)), np.asarray(op.jacobian(u0).todense())
    monkeypatch.setattr(fn, "_MERGE_SHARED_KERNELS", [False])
    op2 = _thermo_viscoplastic()._op
    r2, J2 = np.asarray(op2.residual(u0)), np.asarray(op2.jacobian(u0).todense())
    assert np.abs(J1).max() > 1.0 and np.abs(r1).max() > 1e-3  # a plastic state, not a trivial one
    np.testing.assert_allclose(r1, r2, rtol=0, atol=1e-13 * np.abs(r2).max())
    np.testing.assert_allclose(J1, J2, rtol=0, atol=1e-13 * np.abs(J2).max())


def test_equations_that_share_no_costly_node_keep_their_own_kernels():
    import jno.utils.solver.fem_native as fn

    op = _thermo_viscoplastic(heat_reads_the_return_map=False)._op
    jax.make_jaxpr(lambda u: op.jacobian(u))(_probe_state(op))
    kernels = fn._ASSEMBLY_STATS["volume_kernels"][-1]
    assert all(len(k) == 1 for k in kernels), kernels  # one kernel per test field
    op = _thermo_viscoplastic()._op
    jax.make_jaxpr(lambda u: op.jacobian(u))(_probe_state(op))
    kernels = fn._ASSEMBLY_STATS["volume_kernels"][-1]
    # the force balance and the heat source dg*q share the root; the heat equation's own pieces
    # (th*q, k grad th . grad q) read no costly node and keep their kernel
    assert sorted(kernels) == [(0, 1), (1,)], kernels


def _two_states_one_root():
    """A plane viscoplastic strip on a load path: the plastic strain and the accumulated plastic strain both
    advance with the multiplier ``dg`` of one per-point ``root``."""
    d = jno.shape.rect(0.0, 0.0, 2.0, 1.0, size=0.34).domain(tau=(0.0, 1.0, 3))
    co = d.variable("interior", split=True)
    X, tau = [co[0], co[1]], co[-1]
    left, right = d.variable("left", split=True)[:2], d.variable("right", split=True)[:2]
    u, phi = d.fem_symbols(value_shape=(2,), names=("u", "phi"))
    ep, _ = d.fem_symbols(value_shape=(2, 2))
    al, _ = d.fem_symbols()
    s_tr = 2.0 * (dev(sym(jac(u, X))) - ep.i(-1))
    nrm = sqrt(inner(s_tr, s_tr, 2) + 1e-30)
    dg = n.root(lambda g: g - 0.5 * maximum(nrm - 2.0 * g - 0.01 * (1.0 + al.i(-1)), 0.0) ** 2, x0=0.0)
    nd = s_tr / nrm
    sig = 3.0 * trace(sym(jac(u, X))) * I2 + s_tr - 2.0 * dg * nd
    return jno.fem(
        [
            inner(sig, jac(phi, X), 2),
            ep.evolves(ep.i(-1) + dg * nd),
            al.evolves(al.i(-1) + dg),
            u(*left) - (0.0, 0.0),
            u(*right)[0] - 0.05 * tau,
            u(*right)[1] - 0.0,
        ]
    )


def test_two_states_updated_from_one_root_trace_it_once(monkeypatch):
    import jno.utils.solver.fem_native as fn

    def loops_and_values():
        op = _two_states_one_root()._op
        u0 = _probe_state(op)
        bufs = {k: jnp.zeros(s["shape"]) for k, s in op.history_specs.items()}
        args = {"__history__": bufs, "__surface_history__": {}, "__loadpath__": {}, "__tau_prev__": jnp.asarray(0.0)}
        f = lambda u: op.state_readout(u, jnp.asarray(0.5), args)  # noqa: E731
        named = {op.history_specs[k]["name"]: np.asarray(v) for k, v in f(u0).items()}  # keys differ per build
        return _count(jax.make_jaxpr(f)(u0).jaxpr, "while"), named

    merged, a = loops_and_values()
    monkeypatch.setattr(fn, "_MERGE_SHARED_KERNELS", [False])
    split, b = loops_and_values()
    assert (merged, split) == (1, 2), (merged, split)
    assert a.keys() == b.keys() and max(np.abs(v).max() for v in a.values()) > 1e-4  # a plastic update
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=0, atol=1e-14)
