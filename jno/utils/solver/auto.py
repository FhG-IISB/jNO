"""Automatic linear solver and preconditioner selection from assembled operators.

When a user calls ``solve()`` without specifying ``linear=`` (and optionally ``precond=``), jNO probes the
assembled sparse operator once on the host (~0.3–1 ms for small/medium systems, zero JAX compilation) and
picks both a linear solver and a preconditioner suited to the system's numerical structure, size, dimension,
solve phase, and available hardware backends.

Why host SciPy rather than JAX:
    Operators are assembled on the host (``_host_assembly_scope``), so converting a concrete BCOO to SciPy
    CSR is zero-copy and avoids triggering JAX compilation or ``matvec_format`` timing before the solver is
    even chosen (which would waste ~0.5–1.5 s when a direct solver is picked).

Differentiability & tracing:
    Selection always runs eagerly outside ``jit``/``grad``; the chosen ``(linear, precond)`` specs are
    passed as static configuration into the normal slot composer (``solver_api.py``), so every solve
    inherits ``custom_linear_solve`` / ``custom_root``, ``jit``, and ``vmap`` unchanged. When an operator
    is only available as a tracer, selection falls back cleanly to size, dimension, and symbolic symmetry
    metadata without reading values.

Opt out with ``jno.setup(..., auto_solver=False)`` or ``[jno] auto_solver = false`` in ``.jno.toml``.
"""

from __future__ import annotations

import functools
import logging
import time
from dataclasses import dataclass
from typing import Any

import jax
import numpy as np
import scipy.sparse as sp

__all__ = [
    "MatrixProfile",
    "auto_solver_enabled",
    "probe_matrix",
    "select_for_fem",
    "select_for_operator",
    "select_solver",
    "set_auto_solver",
]

_LOG = logging.getLogger("jno")

#: Global toggle controlled by ``jno.setup(auto_solver=...)`` / ``[jno] auto_solver``.
_AUTO_SOLVER: bool = True

#: Thresholds grounded in jNO's measured direct vs iterative crossovers.
_TINY_DENSE_N = 500
_STRICT_DIAG_DOM_THRESHOLD = 1.15  # strictly > 1 (acute P1 Laplacians have dd == 1.00 identically)
_WELL_COND_KAPPA = 25.0  # 12-step Lanczos is reliable for genuinely small kappa, not large kappa
_DIRECT_MAX_N_2D = 150_000
_DIRECT_MAX_N_3D = 35_000
_DIRECT_MAX_NNZ_3D = 2_000_000
_DIRECT_MAX_N_DEFAULT = 50_000
_PARDISO_REFACTOR_3D_N = 15_000
_PARDISO_INDEF_MAX_N = 150_000
_LANCZOS_STEPS = 12


def set_auto_solver(enabled: bool) -> None:
    """Enable or disable automatic solver/preconditioner selection (``jno.setup(auto_solver=...)``)."""
    global _AUTO_SOLVER
    _AUTO_SOLVER = bool(enabled)


def auto_solver_enabled() -> bool:
    """Whether automatic solver/preconditioner selection is active."""
    return _AUTO_SOLVER


@dataclass(frozen=True)
class MatrixProfile:
    """Cheap O(nnz) structural and spectral summary of an assembled linear operator."""

    n: int
    nnz: int
    nnz_per_row: float
    dim: int | None
    complex_n: int | None
    is_symmetric: bool
    is_complex_symmetric: bool
    is_spd: bool
    has_zero_diag: bool
    has_mixed_diag_sign: bool
    diag_dominance: float
    lam_min_est: float | None
    lam_max_est: float | None
    kappa_est: float | None
    probe_ms: float


@functools.lru_cache(maxsize=1)
def _has_pardiso() -> bool:
    try:
        import pypardiso  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=1)
def _has_pyamg() -> bool:
    try:
        import pyamg  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


@functools.lru_cache(maxsize=1)
def _has_jaxamg() -> bool:
    try:
        import jaxamg  # noqa: F401

        return True
    except Exception:  # noqa: BLE001
        return False


def _available_backends() -> dict[str, Any]:
    """Snapshot of the active device and installed sparse backends."""
    from .linear import _cudss_available
    from .placement import solve_device

    dev = solve_device()
    platform = dev.platform
    x64 = bool(jax.config.jax_enable_x64)
    cudss = x64 and platform == "gpu" and _cudss_available()
    pardiso = _has_pardiso()
    amg = (_has_jaxamg() if platform == "gpu" else False) or _has_pyamg()
    vram_bytes = None
    if platform == "gpu":
        try:
            vram_bytes = dev.memory_stats().get("bytes_limit")
        except Exception:  # noqa: BLE001
            vram_bytes = None
    return {
        "platform": platform,
        "x64": x64,
        "cudss": cudss,
        "pardiso": pardiso,
        "amg": amg,
        "vram_bytes": vram_bytes,
    }


def _is_concrete(A: Any) -> bool:
    if A is None or getattr(A, "matrix_free", False):
        return False
    if hasattr(A, "data") and hasattr(A, "indices"):
        return not (isinstance(A.data, jax.core.Tracer) or isinstance(A.indices, jax.core.Tracer))
    if hasattr(A, "shape") and not isinstance(A, jax.core.Tracer):
        return True
    return False


def _to_scipy_csr(A: Any) -> sp.csr_matrix | None:
    """Convert a concrete 2-D BCOO or dense array to SciPy CSR on the host."""
    if not _is_concrete(A):
        return None
    if hasattr(A, "shape") and len(A.shape) != 2:
        return None
    n, m = int(A.shape[0]), int(A.shape[1])
    if n != m or n == 0:
        return None
    if hasattr(A, "data") and hasattr(A, "indices"):
        idx = np.asarray(A.indices)
        if idx.ndim != 2 or idx.shape[1] != 2:
            return None
        dat = np.asarray(A.data)
        if np.iscomplexobj(dat):
            return None
        dat = dat.astype(np.float64, copy=False)
        r, c = idx[:, 0], idx[:, 1]
        valid = (r >= 0) & (r < n) & (c >= 0) & (c < n)
        M = sp.coo_matrix((dat[valid], (r[valid], c[valid])), shape=(n, n)).tocsr()
        M.sum_duplicates()
        return M
    arr = np.asarray(A)
    if np.iscomplexobj(arr):
        return None
    return sp.csr_matrix(arr.astype(np.float64, copy=False))


def probe_matrix(
    A: Any,
    *,
    dim: int | None = None,
    complex_n: int | None = None,
    symbolic_symmetric: bool = False,
    run_lanczos: bool = True,
) -> MatrixProfile | None:
    """Probe a concrete 2-D assembled operator in O(nnz) on the host.

    Returns ``None`` if ``A`` is traced, matvec-only, non-square, or empty.
    """
    t0 = time.perf_counter()
    M = _to_scipy_csr(A)
    if M is None:
        return None

    n = int(M.shape[0])
    nnz = int(M.nnz)
    nnz_per_row = nnz / max(n, 1)

    diag = M.diagonal()
    abs_diag = np.abs(diag)
    max_diag = float(abs_diag.max()) if n > 0 else 0.0
    zero_thresh = 1e-12 * max(max_diag, 1.0)
    has_zero_diag = bool(np.any(abs_diag <= zero_thresh))
    has_mixed_diag_sign = bool(np.any(diag > zero_thresh) and np.any(diag < -zero_thresh))

    abs_row_sum = np.asarray(np.abs(M).sum(axis=1)).ravel()
    off_sum = np.maximum(abs_row_sum - abs_diag, 0.0)
    non_trivial = off_sum > 1e-14 * max(max_diag, 1.0)
    if np.any(non_trivial):
        diag_dominance = float(np.min(abs_diag[non_trivial] / off_sum[non_trivial]))
    else:
        diag_dominance = float("inf")

    rng = np.random.default_rng(0)
    is_complex_symmetric = False
    if complex_n is not None and 2 * complex_n == n:
        # Fused real-equivalent block [[R, -I], [I, R]]: complex symmetric iff R = R^T and I = I^T.
        xr = rng.choice((-1.0, 1.0), size=complex_n)
        v = np.concatenate([xr, np.zeros(complex_n)])
        Av = M @ v
        ATv = M.T @ v
        err_r = float(np.linalg.norm(Av[:complex_n] - ATv[:complex_n]))
        err_i = float(np.linalg.norm(Av[complex_n:] + ATv[complex_n:]))
        is_complex_symmetric = max(err_r, err_i) / (float(np.linalg.norm(Av)) + 1e-30) < 1e-10
        is_symmetric = False
    elif symbolic_symmetric:
        is_symmetric = True
    else:
        x = rng.choice((-1.0, 1.0), size=n)
        Ax = M @ x
        ATx = M.T @ x
        is_symmetric = float(np.linalg.norm(Ax - ATx)) / (float(np.linalg.norm(Ax)) + 1e-30) < 1e-10

    lam_min = lam_max = kappa = None
    all_pos_diag = (not has_zero_diag) and (not has_mixed_diag_sign) and bool(np.all(diag > zero_thresh))
    is_spd = False

    if run_lanczos and is_symmetric and not has_zero_diag and not has_mixed_diag_sign and n > 2:
        sign = 1.0 if all_pos_diag else -1.0
        inv_sqrt_d = 1.0 / np.sqrt(np.maximum(sign * diag, zero_thresh))
        steps = min(_LANCZOS_STEPS, n)
        q = rng.standard_normal(n)
        q /= np.linalg.norm(q) + 1e-30
        q_prev = np.zeros(n)
        beta = 0.0
        alphas: list[float] = []
        betas: list[float] = []
        for _ in range(steps):
            w = inv_sqrt_d * (sign * (M @ (inv_sqrt_d * q)))
            if beta > 0.0:
                w = w - beta * q_prev
            alpha = float(np.dot(q, w))
            w = w - alpha * q
            beta_next = float(np.linalg.norm(w))
            alphas.append(alpha)
            if beta_next < 1e-14:
                break
            betas.append(beta_next)
            q_prev = q
            q = w / beta_next
            beta = beta_next
        m = len(alphas)
        T = np.diag(alphas)
        if m > 1:
            T += np.diag(betas[: m - 1], 1) + np.diag(betas[: m - 1], -1)
        eigs = np.linalg.eigvalsh(T)
        lam_min, lam_max = float(eigs[0]), float(eigs[-1])
        if lam_min > 0.0:
            kappa = lam_max / lam_min
            # CG requires positive-definite A (not negative-definite -A).
            is_spd = all_pos_diag
    elif is_symmetric and all_pos_diag and diag_dominance >= 1.0:
        is_spd = True

    probe_ms = (time.perf_counter() - t0) * 1e3
    return MatrixProfile(
        n=n,
        nnz=nnz,
        nnz_per_row=nnz_per_row,
        dim=dim,
        complex_n=complex_n,
        is_symmetric=is_symmetric,
        is_complex_symmetric=is_complex_symmetric,
        is_spd=is_spd,
        has_zero_diag=has_zero_diag,
        has_mixed_diag_sign=has_mixed_diag_sign,
        diag_dominance=diag_dominance,
        lam_min_est=lam_min,
        lam_max_est=lam_max,
        kappa_est=kappa,
        probe_ms=probe_ms,
    )


def _krylov_for_precond(
    profile: MatrixProfile | None,
    precond: Any,
    *,
    mode: str,
    tol: float | None,
    symbolic_symmetric: bool = False,
    complex_n: int | None = None,
):
    """Pick the matching Krylov solver when the caller supplied ``precond=`` but left ``linear=None``."""
    from ... import solve as _solve

    kw = {} if tol is None else {"tol": tol}
    # Inexact/variable preconditioners (inner Krylov, FGMRES-style) need fgmres.
    if getattr(precond, "inexact", False) or type(precond).__name__ in ("_Inner", "_Saddle", "_LSC", "_PCD"):
        return _solve.fgmres(**kw), "variable/block preconditioner"

    is_complex = (profile.complex_n is not None) if profile is not None else (complex_n is not None)
    if is_complex:
        if profile is not None and profile.is_complex_symmetric and getattr(precond, "complex_ok", False):
            return _solve.cocg(**kw), "complex symmetric with complex-capable preconditioner"
        return _solve.gmres(**kw), "complex system"

    is_spd = profile.is_spd if profile is not None else False
    is_sym = profile.is_symmetric if profile is not None else symbolic_symmetric
    if is_spd and mode != "nonlinear":
        return _solve.cg(**kw), "SPD with user preconditioner"
    if is_sym and mode != "nonlinear" and not getattr(precond, "nonsymmetric", False):
        if profile is not None and (profile.has_zero_diag or profile.has_mixed_diag_sign or (profile.lam_min_est or 1.0) <= 0):
            return _solve.minres(**kw), "symmetric indefinite with user preconditioner"
        return _solve.cg(**kw), "symmetric with user preconditioner"
    return _solve.gmres(**kw), "general system with user preconditioner"


def _pick_direct(
    *,
    dim: int | None,
    n: int,
    complex_n: int | None,
    is_complex_symmetric: bool,
    mode: str,
    backends: dict[str, Any],
    complex_native_ok: bool,
    prefer_cpu_ram: bool = False,
):
    """Choose the best direct backend given hardware, phase, and problem structure."""
    from ... import solve as _solve

    cudss = backends["cudss"] and not prefer_cpu_ram
    pardiso = backends["pardiso"]

    if complex_n is not None:
        if is_complex_symmetric and cudss:
            return _solve.lu(backend="cudss"), "complex symmetric LDL^T (cuDSS)"
        if pardiso and complex_native_ok:
            return _solve.lu(backend="pardiso"), "complex native MKL PARDISO"
        if cudss:
            return _solve.lu(backend="cudss"), "GPU direct (cuDSS)"
        return _solve.lu(backend="host"), "CPU SuperLU"

    if mode in ("nonlinear", "transient_var") and dim == 3 and n > _PARDISO_REFACTOR_3D_N and pardiso:
        return _solve.lu(backend="pardiso"), "re-factorizing 3-D system (MKL PARDISO)"
    if cudss:
        return _solve.lu(backend="cudss"), "GPU direct (cuDSS)"
    if pardiso:
        return _solve.lu(backend="pardiso"), "CPU direct (MKL PARDISO)"
    return _solve.lu(backend="host"), "CPU direct (SuperLU)"


def _direct_budget_ok(n: int, nnz: int, dim: int | None, backends: dict[str, Any]) -> bool:
    """Whether sparse direct factorization is expected to be fast and fit in memory."""
    if dim == 2:
        return n <= _DIRECT_MAX_N_2D
    if dim == 3:
        if n > _DIRECT_MAX_N_3D or nnz > _DIRECT_MAX_NNZ_3D:
            return False
        vram = backends.get("vram_bytes")
        if backends.get("cudss") and vram is not None:
            # Conservative 3-D fill-in estimate (~80x nnz * 8 bytes); avoid VRAM exhaustion.
            if nnz * 80 * 8 > 0.4 * vram and not backends.get("pardiso"):
                return False
        return True
    return n <= _DIRECT_MAX_N_DEFAULT


def select_solver(
    profile: MatrixProfile | None,
    *,
    linear: Any = None,
    precond: Any = None,
    mode: str = "linear",
    sharded: bool = False,
    allow_direct: bool = True,
    allow_amg: bool = True,
    complex_native_ok: bool = True,
    tol: float | None = None,
    fallback_n: int | None = None,
    fallback_dim: int | None = None,
    fallback_complex_n: int | None = None,
    fallback_symmetric: bool = False,
    backends: dict[str, Any] | None = None,
) -> tuple[Any, Any, str | None]:
    """Select ``(linear, precond, reason)`` from a :class:`MatrixProfile` (or fallback metadata).

    Returns ``(linear, precond, None)`` unchanged if ``linear`` was explicitly provided by the caller.
    """
    if linear is not None:
        return linear, precond, None

    from ... import precond as _precond
    from ... import solve as _solve

    kw = {} if tol is None else {"tol": tol}
    backends = _available_backends() if backends is None else backends

    # Caller fixed precond= -> pick only the matching Krylov method.
    if precond is not None:
        lin, why = _krylov_for_precond(
            profile,
            precond,
            mode=mode,
            tol=tol,
            symbolic_symmetric=fallback_symmetric,
            complex_n=fallback_complex_n,
        )
        return lin, precond, why

    # Traced / matvec-only fallback (no concrete matrix available to probe).
    if profile is None:
        n = fallback_n or 0
        dim = fallback_dim
        cplx_n = fallback_complex_n
        if sharded or not allow_direct:
            if fallback_symmetric and cplx_n is None and mode != "nonlinear":
                return _solve.cg(**kw), _precond.jacobi(), "traced/matrix-free symmetric"
            return _solve.bicgstab(**kw), _precond.jacobi(), "traced/matrix-free general"
        if 0 < n <= _TINY_DENSE_N and cplx_n is None:
            return _solve.dense(), None, f"tiny system (n={n})"
        est_nnz = n * (27 if dim == 3 else 9)
        if n > 0 and _direct_budget_ok(n, est_nnz, dim, backends):
            lin, why = _pick_direct(
                dim=dim,
                n=n,
                complex_n=cplx_n,
                is_complex_symmetric=bool(cplx_n and fallback_symmetric),
                mode=mode,
                backends=backends,
                complex_native_ok=complex_native_ok,
            )
            return lin, None, f"traced within direct budget · {why}"
        if fallback_symmetric and cplx_n is None and mode != "nonlinear":
            return _solve.cg(**kw), _precond.jacobi(), "traced large symmetric"
        return _solve.bicgstab(**kw), _precond.jacobi(), "traced general"

    n = profile.n
    dim = profile.dim

    # Multi-device sharded or matrix-free/non-direct caller: keep shardable Krylov + Jacobi.
    if sharded or not allow_direct:
        if profile.is_spd and mode != "nonlinear":
            return _solve.cg(**kw), _precond.jacobi(), "SPD (iterative/sharded)"
        if profile.is_symmetric and mode != "nonlinear" and not profile.has_zero_diag:
            return _solve.minres(**kw), _precond.jacobi(), "symmetric indefinite (iterative/sharded)"
        return _solve.bicgstab(**kw), _precond.jacobi(), "general (iterative/sharded)"

    # 1. Tiny system -> dense LAPACK (no sparse overhead).
    if n <= _TINY_DENSE_N and profile.complex_n is None:
        return _solve.dense(), None, f"tiny system (n={n})"

    # 2. Strictly diagonally dominant (e.g. small-dt transient M + dt*K) or genuinely tiny kappa.
    if (
        not profile.has_zero_diag
        and not profile.has_mixed_diag_sign
        and profile.complex_n is None
        and (
            profile.diag_dominance >= _STRICT_DIAG_DOM_THRESHOLD
            or (profile.is_spd and profile.kappa_est is not None and profile.kappa_est <= _WELL_COND_KAPPA and n > 2000)
        )
    ):
        if profile.is_spd and mode != "nonlinear":
            kstr = f", kappa~{profile.kappa_est:.1f}" if profile.kappa_est is not None else ""
            return _solve.cg(**kw), _precond.jacobi(), f"SPD well-conditioned (dd={profile.diag_dominance:.2f}{kstr})"
        return _solve.bicgstab(**kw), _precond.jacobi(), f"strictly diag-dominant (dd={profile.diag_dominance:.2f})"

    direct_ok = _direct_budget_ok(n, profile.nnz, dim, backends)

    # 3. Saddle-point / zero diagonal -> direct (Jacobi/AMG diverge on zero-diagonal blocks).
    if profile.has_zero_diag:
        prefer_cpu = (not direct_ok) and backends["pardiso"]
        lin, why = _pick_direct(
            dim=dim,
            n=n,
            complex_n=profile.complex_n,
            is_complex_symmetric=profile.is_complex_symmetric,
            mode=mode,
            backends=backends,
            complex_native_ok=complex_native_ok,
            prefer_cpu_ram=prefer_cpu,
        )
        return lin, None, f"saddle-point (zero diagonal) · {why}"

    # 4. Complex systems.
    if profile.complex_n is not None:
        if direct_ok:
            lin, why = _pick_direct(
                dim=dim,
                n=n,
                complex_n=profile.complex_n,
                is_complex_symmetric=profile.is_complex_symmetric,
                mode=mode,
                backends=backends,
                complex_native_ok=complex_native_ok,
            )
            return lin, None, f"complex within direct budget · {why}"
        if profile.is_complex_symmetric:
            return _solve.cocg(**kw), _precond.jacobi(), f"large complex symmetric (n={n})"
        return _solve.gmres(**kw), _precond.jacobi(), f"large complex nonsymmetric (n={n})"

    # 5. Symmetric indefinite.
    if profile.is_symmetric and not profile.is_spd:
        if direct_ok:
            lin, why = _pick_direct(
                dim=dim,
                n=n,
                complex_n=None,
                is_complex_symmetric=False,
                mode=mode,
                backends=backends,
                complex_native_ok=complex_native_ok,
            )
            return lin, None, f"symmetric indefinite · {why}"
        if backends["pardiso"] and n <= _PARDISO_INDEF_MAX_N:
            return _solve.lu(backend="pardiso"), None, f"large symmetric indefinite (n={n}) · MKL PARDISO"
        return _solve.minres(**kw), _precond.jacobi(), f"large symmetric indefinite (n={n})"

    # 6. Symmetric positive definite.
    if profile.is_spd:
        if direct_ok:
            lin, why = _pick_direct(
                dim=dim,
                n=n,
                complex_n=None,
                is_complex_symmetric=False,
                mode=mode,
                backends=backends,
                complex_native_ok=complex_native_ok,
            )
            return lin, None, f"SPD within direct budget · {why}"
        if allow_amg and backends["amg"]:
            amg_spec = _precond.amg(reuse=True) if mode == "transient_const" else _precond.amg()
            if mode == "nonlinear":
                return _solve.gmres(**kw), amg_spec, f"large nonlinear symmetric (n={n}) · AMG"
            return _solve.cg(**kw), amg_spec, f"large SPD (n={n}) · AMG"
        if mode == "nonlinear":
            return _solve.gmres(**kw), _precond.jacobi(), f"large nonlinear symmetric (n={n})"
        return _solve.cg(**kw), _precond.jacobi(), f"large SPD (n={n}, no AMG)"

    # 7. General nonsymmetric.
    if direct_ok:
        lin, why = _pick_direct(
            dim=dim,
            n=n,
            complex_n=None,
            is_complex_symmetric=False,
            mode=mode,
            backends=backends,
            complex_native_ok=complex_native_ok,
        )
        return lin, None, f"nonsymmetric within direct budget · {why}"
    if allow_amg and backends["amg"] and profile.diag_dominance >= 0.5:
        amg_spec = _precond.amg(reuse=True) if mode == "transient_const" else _precond.amg()
        return _solve.gmres(**kw), amg_spec, f"large nonsymmetric (n={n}) · AMG"
    return _solve.gmres(**kw), _precond.ilu(), f"large nonsymmetric (n={n}) · ILU"


def _log_decision(profile: MatrixProfile | None, linear: Any, precond: Any, reason: str | None) -> None:
    if reason is None:
        return
    lname = getattr(linear, "name", None) or type(linear).__name__
    pname = "none" if precond is None else (getattr(precond, "name", None) or type(precond).__name__.lstrip("_").lower())
    if profile is not None:
        dim_s = f"{profile.dim}D" if profile.dim is not None else "?D"
        _LOG.info(
            "auto-solver: %s dofs (%s, %.1f ms probe) -> %s + %s [%s]",
            f"{profile.n:,}",
            dim_s,
            profile.probe_ms,
            lname,
            pname,
            reason,
        )
    else:
        _LOG.info("auto-solver: -> %s + %s [%s]", lname, pname, reason)


def select_for_operator(
    A: Any,
    *,
    linear: Any = None,
    precond: Any = None,
    dim: int | None = None,
    complex_n: int | None = None,
    symbolic_symmetric: bool = False,
    mode: str = "linear",
    sharded: bool = False,
    allow_direct: bool = True,
    allow_amg: bool = True,
    complex_native_ok: bool = True,
    tol: float | None = None,
    fallback_n: int | None = None,
    log: bool = True,
) -> tuple[Any, Any]:
    """Probe ``A`` (if concrete) and return ``(linear, precond)``."""
    if linear is not None or not _AUTO_SOLVER:
        return linear, precond
    profile = probe_matrix(A, dim=dim, complex_n=complex_n, symbolic_symmetric=symbolic_symmetric)
    n_fb = fallback_n
    if n_fb is None and profile is None and A is not None and hasattr(A, "shape") and A.shape:
        n_fb = int(A.shape[0])
    lin, pre, reason = select_solver(
        profile,
        linear=linear,
        precond=precond,
        mode=mode,
        sharded=sharded,
        allow_direct=allow_direct,
        allow_amg=allow_amg,
        complex_native_ok=complex_native_ok,
        tol=tol,
        fallback_n=n_fb,
        fallback_dim=dim,
        fallback_complex_n=complex_n,
        fallback_symmetric=symbolic_symmetric,
    )
    if log:
        _log_decision(profile, lin, pre, reason)
    return lin, pre


def select_for_fem(
    fem: Any,
    *,
    linear: Any = None,
    precond: Any = None,
    nonlinear: Any = None,
    time: Any = None,
    x0: Any = None,
    shard: Any = None,
    has_values: bool = False,
) -> tuple[Any, Any]:
    """Select ``(linear, precond)`` for a :class:`FEM` problem, caching the decision on ``fem``."""
    if linear is not None or not _AUTO_SOLVER:
        return linear, precond

    from .placement import solve_device
    from .sharding import resolve_devices

    dev = solve_device()
    devices = resolve_devices(shard)
    sharded = len(devices) > 1

    # Respect explicit matrix-free nonlinear drivers (direct=False) or matrix-free forms.
    op = getattr(fem, "_op", None)
    if op is None:
        return linear, precond

    mode_raw = getattr(fem, "_mode", "linear")
    if mode_raw == "complex_transient":
        return linear, precond

    nl_direct = getattr(nonlinear, "direct", None) if nonlinear is not None else None
    allow_direct = nl_direct is not False
    if getattr(op, "matrix_free", False):
        allow_direct = False
    if isinstance(op, tuple) and getattr(op[0], "matrix_free", False):
        allow_direct = False

    dim = getattr(getattr(fem, "domain", None), "dimension", None)
    complex_n = getattr(fem, "_complex_n", None)
    sym_sym = False
    if mode_raw == "linear" and hasattr(fem, "_symmetric_operator"):
        sym_sym = bool(fem._symmetric_operator())

    # Cache key so repeat solves on the same FEM object do not re-probe or re-log.
    cache_key = (
        id(op),
        mode_raw,
        repr(precond),
        repr(nonlinear),
        repr(time),
        sharded,
        allow_direct,
        has_values,
        dev.platform,
        dev.id,
        bool(jax.config.jax_enable_x64),
    )
    cache = fem.__dict__.setdefault("_auto_solver_cache", {})
    if cache_key in cache:
        return cache[cache_key]

    A_probe = None
    sel_mode = "linear"
    n_fallback = getattr(fem, "n_dofs", None)
    complex_native_ok = (
        complex_n is not None
        and getattr(fem, "_complex_legs", None) is not None
        and not has_values
        and isinstance(op, tuple)
    )

    if mode_raw == "linear":
        if isinstance(op, tuple):
            A_probe = op[0]
            if hasattr(A_probe, "shape") and A_probe.shape:
                n_fallback = int(A_probe.shape[0])
        else:
            # Parametric FemLinearSystem: no concrete matrix without parameter values.
            A_probe = None
            complex_native_ok = False
    elif mode_raw == "nonlinear":
        sel_mode = "nonlinear"
        jac_fn = getattr(op, "jacobian", None)
        if jac_fn is None or getattr(op, "matrix_free", False):
            allow_direct = False
        elif allow_direct:
            try:
                u_probe = None
                if x0 is not None and not isinstance(x0, jax.core.Tracer):
                    u_probe = np.asarray(x0).reshape(-1)
                elif n_fallback is not None:
                    u_probe = np.zeros(int(n_fallback), dtype=np.float64)
                if u_probe is not None:
                    with jax.ensure_compile_time_eval():
                        A_probe = jac_fn(jax.numpy.asarray(u_probe))
            except Exception:  # noqa: BLE001 — parametric/traced tangent falls back cleanly
                A_probe = None
    elif mode_raw == "transient":
        if getattr(op, "is_nonlinear", None) and op.is_nonlinear():
            sel_mode = "transient_var"
            # Nonlinear transient: probe step tangent if concrete, else fallback.
            A_probe = None
        else:
            const_op = (
                getattr(op, "operator_fn", None) is None
                and getattr(op, "mass_fn", None) is None
                and getattr(op, "A", None) is not None
                and getattr(op, "M", None) is not None
                and getattr(op, "dt", None) is not None
            )
            sel_mode = "transient_const" if const_op else "transient_var"
            if const_op:
                try:
                    from .solver_api import _add_step_operator

                    md = getattr(op, "metadata", None) or {}
                    scale = float(md.get("theta", 1.0)) * float(op.dt)
                    A_probe = _add_step_operator(op.M, op.A, scale)
                except Exception:  # noqa: BLE001
                    A_probe = None
            else:
                # Non-constant operator_fn: cannot form a static step matrix for direct lu().
                allow_direct = False
            if getattr(getattr(fem, "domain", None), "_fem_prefer_direct", False) and const_op:
                # C0/C1 vertex families (Hermite/Argyris/Morley): ill-conditioned mass; prefer direct.
                from ... import solve as _solve

                lin = _solve.lu()
                cache[cache_key] = (lin, None)
                _log_decision(None, lin, None, "C0/C1 vertex family (prefer direct)")
                return lin, None

    lin, pre = select_for_operator(
        A_probe,
        linear=linear,
        precond=precond,
        dim=dim,
        complex_n=complex_n,
        symbolic_symmetric=sym_sym,
        mode=sel_mode,
        sharded=sharded,
        allow_direct=allow_direct,
        complex_native_ok=complex_native_ok,
        fallback_n=int(n_fallback) if n_fallback is not None else None,
        log=True,
    )
    cache[cache_key] = (lin, pre)
    return lin, pre
