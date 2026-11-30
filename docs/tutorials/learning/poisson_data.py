"""Exact (forcing, solution) pairs for -Δu = f on the unit square with u = 0 on the boundary, and the batched jNO
domain that carries them: random sine series, so the solution is known in closed form (no solver, no noise)."""

import numpy as np

import jno


def cell_centered_grid(grid_size: int):
    """1D and 2D cell-centered coordinates on [0, 1]."""
    x1d = (np.arange(grid_size, dtype=np.float32) + 0.5) / grid_size
    xg, yg = np.meshgrid(x1d, x1d, indexing="ij")
    return x1d, xg, yg


def generate_poisson_data(
    n_samples: int, grid_size: int, n_modes: int, alpha: float, seed: int, forcing_scale: float = 4.0
):
    """Forcing and solution arrays of shape (n_samples, grid, grid, 1).

    f = sum c_km sin(kπx) sin(mπy) with c_km ~ N(0, 1) (k² + m²)^(-alpha/2); then u has the coefficients c_km / (π² (k² + m²)).
    """
    x1d, _, _ = cell_centered_grid(grid_size)
    modes = np.arange(1, n_modes + 1)
    sines = np.stack([np.sin(m * np.pi * x1d) for m in modes], axis=1).astype(np.float32)  # (grid, n_modes)
    k2 = (modes[:, None] ** 2 + modes[None, :] ** 2).astype(np.float32)

    c = (
        np.random.default_rng(seed).standard_normal((n_samples, n_modes, n_modes)).astype(np.float32)
        * k2 ** (-alpha / 2)
        * forcing_scale
    )
    synthesise = lambda a: np.einsum("nkm,ik,jm->nij", a, sines, sines)[..., None]  # noqa: E731
    return synthesise(c), synthesise(c / (k2 * np.pi**2))


def build_domain_from_arrays(forcing: np.ndarray, solution: np.ndarray, grid_size: int):
    """A batched jNO domain (one structured grid per sample) carrying the arrays as variables `_f` and `_u`."""
    if forcing.shape != solution.shape:
        raise ValueError(f"forcing and solution must have identical shapes, got {forcing.shape} and {solution.shape}")
    base = jno.shape.rect(0.0, 0.0, 1.0, 1.0).structured(n=grid_size - 1).domain(compute_mesh_connectivity=True)
    domain = forcing.shape[0] * base
    domain.variable("interior")
    domain.variable("_f", forcing[:, np.newaxis, np.newaxis, :, :, :])
    domain.variable("_u", solution[:, np.newaxis, np.newaxis, :, :, :])
    return domain
