# The Sod shock tube

<span class="tutorial-tag">FVM</span> [:material-download: `sod_shock_tube_fvm.py`](sod_shock_tube_fvm.py){ .tutorial-download download="sod_shock_tube_fvm.py" }

The Euler equations of an ideal gas as the flux of a vector unknown $(\rho, \rho u, E)$, with no Euler-specific code.

![Density, velocity and pressure along the tube as stacked panels, animated from the initial jump at x = 0.5 to t = 0.2: a rarefaction fan moving left, a contact and a shock moving right, each computed curve in orange close to the thin dashed exact Riemann solution.](sod_shock_tube_fvm.gif)

The animation shows the Roe-flux solution on $200$ cells at $101$ saved times; the thin dashed lines are the exact Riemann solution of the same initial jump.

## Result

At $h = 0.005$ the density $L^1$ error against the exact Riemann solution is $5.7\times10^{-3}$ with Rusanov and $4.5\times10^{-3}$ with Roe, the contact sharper with Roe. The density stays in $[0.125, 1]$ and the mass is constant to $10^{-12}$.

## The script

```python
--8<-- "tutorials/fluids/sod_shock_tube_fvm.py:code"
```

## What to notice

- The flux is written as a stacked vector, `jnn.stack([...], axis=-1)`, with one row of components per point.
- Every numerical flux reads the Jacobian of the flux you write: Rusanov uses its spectral radius, HLL its extreme eigenvalues, and Roe the matrix $|A| = \sqrt{A^2 + \delta^2 I}$.
- With no boundary condition, the ends are plain outflow.

See [Finite Volume Method](../../methods/fvm.md) for how each term is read.
