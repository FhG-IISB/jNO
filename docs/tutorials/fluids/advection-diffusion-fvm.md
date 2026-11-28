# Advection–diffusion and limiters

<span class="tutorial-tag">FVM</span> [:material-download: `advection_diffusion_fvm.py`](advection_diffusion_fvm.py){ .tutorial-download download="advection_diffusion_fvm.py" }

A boundary layer at a cell Péclet number of 2.5: $u' - 0.01u'' = 0$, $u(0) = 0$, $u(1) = 1$, with the numerical fluxes and limiters of `jno.fv`.

![Cell values of the boundary layer next to x = 1 on 20 cells, for five schemes against the exact solution as a thin dashed curve. Left: the first-order scheme smears the layer over several cells and the unlimited second-order scheme undershoots below zero in the last cell. Right: van Albada, minmod and HLL with van Leer stay between 0 and 1.](advection_diffusion_fvm.png)

The figure draws the cell values as they are, one marker per cell centre (`prob.centroids`), for $0.7 \le x \le 1$; the dashed curve is the exact solution $(e^{x/\varepsilon} - 1)/(e^{1/\varepsilon} - 1)$ of the continuous problem. The grid has $20$ cells of width $0.05$, five times the layer width, so no scheme resolves the layer: the question is what each one does with it.

## Result

The unlimited second-order reconstruction undershoots to $-0.09$. First order, van Albada, minmod and HLL with van Leer all stay in $[0, 1]$.

## The script

```python
--8<-- "tutorials/fluids/advection_diffusion_fvm.py:code"
```

## What to notice

- The convective term is written in divergence form, `ui.d(x, scheme=jno.fv(...))`. The scheme rides on the outer derivative, like a `jno.fd(...)` stencil.
- Rusanov (the default) is exact upwinding for a linear flux; with `recon="none"` it is first order.
- The default van Albada limiter is smooth, so Newton converges on a steady problem. Use minmod or Barth-Jespersen for explicit marches.

See [Finite Volume Method](../../methods/fvm.md) for how each term is read.
