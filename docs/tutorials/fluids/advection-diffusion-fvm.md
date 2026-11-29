# Advection–diffusion and limiters

<span class="tutorial-tag">FVM</span> [:material-download: `advection_diffusion_fvm.py`](advection_diffusion_fvm.py){ .tutorial-download download="advection_diffusion_fvm.py" }

A fluid carries a concentration towards a wall faster than diffusion can spread it, so all the change is
squeezed into a thin boundary layer at the wall. On a grid too coarse to resolve that layer, what does each
finite-volume scheme do with it?

![Cell values of the boundary layer next to x = 1 on 20 cells, for five schemes against the exact solution as a thin dashed curve. Left: the first-order scheme smears the layer over several cells and the unlimited second-order scheme undershoots below zero in the last cell. Right: van Albada, minmod and HLL with van Leer stay between 0 and 1.](advection_diffusion_fvm.png)

One marker per cell centre, for $0.7\le x\le1$, against the exact solution (dashed). The 20 cells are five times
wider than the layer.

## The problem

$$u' - \varepsilon u'' = 0\quad\text{on }(0,1),\qquad u(0)=0,\quad u(1)=1,\qquad \varepsilon=0.01,$$

with the exact solution $u=(e^{x/\varepsilon}-1)/(e^{1/\varepsilon}-1)$. The cell Péclet number is 2.5.

## The jNO code

The convection is written in divergence form, and the scheme rides on the outer derivative, as a `jno.fd(...)`
stencil does. Five schemes are one dictionary:

```python
schemes = {
    "first order": jno.fv(recon="none"),
    "unlimited": jno.fv(limiter=None),
    "van Albada": jno.fv(),
    "minmod": jno.fv(limiter="minmod"),
    "HLL + van Leer": jno.fv(flux="hll", limiter="vanleer"),
}
for name, scheme in schemes.items():
    prob = jno.fvm([ui.d(x, scheme=scheme) - EPS * ui.xx, u(xl) - 0.0, u(xr) - 1.0])
```

The default Rusanov flux is exact upwinding for a linear flux, and the default van Albada limiter is smooth, so
Newton converges on the steady problem.

## Result

The unlimited second-order reconstruction undershoots to $-0.09$. First order, van Albada, minmod and HLL with
van Leer all stay in $[0,1]$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/advection_diffusion_fvm.py:code"
    ```
