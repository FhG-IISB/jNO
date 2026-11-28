# Mixed boundary conditions

<span class="tutorial-tag">FDM</span> [:material-download: `mixed_bc_fdm.py`](mixed_bc_fdm.py){ .tutorial-download download="mixed_bc_fdm.py" }

Dirichlet, Neumann, and Robin conditions on the same problem — steady conduction on the unit square
with the manufactured field $u^\* = y^2$ (so $-\Delta u = -2$):

| edge          | condition                                          |
| ------------- | -------------------------------------------------- |
| bottom ($y=0$) | Dirichlet $u = 0$                                 |
| top ($y=1$)    | Robin $\partial_n u + (u - 3) = 0$                |
| left / right   | Neumann $\partial_n u = 0$ (insulated)           |

![The steady temperature on the unit square in viridis, rising with y from 0 at the bottom edge to 1 at the top edge, with black heat-flux streamlines running straight down.](mixed_bc_fdm.png)

The streamlines trace the heat flux $-\nabla u$, derived from the computed nodal field (the gradient of the P1 field, constant on each triangle); the colour is the computed $u$.

## Result

On a mesh of size $0.025$ (1931 nodes, a few seconds on a CPU) the recovered field matches $u^\* = y^2$ to
rel-$L^2 \approx 1.5\times10^{-4}$; the coarser size $0.05$ (514 nodes) gives $4.5\times10^{-4}$.
Because the interior field is a quadratic (so the interior FD residual is essentially exact), the
error lives almost entirely at the boundaries: the one-sided Neumann/Robin edge stencils and the
corner PDE-fallback set the accuracy. Under refinement the error trends down, but **not** at a clean
$O(h^2)$ rate: in a sweep of eight mesh sizes ($h$ from 0.07 to 0.019) it fell from $2.4\times10^{-3}$
to $7.6\times10^{-5}$, but not monotonically ($4.0\times10^{-4}$, $2.7\times10^{-4}$, then $4.5\times10^{-4}$
at $h = 0.043,\ 0.038,\ 0.033$), since each unstructured mesh re-samples the boundary stencils.

## Flux conditions are written with the edge's own tags

Get the outward normal from `domain.variable(region, normals=True)`, bind the field to the edge, and
take its normal derivative. Neumann, Robin and nonlinear flux conditions are the same mechanism: the
term is the boundary node's equation, with $\partial_n u$ taken by a one-sided stencil:

```python
nl, nr, nt = (d.variable(side, normals=True) for side in ("left", "right", "top"))  # outward normals
ui, ul, ur, ut = u.bind(x=x, y=y), u.bind(x=xl, y=yl), u.bind(x=xr, y=yr), u.bind(x=xt, y=yt)

ul.d(nl) - 0.0,  # Neumann, left
ur.d(nr) - 0.0,  # Neumann, right
ut.d(nt) + 1.0 * (ut - 3.0),  # Robin, top: convection to u_inf = 3 with alpha = 1
```

## What to notice

- **Any mix** of Dirichlet / Neumann / Robin on different edges composes in one list — no special BC
  objects.
- A flux condition binds the field to *that edge* (`ur = u.bind(x=xr, y=yr)`) and uses it for both the
  flux term and any value term, so the whole edge equation reads from one set of boundary tags.
- Corner nodes shared by two flux edges have no single outward normal, so they fall back to the
  interior PDE residual (give a corner a Dirichlet value if it needs anchoring).
- The recovered field matches $u^\* = y^2$ to the FD-discretization accuracy
  (rel-$L^2 \approx 1.5\times10^{-4}$ on the mesh used here).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/mixed_bc_fdm.py:code"
    ```
