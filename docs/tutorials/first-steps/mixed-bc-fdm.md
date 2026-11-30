# Mixed boundary conditions

<span class="tutorial-tag">FDM</span> [:material-download: `mixed_bc_fdm.py`](mixed_bc_fdm.py){ .tutorial-download download="mixed_bc_fdm.py" }

A plate held at zero on its bottom edge, insulated on its sides, and cooled by convection to a surrounding
temperature of 3 on its top: Dirichlet, Neumann and Robin conditions in one problem.

![The steady temperature on the unit square in viridis, rising with y from 0 at the bottom edge to 1 at the top edge, with black heat-flux streamlines running straight down.](mixed_bc_fdm.png)

The colour is the computed temperature, the streamlines the heat flux $-\nabla u$.

## The problem

Steady conduction on the unit square with the manufactured solution $u^\*=y^2$, so $-\Delta u=-2$:

| edge | condition |
|---|---|
| bottom ($y=0$) | Dirichlet $u = 0$ |
| top ($y=1$) | Robin $\partial_n u + (u - 3) = 0$ |
| left / right | Neumann $\partial_n u = 0$ |

## The jNO code

The outward normal of an edge comes with its points (`normals=True`). Bind the field to the edge and `.d(n)` is
the normal derivative; Neumann and Robin conditions are then ordinary terms in the list:

```python
nl, nr, nt = (d.variable(side, normals=True) for side in ("left", "right", "top"))  # outward normals
ui, ul, ur, ut = u.bind(x=x, y=y), u.bind(x=xl, y=yl), u.bind(x=xr, y=yr), u.bind(x=xt, y=yt)

ul.d(nl) - 0.0,  # Neumann, left
ur.d(nr) - 0.0,  # Neumann, right
ut.d(nt) + 1.0 * (ut - 3.0),  # Robin, top: convection to u_inf = 3 with alpha = 1
```

A corner node shared by two flux edges has no single normal, so it takes the interior equation.

## Result

| mesh size | nodes | rel. $L^2$ error |
|---|---|---|
| 0.05 | 514 | $4.5\times10^{-4}$ |
| 0.025 | 1931 | $1.5\times10^{-4}$ |

The interior stencil is exact for a quadratic, so the error comes from the one-sided stencils on the flux edges.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/mixed_bc_fdm.py:code"
    ```
