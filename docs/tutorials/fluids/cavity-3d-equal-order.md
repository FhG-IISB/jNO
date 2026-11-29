# Equal-order flow in 3-D: the lid-driven cube

<span class="tutorial-tag">FEM</span> [:material-download: `cavity_3d_equal_order.py`](cavity_3d_equal_order.py){ .tutorial-download download="cavity_3d_equal_order.py" }

A cube of fluid whose lid slides sideways: the lid-driven cavity in three dimensions. Equal-order P1/P1 elements
with SUPG/PSPG stabilisation solve it, and the inf-sup stable Taylor–Hood pair checks the answer. In 3-D the
equal-order pair matters: a P2 tetrahedron carries 10 nodes to P1's 4, so Taylor–Hood needs about five times the
unknowns on the same mesh.

![Speed in the 3-D lid-driven cavity at Re = 100 on two planes through the unit cube, in viridis from dark purple at rest to yellow under the lid, with white in-plane streamlines: on the plane y = 1/2 (left) one large clockwise vortex under the moving lid, on the plane z = 3/4 (right) the flow turning around in the horizontal plane.](cavity_3d_equal_order.png)

The stabilised P1/P1 solution on a $20^3$ cube: the speed on two planes, with in-plane streamlines. The lid moves
in $+x$, tapered to zero on its edges.

## The problem

Steady incompressible Navier–Stokes at $\mathrm{Re}=100$ in the unit cube:

$$(\mathbf u\!\cdot\!\nabla)\mathbf u - \nu\Delta\mathbf u + \nabla p = 0,\qquad \nabla\!\cdot\mathbf u = 0,$$

with the lid velocity $u_x=16^2\,x^2(1-x)^2\,y^2(1-y)^2$ and no slip on the other walls. The stabilised form adds
the momentum residual $\mathbf r_m$, weighted by $\tau$, to both equations:

$$\tau = \left(\mathbf u\cdot G\,\mathbf u + C_I\,\nu^2\,G\!:\!G\right)^{-1/2},$$

with $G$ the cell metric tensor.

## The jNO code

The formulation is the [2-D one](navier-stokes-stabilised-2d.md) with a longer coordinate list. `d.cell_metric` is
a $3\times3$ tensor here, and nothing in the stabilisation is dimension-specific:

```python
G = d.cell_metric  # (3, 3) per quadrature point in 3-D: the symbol is dimension-generic
tau = jno.lag((dot(u, dot(G, u)) + C_I * nu**2 * ddot(G, G)) ** -0.5)
r_m = adv(u, u) - nu * jno.np.laplacian(u, [x, y, z]) + grad(p)  # the VECTOR Laplacian, in 3-D
momentum = momentum + tau * dot(adv(v, u), r_m)  # SUPG (+)
continuity = continuity - tau * dot(grad(q), r_m)  # PSPG (-)
```

The same function builds both discretisations, `order=1, stabilised=True` and `order=2, stabilised=False`, and
$\mathrm{Re}=100$ is reached by continuation in $\nu$.

## Result

On a structured $6^3$ cube the vertical centre-line carries nodes of both velocity spaces, so the two solutions
are compared without interpolation:

| | unknowns |
|---|---|
| stabilised P1/P1 | 1,372 |
| Taylor–Hood P2/P1 | 6,934 |

The centre-line $u_x$ of the two differs by at most 0.036, 3.3 % of the profile range, at a fifth of the unknowns.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/fluids/cavity_3d_equal_order.py:code"
    ```
