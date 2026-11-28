# Poisson in 2-D, four ways: FEM, FDM, FVM and spectral

<span class="tutorial-tag">FEM · FDM · FVM · spectral</span> [:material-download: `poisson_2d.py`](poisson_2d.py){ .tutorial-download download="poisson_2d.py" }

One problem, four discretisations. The Poisson equation $-\Delta u = f$ on the unit square with $u = 0$ on the
boundary, and the source chosen so that the solution is known exactly:
$u^\*(x,y) = \sin(2\pi x)\sin(3\pi y)$, $f = 13\pi^2 u^\*$. Finite elements solve the weak form; finite differences,
finite volumes and the spectral method read **one and the same strong-form term list**.

![The same solution, six lobes of alternating sign on a red-white-blue scale, drawn four times as each method computes it. FEM: a smooth field over a triangle mesh whose edges are drawn. FDM: one coloured dot per mesh node. FVM: one flat colour per triangle. Spectral: a smooth field with the grid lines of its 24 Chebyshev nodes per axis, which crowd towards the walls.](poisson_2d.png)

Each panel draws what its method computes: the P1 field over its triangles (FEM), one value per mesh node (FDM),
one average per cell (FVM), and the Chebyshev interpolant with the lines through its nodes (spectral).

## The weak form: finite elements

The unknown and its test function come from the domain; the gradient is written once:

```python
--8<-- "tutorials/first-steps/poisson_2d.py:fem"
```

Boundary conditions are terms in the same list, never separate objects. `prob.solve()` picks a solver for the
assembled system; the solver slots (`linear=jno.solve.cg()`, `precond=jno.precond.jacobi()`) choose one
explicitly, see [Choosing the solver](../../methods/solvers/index.md).

## The strong form: FDM, FVM and spectral

The other three take the strong form, $-(u_{xx}+u_{yy}) - f = 0$ in the interior and $u = 0$ on the boundary, and
they take it as one list. The only difference is which function reads it and what the unknown is:

```python
--8<-- "tutorials/first-steps/poisson_2d.py:strong"
```

- `jno.fdm` collocates the equation at the mesh nodes; `ui.xx` on a nodal field is a finite-difference
  second derivative.
- `jno.fvm` integrates every term over a control volume: `ui.xx + ui.yy` is read as a divergence, the face sum of
  the face gradient. The default is cell-centred, one value per triangle (`prob.centroids` says where);
  `centering="vertex"` builds median-dual volumes around the nodes instead.
- `jno.spectral` takes an unknown with `space="spectral"`: its values live on Chebyshev–Gauss–Lobatto nodes
  (Fourier on a periodic axis) and its derivatives come from the basis. No mesh is built.

## Result

Each method runs at two resolutions, mesh size $0.1$ and $0.05$ for the three mesh methods and $12^2$ and $24^2$
nodes for the spectral one. Relative $L^2$ error at the unknowns:

| method | unknowns | rel. $L^2$ error | | error ratio |
|---|---|---|---|---|
| FEM (P1) | 144 → 514 | $1.1\times10^{-2}$ | $2.2\times10^{-3}$ | 4.9 |
| FDM | 144 → 514 | $8.2\times10^{-2}$ | $2.0\times10^{-2}$ | 4.1 |
| FVM (cell-centred) | 246 → 946 | $2.8\times10^{-2}$ | $6.9\times10^{-3}$ | 4.1 |
| spectral (Chebyshev) | 144 → 576 | $2.3\times10^{-5}$ | $1.4\times10^{-12}$ | $1.6\times10^{7}$ |

The three mesh methods are second order: half the mesh size, a quarter of the error (the FEM error is measured at
the nodes, where P1 is more accurate than in between). The spectral method converges geometrically: at about the
same number of unknowns it is ten orders of magnitude more accurate, because the solution is smooth and the
square is a single spectral element. That advantage needs smoothness and a simple domain; on a mesh with holes,
corners or a discontinuous coefficient the mesh methods are the ones that apply. The script asserts the second
order of the mesh methods and the round-off-scale spectral error; the whole run takes a few seconds on a CPU.

## What to notice

- The strong form is written once and handed to `jno.fdm`, `jno.fvm` or `jno.spectral`: switching method is
  switching the function, and for spectral the unknown's space.
- FEM needs the weak form, with a test function: `u.test()` and the gradient pairing.
- Where the values live differs: mesh nodes (FEM, FDM), cell centroids (FVM), Chebyshev nodes (spectral). Each
  solve's own points are used for its error.
- See [Finite Volume Method](../../methods/fvm.md), [Finite differences](../../methods/fdm.md) and
  [Spectral methods](../../methods/spectral.md) for how each reads the terms.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/poisson_2d.py:code"
    ```
