# Poisson in 2-D, four ways: FEM, FDM, FVM and spectral

<span class="tutorial-tag">FEM · FDM · FVM · spectral</span> [:material-download: `poisson_2d.py`](poisson_2d.py){ .tutorial-download download="poisson_2d.py" }

One problem, four discretisations. The Poisson equation $-\Delta u = f$ on the unit square with $u = 0$ on the
boundary, and the source chosen so that the solution is known exactly:
$u^\*(x,y) = \sin(2\pi x)\sin(3\pi y)$, $f = 13\pi^2 u^\*$. Finite elements solve the weak form; finite differences,
finite volumes and the spectral method read **one and the same strong-form term list**.

![The same solution, six lobes of alternating sign on a red-white-blue scale, drawn four times as each method computes it. FEM: a smooth field over a triangle mesh whose edges are drawn. FDM: one coloured dot per mesh node. FVM: one flat colour per triangle. Spectral: a smooth field with the grid lines of its 24 Chebyshev nodes per axis, which crowd towards the walls.](poisson_2d.png)

Each panel draws what its method computes: the P1 field over its triangles (FEM), one value per mesh node (FDM),
one average per cell (FVM), and the Chebyshev interpolant with the lines through its nodes (spectral).

## The problem

$$-\Delta u = f\quad\text{on }[0,1]^2,\qquad u=0\ \text{on the boundary},\qquad u^\*=\sin(2\pi x)\sin(3\pi y),\quad f=13\pi^2u^\* .$$

Finite elements solve the weak form $\int\nabla u\cdot\nabla v=\int fv$; finite differences, finite volumes and the
spectral method take the strong form $-(u_{xx}+u_{yy})-f=0$.

## The jNO code

The unknown and its test function come from the domain, and the gradient is written once:

```python
--8<-- "tutorials/first-steps/poisson_2d.py:fem"
```

The other three methods read one and the same strong-form term list; only the function that reads it changes, and
for spectral the unknown's space:

```python
--8<-- "tutorials/first-steps/poisson_2d.py:strong"
```

- `jno.fdm` collocates the equation at the mesh nodes; `ui.xx` on a nodal field is a finite-difference second derivative.
- `jno.fvm` integrates every term over a control volume, so `ui.xx + ui.yy` is the face sum of the face gradient, one
  value per triangle.
- `jno.spectral` takes an unknown with `space="spectral"`: Chebyshev–Gauss–Lobatto nodes and derivatives from the basis.
  No mesh is built.

## Result

Each method at two resolutions, relative $L^2$ error at its own unknowns:

| method | unknowns | rel. $L^2$ error | | error ratio |
|---|---|---|---|---|
| FEM (P1) | 144 → 514 | $1.1\times10^{-2}$ | $2.2\times10^{-3}$ | 4.9 |
| FDM | 144 → 514 | $8.2\times10^{-2}$ | $2.0\times10^{-2}$ | 4.1 |
| FVM (cell-centred) | 246 → 946 | $2.8\times10^{-2}$ | $6.9\times10^{-3}$ | 4.1 |
| spectral (Chebyshev) | 144 → 576 | $2.3\times10^{-5}$ | $1.4\times10^{-12}$ | $1.6\times10^{7}$ |

The three mesh methods are second order: half the mesh size, a quarter of the error. The spectral method converges
geometrically, because the solution is smooth and the square is a single spectral element. See
[Finite Volume Method](../../methods/fvm.md), [Finite differences](../../methods/fdm.md) and
[Spectral methods](../../methods/spectral.md).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/poisson_2d.py:code"
    ```
