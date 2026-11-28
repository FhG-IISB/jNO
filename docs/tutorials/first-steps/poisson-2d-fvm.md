# Poisson 2-D with finite volumes

<span class="tutorial-tag">FVM</span> [:material-download: `poisson_2d_fvm.py`](poisson_2d_fvm.py){ .tutorial-download download="poisson_2d_fvm.py" }

$-\Delta u = f$ on the unit square with $u = 0$ on the boundary: the constraint list of the [FDM primer](poisson-2d-fdm.md), solved by finite volumes, cell- and vertex-centred.

![The cell-centred finite-volume solution on the unit square, one flat colour per triangle in cividis, from dark blue at the boundary to yellow at the centre, with the cell edges drawn faintly.](poisson_2d_fvm.png)

The figure draws the cell values as they are: one flat colour per triangle (mesh size $0.025$), the value the solve returns at `prob.centroids`.

## Result

Both centerings converge at second order. Cell-centred rel-$L^2$ goes from $4.9\times10^{-3}$ to $1.0\times10^{-3}$ to $2.6\times10^{-4}$ for $h = 0.1,\ 0.05,\ 0.025$ on triangles, and vertex-centred from $1.2\times10^{-2}$ to $3.1\times10^{-3}$ to $7.8\times10^{-4}$. Each halving of $h$ divides the error by about four, and the whole script runs in about ten seconds.

## The script

```python
--8<-- "tutorials/first-steps/poisson_2d_fvm.py:code"
```

## What to notice

- `ui.xx + ui.yy` is read as a divergence: the face sum of the face gradient, compact along the centroid line and corrected for the skewness of the triangles.
- The cell-centred solve returns one value per cell. `prob.centroids` says where, and `prob.to_nodes(sol)` averages them to the mesh nodes.
- `centering="vertex"` builds median-dual volumes around the nodes. Its Dirichlet condition is a strong row at the boundary nodes, as in `jno.fdm`.

See [Finite Volume Method](../../methods/fvm.md) for how each term is read.
