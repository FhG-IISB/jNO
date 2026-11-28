# Poisson 2-D with finite differences

<span class="tutorial-tag">FDM</span> [:material-download: `poisson_2d_fdm.py`](poisson_2d_fdm.py){ .tutorial-download download="poisson_2d_fdm.py" }

The strong-form counterpart of the [Poisson FEM primer](poisson-2d-fem.md):
$-\Delta u = f$ on the unit square with $u = 0$ on the boundary, solved through `jno.fdm`. Instead of a
weak form, the strong residual is collocated at the mesh nodes with finite-difference stencils.

![The finite-difference solution as a surface over the unit square, a smooth bump rising from zero on the boundary to about 1 at the centre, coloured by height in viridis.](poisson_2d_fdm.png)

The figure draws the computed nodal values as heights; the surface between nodes is their linear interpolation on the mesh triangles.

## Result

On a mesh of size $0.02$ (3016 nodes, a few seconds on a CPU) the `jno.fdm` field matches the manufactured
$u^\* = \sin(\pi x)\sin(\pi y)$ to rel-$L^2 \approx 4.9\times10^{-4}$. On the coarser size $0.06$ (380 nodes) the
same script gives $4.0\times10^{-3}$: the error falls at second order, the expected rate for the
finite-difference Laplacian.

## The constraint list

`u = d.unknown()` is a valued nodal field — the strong-form counterpart of the FEM unknown. Binding it
gives the FD derivative views (`ui.xx` is the finite-difference second derivative, no `scheme=`
needed), and the Dirichlet condition is the term `u(xb, yb) - g`:

```python
u = d.unknown()
ui = u.bind(x=x, y=y)
f = 2 * np.pi**2 * jno.np.sin(np.pi * x) * jno.np.sin(np.pi * y)

sol = np.asarray(jno.fdm([-ui.xx - ui.yy - f, u(xb, yb) - 0.0]).solve()).ravel()  # -Δu = f, u = 0 on the boundary
```

## What to notice

- One call, `jno.fdm([...])`, builds the strong-form system and `.solve()` returns the nodal field.
- The API mirrors `jno.fem`: `d.unknown()` for the trial, `.bind` for derivatives, boundary
  conditions as terms in the same list.
- A nodal field's `.d` / `.d2` default to **finite differences** — autodiff is meaningless on a
  discrete field, so no `scheme=` is needed (pass one to pick a different stencil).
- The solution is audited against the manufactured field $u^\* = \sin(\pi x)\sin(\pi y)$
  (rel-$L^2 \approx 4.9\times10^{-4}$ on the mesh used here).

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/poisson_2d_fdm.py:code"
    ```
