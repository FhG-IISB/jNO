# Recover a diffusivity field through a finite-element solve

<span class="tutorial-tag">FEM</span> [:material-download: `inverse_diffusivity_field.py`](inverse_diffusivity_field.py){ .tutorial-download download="inverse_diffusivity_field.py" }

An inverse problem: recover the entire spatially-varying diffusivity field $k(x)$ in
$-\nabla\!\cdot(k\nabla u)=f$ — a hidden high-conductivity inclusion — from the measured
response $u$, by **differentiating the FEM solve end to end**. This is the FEM flavour of
parameter-field identification / diffuse tomography.

![Left: the true diffusivity field with a Gaussian inclusion. Middle: the recovered field on a shared colour scale. Right: the signed difference between recovered and true fields.](inverse_diffusivity_field.png)

## A nodal field parameter + smoothness prior

`jno.np.parameter(phi)` is a trainable P1 field (one DOF per node) on the trial space;
`fem.solve()` is the differentiable forward; field inversion is ill-posed, so an H1-seminorm
prior `k.regularize("h1seminorm")` keeps it stable. `crux` fits the data plus the prior:

```python
k = jno.np.parameter(phi, name="k")
fem = jno.fem([k * (ui.x * vi.x + ui.y * vi.y) - f * vi, u(xb, yb) - 0.0], quad_degree=3)
crux = jno.core([(fem.solve() - u_obs).mse, 1e-3 * k.regularize("h1seminorm").mean], domain=obs)
crux.solve(500)
rec = np.asarray(crux.eval([k])).reshape(-1)     # the recovered field (do not index [0])
```

## What to notice

- `jno.np.parameter(phi)` makes the unknown a full nodal field, not a scalar.
- `fem.solve()` is differentiable, so the gradient reaches every node of `k`.
- `k.regularize(...)` (`h1seminorm`/`l2`/`tv`/`nonneg`/`bounded`) is the FE-exact prior; the
  inclusion is recovered to rel-$L^2 \approx 6\times10^{-2}$ (the prior smooths its peak slightly).

## Result

The differentiable solve recovers the hidden high-conductivity inclusion (middle) from the measured response, matching the true field (left) to rel-$L^2\approx6\times10^{-2}$; the residual (right) shows the H1 prior smooths the peak of the inclusion slightly.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_diffusivity_field.py:code"
    ```
