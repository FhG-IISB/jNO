# Poisson 2-D with finite elements

<span class="tutorial-tag">FEM</span> [:material-download: `poisson_2d_fem.py`](poisson_2d_fem.py){ .tutorial-download download="poisson_2d_fem.py" }

A pure finite-element solve of $-\Delta u = f$ on the unit square with $u = 0$ on the boundary,
assembled through `jno.fem`. It is the primer for the API: write the weak form as a list of
residual terms — the volume physics plus the essential boundary condition as `u(region) - g` —
and solve the assembled `A u = b`.

![The computed Poisson solution on the unit square in magma, a single bump peaking near 0.0625 at the centre, with white level lines.](poisson_2d_fem.png)

## The weak form

`u = d.unknown()` is the trial function and `v = u.test()` its test function. The weak form
$\int \nabla u\cdot\nabla v - f\,v = 0$ is one term, written as on paper with a `grad` alias, and the
Dirichlet condition is the term `u(xb, yb) - 0.0`:

```python
u = d.unknown()
v = u.test()
grad = lambda w: jno.np.jacobian(w, [x, y])
f = 2 * (x * (1 - x) + y * (1 - y))

fem = jno.fem([jno.np.inner(grad(u), grad(v)) - f * v, u(xb, yb) - 0.0], quad_degree=3)  # weak form, u = 0 on the boundary
u_h = jnp.asarray(fem.solve(linear=jno.solve.cg(), precond=jno.precond.jacobi()))  # SPD: conjugate gradients
```

## What to notice

- One call, `jno.fem([...])`, assembles the stiffness `fem.A` and load `fem.b`.
- Boundary conditions are terms in the same list — no separate BC objects.
- `fem.solve()` alone would also work (matrix-free Jacobi-BiCGStab on the sparse operator);
  the **solver slots** pick a structure-appropriate method — CG for this SPD system — without
  ever densifying. See [Choosing the solver](../../methods/fem/index.md) for the full `jno.solve` /
  `jno.precond` namespaces.
- The solution is audited against the manufactured field $u^\*=x(1-x)y(1-y)$ (rel-$L^2 \approx 1.0\times10^{-4}$ on the mesh used here).

## Result

The mesh has size $0.03$ and 1438 degrees of freedom; the solve takes about a second. The computed field
matches the manufactured $u^\*=x(1-x)y(1-y)$ to rel-$L^2\approx1.0\times10^{-4}$. The figure shows the
nodal field with its level lines (nine, evenly spaced between the extremes). The run switches on 64-bit
floats, because conjugate gradients to a tolerance of $10^{-8}$ is out of reach in float32.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/first-steps/poisson_2d_fem.py:code"
    ```
