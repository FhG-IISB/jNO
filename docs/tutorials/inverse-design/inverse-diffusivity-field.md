# Recover a diffusivity field through a finite-element solve

<span class="tutorial-tag">FEM</span> [:material-download: `inverse_diffusivity_field.py`](inverse_diffusivity_field.py){ .tutorial-download download="inverse_diffusivity_field.py" }

An inverse problem: recover the entire spatially-varying diffusivity field $k(x)$ in
$-\nabla\!\cdot(k\nabla u)=f$ — a hidden high-conductivity inclusion — from the measured
response $u$, by **differentiating the FEM solve end to end**. This is the FEM flavour of
parameter-field identification / diffuse tomography.

![An animation over 500 Adam iterations. Left: the true diffusivity, a smooth Gaussian inclusion peaking at 1.8 on a background of 1 (cividis). Right: the recovered nodal field on the same colour scale, starting uniform and growing into a slightly lower, broader inclusion.](inverse_diffusivity_field.gif)

## A nodal field parameter + smoothness prior

The forward problem is written once as a function of the coefficient. `jno.np.parameter(v)` is a
trainable P1 field (one DOF per node) on the test space; `forward(k)` is the differentiable solve; field
inversion is ill-posed, so an H1-seminorm prior `k.regularize("h1seminorm")` keeps it stable. The data is
the same solve at the true field, frozen:

```python
u = d.unknown()
v = u.test()
grad = lambda w: jno.np.jacobian(w, [x, y])
f = 30 * (x * (1 - x) + y * (1 - y))  # a strong source, so u is sensitive to k


def forward(k):
    return jno.fem([k * jno.np.inner(grad(u), grad(v)) - f * v, u(xb, yb) - 0.0], quad_degree=3).solve()


k_true = lambda x, y: 1 + 0.8 * jnp.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * 0.12**2))
u_obs = jnp.asarray(forward(jno.np.parameter(v).initialize(k_true).freeze()))  # the data
```

`crux` then fits the data plus the prior. Running 5 iterations at a time between reads of the field gives
the animation; `crux.solve` continues from the optimizer state of the previous call:

```python
k = jno.np.parameter(v, name="k").initialize(jax.nn.initializers.constant(1.0)).optimizer(optax.adam(2e-2))
crux = jno.core([(forward(k) - u_obs).mse, 1e-3 * k.regularize("h1seminorm").mean])
path = [np.ravel(crux.eval([k]))]
for _ in range(100):
    crux.solve(5, log=False)
    path.append(np.ravel(crux.eval([k])))
```

## What to notice

- `jno.np.parameter(v)` makes the unknown a full nodal field, not a scalar.
- `fem.solve()` is differentiable, so the gradient reaches every node of `k`.
- `k.regularize(...)` (`h1seminorm`/`l2`/`tv`/`nonneg`/`bounded`) is the FE-exact prior; it is also why
  the inclusion comes back a little lower and broader than the truth.

## Result

On a mesh of size $0.025$ (1931 nodes; about 20 s on a CPU for 500 iterations) the hidden inclusion is
recovered from the measured response to rel-$L^2 = 3.1\times10^{-2}$, with a peak of $1.51$ against the
true $1.80$. The animation shows the optimiser
growing the inclusion out of the uniform start; the field is close to its final shape after about 200
iterations. With the identical code the mesh the page used before (size $0.1$, 144 nodes) gave
rel-$L^2 = 5.9\times10^{-2}$ and a peak of $1.35$.

## Full script

??? example "The whole script, as it runs in the tests"

    ```python
    --8<-- "tutorials/inverse-design/inverse_diffusivity_field.py:code"
    ```
